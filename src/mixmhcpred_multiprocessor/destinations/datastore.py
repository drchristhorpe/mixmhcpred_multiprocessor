"""
Predictions into the datastore's sharded layout.

This writes one shard at a time, which is the unit prediction can afford: a
prediction is held in memory between being assembled and being written, so the
whole register for thirty-two alleles would be three billion rows at once and
one shard is forty-seven million.

A shard is not, however, the unit anyone wants to read. So in a datastore run
this destination writes into a staging area and `assembly` concatenates the
result into one file per allele - see that module for the delivered layout, and
for what diverging from the contract there costs.

The layout here is the contract's. `peptide_datastore` owns it, and both the
preprocessor that builds the register and the predictors that score it import
the same package, so neither can drift from the other's idea of where anything
lives. Nothing here builds a path by joining strings except the raw one noted
below: a path comes from the contract or it is a bug, because the whole reason
the package exists is that two pipelines disagreeing about a path is a silent
wrong answer rather than an error.

One prediction becomes up to three files:

    raw          every score, whether it binds or not. The full distribution
                 is what calibration work needs, and the predictor is fast
                 enough that keeping it is a choice rather than a necessity -
                 see `keep_raw`.
    sb, wb       the strong and weak binders, as separate categories, because
                 that is what the layout has a segment for.

Two things the layout asks of a writer, both easy to get wrong:

    Sort by peptide_sequence within the shard. The register is sorted inside
    each of its shards, which is what lets parquet row-group statistics prune
    nearly everything. It also makes assembly's concatenation sorted for free,
    since every peptide in the A shard sorts before every peptide in the W
    shard. The datastore's own writer does not sort for you.

    Write the empty file. A length-and-residue shard with no strong binders in
    it is a real answer, and the only way a later run can tell it apart from
    one that was never predicted is that the empty file is there - which is
    what makes a staged run resumable per shard.
"""

import inspect
from pathlib import Path

import polars as pl

from mixmhcpred_multiprocessor.alleles import ResolvedAllele
from mixmhcpred_multiprocessor.destinations.base import PredictionTargets
from mixmhcpred_multiprocessor.errors import ConfigError
from mixmhcpred_multiprocessor.modes.base import PeptideFile


# The predictor and version, as the datastore names methods: lower case, version
# appended, no separator, matching `netmhcpan4.1`. `path_component` lower-cases
# every path segment anyway, so this is not pre-slugged.
DEFAULT_METHOD = 'mixmhcpred3.0'

# The binding categories, as path segments. These are the datastore's
# vocabulary, not MixMHCpred's: MixMHCpred reports a score and a rank and does
# not classify, so the split is this package's own, at the configured rank
# thresholds, and `bind_level` in the parquet says which rule put a row here.
STRONG_BINDER_CATEGORY = 'sb'
WEAK_BINDER_CATEGORY = 'wb'

# What a prediction shard holds. `peptide_length` is carried even though it is
# also a path segment: it makes a file self-describing, so a frame still knows
# what it is once it has been read out of the datastore and concatenated with
# others, and it means a repartitioning can be done from the data rather than by
# re-predicting.
SHARD_COLUMNS = (
    'peptide_sequence', 'peptide_length', 'allele_slug', 'score_mix', 'rank_mix',
)
CATEGORY_COLUMNS = SHARD_COLUMNS + ('category',)


class DatastoreDestination:
    """
    Writes predictions into the shared peptide datastore.

    Args:
        store: a `peptide_datastore.Datastore`. Taken as an object rather than a
            root path so that the layout contract is injected rather than
            imported here twice, and so a test can pass a store on a temp root.
        method (str): the predictor and version, as the datastore names methods.
        keep_raw (bool): whether to write the full score distribution as well as
            the binders. The binders are a few per cent of it, so this is the
            difference between tens of gigabytes and a few.
        shard_residue (str | None): overrides the shard's first residue. Only
            for the case where a peptide file is not a register shard; normally
            the residue comes from the peptide set's name, which for a register
            shard is the residue itself.

    Raises:
        ConfigError: if the installed `peptide_datastore` has no length segment
            in its predictions path. Checked here, at construction, rather than
            at the first write: a run of this size would otherwise spend an hour
            predicting before finding out it has nowhere to put the results.
    """

    name = 'datastore'

    def __init__(
        self,
        store,
        method: str = DEFAULT_METHOD,
        keep_raw: bool = True,
        shard_residue: str | None = None,
    ) -> None:
        self.store = store
        self.method = method
        self.keep_raw = keep_raw
        self.shard_residue = shard_residue
        _require_staging_paths(store)

    # -- planning ----------------------------------------------------------

    def targets(self, peptide_file: PeptideFile, allele: ResolvedAllele) -> PredictionTargets:
        """
        Where one allele-by-length prediction's shards go.

        Args:
            peptide_file (PeptideFile): the peptides being predicted. Its
                `dataset` is the shard's first residue, because a register
                shard is named for its residue.
            allele (ResolvedAllele): the allele they are being predicted for.

        Returns:
            PredictionTargets: the binder shards, and the raw shard if the full
                distribution is being kept. `primary` is the strong binder
                shard, which is what a person looks for first.
        """
        length = peptide_file.length
        residue = self._residue(peptide_file)
        slug = self._slug(allele)

        strong = self._predictions_path(slug, STRONG_BINDER_CATEGORY, residue, length)
        weak = self._predictions_path(slug, WEAK_BINDER_CATEGORY, residue, length)
        raw = self._raw_path(slug, residue, length) if self.keep_raw else None

        outputs = (strong, weak) if raw is None else (strong, weak, raw)
        return PredictionTargets(primary=strong, outputs=outputs, raw=raw)

    def is_complete(self, targets: PredictionTargets) -> bool:
        """
        Whether every shard this prediction writes is already there.

        Every file, not just one: a run interrupted between writing the strong
        binders and the weak ones would otherwise look finished and leave the
        weak binders missing for good. An empty category still has a file, so
        "no strong binders in this shard" does not read as unfinished.

        Args:
            targets (PredictionTargets): the files the run would write.

        Returns:
            bool: True if the run can be skipped.
        """
        return all(path.exists() for path in targets.outputs)

    # -- writing -----------------------------------------------------------

    def write(
        self,
        peptide_file: PeptideFile,
        allele: ResolvedAllele,
        predictions: pl.DataFrame,
        table: pl.DataFrame,
    ) -> PredictionTargets:
        """
        Write one prediction's shards into the datastore.

        Args:
            peptide_file (PeptideFile): the peptides that were predicted.
            allele (ResolvedAllele): the allele they were predicted for.
            predictions (pl.DataFrame): this package's schema, in input order.
            table (pl.DataFrame): MixMHCpred's own wide table. Unused: the
                datastore keeps the full score distribution as parquet in this
                package's schema, which is the same information in the form
                everything else in the datastore is in.

        Returns:
            PredictionTargets: the shards written.
        """
        targets = self.targets(peptide_file, allele)
        length = peptide_file.length

        # Sorted once here rather than per category, since the categories are
        # filters of this frame and a filter preserves order.
        shard = (
            predictions
            .with_columns(pl.lit(length, dtype=pl.Int32).alias('peptide_length'))
            .select(SHARD_COLUMNS + ('bind_level',))
            .sort('peptide_sequence')
        )

        if targets.raw is not None:
            self.store.write_parquet(shard.select(SHARD_COLUMNS), targets.raw)

        for category, path in (
            (STRONG_BINDER_CATEGORY, targets.primary),
            (WEAK_BINDER_CATEGORY, targets.outputs[1]),
        ):
            # bind_level is upper case in this package's schema ('SB'), the
            # category segment lower case ('sb'); compared case-insensitively so
            # the two conventions cannot drift into an always-empty filter.
            binders = (
                shard
                .filter(pl.col('bind_level').str.to_lowercase() == category)
                .with_columns(pl.lit(category).alias('category'))
                .select(CATEGORY_COLUMNS)
            )
            # Written even when empty - see the module docstring.
            self.store.write_parquet(binders, path)

        return targets

    # -- paths -------------------------------------------------------------

    def _predictions_path(self, slug: str, category: str, residue: str, length: int) -> Path:
        # The one call into the layout contract. If its signature moves, this is
        # the only line that follows it.
        # Length before residue, matching peptides(length, residue) and the
        # (length, residue) ordering of shard_key, so that every shard-key
        # holder in the datastore reads the same way round.
        return self.store.staging_predictions(self.method, slug, category, length, residue)

    def _raw_path(self, slug: str, residue: str, length: int) -> Path:
        # The contract's own name for a staged raw shard. It takes no category,
        # because `category` means a binding category everywhere else and a
        # shard staged here assembles into raw_predictions() rather than
        # predictions() - a different destination, so a different function.
        return self.store.staging_raw(self.method, slug, length, residue)

    # -- naming ------------------------------------------------------------

    def _residue(self, peptide_file: PeptideFile) -> str:
        # A register shard's dataset name is its first residue, which is what
        # the datastore shards predictions on too.
        return (self.shard_residue or peptide_file.dataset).upper()

    def _slug(self, allele: ResolvedAllele) -> str:
        # The datastore's slugger, not this package's. They agree on every
        # ordinary allele, and disagree on expression suffixes: the datastore
        # keeps the upper case N, Q, L or S of HLA-A*24:02:01:02L, so a null or
        # low-expression allele written with the wrong slugger would land beside
        # the right folder rather than in it. Imported lazily so that the rest
        # of the package still works without the datastore extra installed.
        from peptide_datastore import allele_slug

        return allele_slug(allele.number)


def _require_staging_paths(store) -> None:
    # The contract grew a separate staging path once the delivered layout became
    # flat: `predictions()` now returns one file per allele, and the sharded
    # path this writes moved to `staging_predictions()`. An older contract would
    # send every shard of an allele to the same delivered path, each overwriting
    # the last, and the result would be a plausible file holding one residue.
    # Checked here, at construction, rather than at the first write: a run of
    # this size would otherwise predict for an hour before finding out.
    if not hasattr(store, 'staging_predictions'):
        raise ConfigError(
            "This peptide_datastore has no staging_predictions(), so there is nowhere to "
            "write a prediction shard before it is assembled. Update peptide_datastore to "
            "a version that separates staging from delivered predictions."
        )
    try:
        parameters = inspect.signature(store.staging_predictions).parameters
    except (TypeError, ValueError):
        # Not introspectable - a stub or a mock. Let the write speak for itself
        # rather than refusing a store that may well be fine.
        return
    if 'peptide_length' not in parameters:
        raise ConfigError(
            "This peptide_datastore has no peptide_length in its staging path, so one "
            "shard would span every length. Update peptide_datastore to a version whose "
            "staging_predictions() takes a peptide_length."
        )
