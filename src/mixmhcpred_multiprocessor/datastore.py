"""
Running MixMHCpred over the shared peptide datastore.

`predict` handles one peptide set at a time, which is the right unit for a
proteome. The datastore's register is a hundred of them - five lengths by twenty
first residues, about ninety-seven million peptides - and running it is a
different job in three ways that are worth having a module for:

    It has to be predicted a shard at a time. A prediction is held in memory
    between being assembled and being written, so one call covering the whole
    register for thirty-two alleles would be asked to hold three billion rows.
    One shard for thirty-two alleles is about forty-seven million, which is
    under two gigabytes, so the loop is what makes the run possible rather
    than merely tidy.

    It has to be delivered per allele, which is not the same unit. A hundred
    shards per allele is not a useful thing to read, so the shards go to a
    staging area and are then assembled into one binder file per allele and
    one raw file per allele per length. See `destinations/assembly.py` for
    that layout and for what it costs.

    It has to be resumable, and the resume has to be honest. A run this long
    will be interrupted - and the register itself grows, because the
    preprocessor can add proteomes and variant tiers afterwards. So "what is
    left to do" is asked of the filesystem rather than remembered, at two
    levels: an allele whose delivered files are all there is skipped entirely,
    and within an allele a shard already staged is not predicted again.

Everything here is a function first and a command second. `predict_datastore`
is what the CLI calls, and it takes plain values, so a pipeline or an agent
calls exactly the same thing with no CLI in the way.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from mixmhcpred_multiprocessor.config import read_config_file
from mixmhcpred_multiprocessor.destinations.assembly import (
    BINDER_CATEGORIES,
    assemble_allele,
    binder_file,
    clear_staging,
    delivered_files,
    raw_file,
    staging_root,
)
from mixmhcpred_multiprocessor.destinations.datastore import DEFAULT_METHOD
from mixmhcpred_multiprocessor.errors import ConfigError
from mixmhcpred_multiprocessor.modes.datastore import DATASTORE_MODE
from mixmhcpred_multiprocessor.predict import PredictionResult, RunResult, predict
from mixmhcpred_multiprocessor.progress import ProgressReporter


# The committed defaults, and the machine-specific overrides that beat them one
# key at a time. The same two-file convention as proteome_preprocessor, so that
# the datastore root is configured the same way on both sides of the datastore.
CONFIG_FILE = 'config.json'
LOCAL_CONFIG_FILE = 'local_config.json'

# The column an allele list is read from, when it is a CSV with a header rather
# than one allele per line.
ALLELE_COLUMN = 'allele'

DEFAULT_LENGTHS = (8, 9, 10, 11, 12)


@dataclass
class ShardResult:
    """
    What one register shard's prediction produced.

    Attributes:
        length (int): the peptide length.
        residue (str): the shard's first residue.
        peptide_count (int): peptides in the shard.
        result (PredictionResult): the per-allele results, as `predict` returns
            them.
        skipped (bool): True if every allele was already written, so MixMHCpred
            was never started.
    """
    length: int
    residue: str
    peptide_count: int
    result: PredictionResult
    skipped: bool = False

    @property
    def score_count(self) -> int:
        """int: scores produced, i.e. peptides times alleles."""
        return self.result.peptide_count

    @property
    def failures(self) -> list[RunResult]:
        """list[RunResult]: the allele runs that failed in this shard."""
        return self.result.failures


@dataclass
class DatastoreResult:
    """
    What a whole datastore run produced.

    Attributes:
        shards (list[ShardResult]): one entry per register shard attempted, in
            the order they were run.
        elapsed_seconds (float): wall clock for the whole run.
        method (str): how the datastore names this predictor and version.
        alleles (tuple[str, ...]): the alleles asked for.
        skipped_alleles (tuple[str, ...]): the alleles whose delivered files
            were all already present, so nothing was predicted for them.
        assembled (list[Path]): the delivered files written, two binder files
            per allele plus one raw file per allele per length.
    """
    shards: list[ShardResult] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    method: str = DEFAULT_METHOD
    alleles: tuple[str, ...] = ()
    skipped_alleles: tuple[str, ...] = ()
    assembled: list[Path] = field(default_factory=list)

    @property
    def score_count(self) -> int:
        """int: scores written across every shard."""
        return sum(shard.score_count for shard in self.shards)

    @property
    def strong_binders(self) -> int:
        """int: strong binders across every shard and allele."""
        return sum(run.strong_binders for shard in self.shards for run in shard.result.runs)

    @property
    def weak_binders(self) -> int:
        """int: weak binders across every shard and allele."""
        return sum(run.weak_binders for shard in self.shards for run in shard.result.runs)

    @property
    def failures(self) -> list[RunResult]:
        """list[RunResult]: every allele run that failed, across every shard."""
        return [run for shard in self.shards for run in shard.failures]

    @property
    def succeeded(self) -> bool:
        """bool: True if no run failed."""
        return not self.failures

    @property
    def scores_per_second(self) -> float:
        """float: throughput over the whole run, scores per second."""
        if self.elapsed_seconds <= 0:
            return 0.0
        return self.score_count / self.elapsed_seconds

    def frame(self) -> pl.DataFrame:
        """
        The run as data, one row per shard per allele.

        Returns:
            pl.DataFrame: every allele run's summary, with the shard's length
                and residue alongside, for a pipeline to log or store.
        """
        frames = []
        for shard in self.shards:
            if not shard.result.runs:
                continue
            frames.append(shard.result.frame().with_columns(
                pl.lit(shard.residue).alias('first_residue'),
                pl.lit(self.method).alias('method'),
            ))
        if not frames:
            return pl.DataFrame()
        return pl.concat(frames, how='vertical')


def predict_datastore(
    datastore_root: Path | str,
    alleles,
    lengths=DEFAULT_LENGTHS,
    residues=None,
    method: str = DEFAULT_METHOD,
    keep_raw: bool = True,
    overwrite: bool = False,
    keep_staging: bool = False,
    progress: ProgressReporter | None = None,
    on_shard=None,
    on_assembled=None,
    **settings,
) -> DatastoreResult:
    """
    Run MixMHCpred over the datastore's peptide register and deliver it per allele.

    Two phases, because the efficient unit of prediction and the useful unit of
    output are not the same thing. Prediction goes a shard at a time, into a
    staging area, since a prediction is held in memory between being assembled
    and being written and the whole register for thirty-two alleles would be
    three billion rows at once. Assembly then turns those shards into one file
    per allele, which is what a reader wants:

        processed_data/predictions/{method}/{allele_slug}__{sb|wb}.parquet
        raw/predictions/{method}/{allele_slug}/{length}mer.parquet

    Args:
        datastore_root (Path | str): the datastore, i.e. the directory holding
            `inputs`, `raw` and `processed_data`. Read from and written to.
        alleles: allele numbers, MixMHCpred names or slugs, mixed freely; or a
            path to a file holding them, as `read_allele_file` reads it.
        lengths: the peptide lengths to predict.
        residues: the shard first residues to predict, or None for all twenty.
            Narrowing this leaves the delivered files covering only those
            residues, so it is for trying things rather than for a real run.
        method (str): how the datastore names this predictor and version.
        keep_raw (bool): whether to keep the full score distribution as well as
            the binders. About forty times the volume, since only about 2.8%
            of scores are binders at the default thresholds.
        overwrite (bool): False, the default here, skips any allele whose
            delivered files are all present, and within an allele any shard
            already staged - which is what makes an interrupted run resumable
            by being started again. True re-predicts everything, which is what
            is wanted after a threshold or predictor change, since mtime-based
            staleness sees data and not code.
        keep_staging (bool): keep the sharded intermediates after assembling.
            Rarely worth it, and off by default: the raw files already record
            every score per allele, so what is left to predict after the
            register grows can be worked out from delivered output, and this is
            about the size of the raw output again to avoid under an hour of
            recompute. It matters when `keep_raw` is False, because then
            nothing else records what has been scored.
        progress (ProgressReporter | None): where to report progress.
        on_shard: called with each ShardResult as it completes, for a caller
            that wants to log or checkpoint as the run goes rather than at the
            end. Exceptions from it are not caught.
        on_assembled: called with (allele_slug, list[Path]) as each allele's
            delivered files are written.
        **settings: any other `PredictionConfig` key - `workers`, `qos`,
            `chunk_size`, `strong_binder_rank` and so on.

    Returns:
        DatastoreResult: one ShardResult per shard attempted, and the delivered
            files in `assembled`.

    Raises:
        ConfigError: if the settings are unusable, or peptide_datastore is not
            installed.
        PeptideInputError: if the datastore holds no register, or a requested
            length or residue is not in it.
        MixMHCpredNotFoundError: if no complete MixMHCpred install was found.
        UnknownAlleleError: if an allele cannot be resolved.
    """
    datastore_root = Path(datastore_root).expanduser()
    lengths = tuple(int(length) for length in lengths)
    # Resolved here rather than per shard, so that an unknown allele stops the
    # run in its first second, and so the datastore slugs are known before any
    # prediction - they are what decides which alleles are already done.
    resolved = _resolve_alleles(_as_alleles(alleles), settings)
    slug_for = {allele.number: _datastore_slug(allele.number) for allele in resolved}

    outstanding = resolved
    if not overwrite:
        outstanding = [
            allele for allele in resolved
            if not _is_delivered(
                datastore_root, method, slug_for[allele.number], lengths, keep_raw,
            )
        ]

    # Resolved once, and taken out of `settings`, so that passing it explicitly
    # does not collide with the keyword below on every shard.
    working_root = settings.pop('working_root', None) or _store(datastore_root).root / 'tmp'

    started = time.perf_counter()
    shards: list[ShardResult] = []
    assembled: list[Path] = []
    if outstanding:
        for length, residue, path in _register_shards(datastore_root, lengths, residues):
            result = predict(
                input_folder=datastore_root,
                # The datastore itself, not the staging area. The contract
                # resolves staging on its own - `staging_predictions` and
                # `staging_raw` are already under `tmp/` - so pointing a store
                # at the staging directory would nest it twice.
                output_folder=datastore_root,
                # Under the datastore's own `tmp/`, not at its root: the layout
                # belongs to peptide_datastore and a chunk folder appearing
                # beside `raw/` and `processed_data/` would look like part of
                # it. Still on the output volume, which is the point - MixMHCpred's
                # intermediate tables are two columns per allele, so at a
                # hundred-odd alleles this is gigabytes per shard, and $TMPDIR
                # on macOS is the boot disk.
                working_root=working_root,
                mode=DATASTORE_MODE.name,
                alleles=[allele.number for allele in outstanding],
                lengths=(length,),
                datasets=(residue,),
                method=method,
                keep_raw=keep_raw,
                overwrite=overwrite,
                progress=progress,
                **settings,
            )
            shard = ShardResult(
                length=length,
                residue=residue,
                peptide_count=_shard_peptide_count(path),
                result=result,
                skipped=all(run.skipped for run in result.runs) if result.runs else True,
            )
            shards.append(shard)
            if on_shard is not None:
                on_shard(shard)

        # Only assembled if every shard succeeded. Assembling over a failed
        # shard would write a delivered file that is short by one residue, and
        # a quietly short file is the one failure nothing downstream detects.
        failed = [run for shard in shards for run in shard.failures]
        if not failed:
            assembled = _assemble(
                datastore_root, method, outstanding, slug_for,
                lengths, keep_raw, residues, on_assembled,
            )
            if not keep_staging:
                clear_staging(datastore_root, method)

    return DatastoreResult(
        shards=shards,
        elapsed_seconds=time.perf_counter() - started,
        method=method,
        alleles=tuple(allele.number for allele in resolved),
        skipped_alleles=tuple(
            allele.number for allele in resolved if allele not in outstanding
        ),
        assembled=assembled,
    )


def _assemble(
    datastore_root, method, alleles, slug_for, lengths, keep_raw,
    residues, on_assembled,
):
    # One store for both sides: the contract gives the staged shard paths and
    # the delivered ones, and both are relative to the datastore root.
    store = _store(datastore_root)
    # A narrowed run covers only some residues, so assembly must not demand the
    # shards that were never asked for.
    covered = _staged_lengths(lengths, residues)
    assembled = []
    for allele in alleles:
        slug = slug_for[allele.number]
        written = assemble_allele(
            store=store, method=method, allele_slug=slug,
            lengths=covered, keep_raw=keep_raw,
        )
        assembled.extend(written)
        if on_assembled is not None:
            on_assembled(slug, written)
    return assembled


def _staged_lengths(lengths, residues):
    # Narrowing residues does not change which lengths were staged, so this is
    # just the lengths - kept as a function because it is the obvious place a
    # future narrowing of lengths would have to be reflected.
    return tuple(lengths)


def _resolve_alleles(alleles, settings: dict):
    from mixmhcpred_multiprocessor.alleles import resolve_alleles
    from mixmhcpred_multiprocessor.install import resolve_install

    install = resolve_install(settings.get('mixmhcpred_path'), settings.get('python_path'))
    return resolve_alleles(
        alleles, install.lib_folder, settings.get('validate_alleles', True),
    )


def _datastore_slug(allele_number: str) -> str:
    # The datastore's slugger, not this package's: they disagree on expression
    # suffixes, and the datastore's spelling is the one the files are named for.
    from peptide_datastore import allele_slug

    return allele_slug(allele_number)


def _is_delivered(datastore_root, method, slug, lengths, keep_raw) -> bool:
    return all(
        path.exists()
        for path in delivered_files(datastore_root, method, slug, lengths, keep_raw)
    )


@dataclass
class DatastoreStatus:
    """
    What the datastore holds for one method, and what is missing.

    Attributes:
        method (str): the predictor and version asked about.
        alleles (tuple[str, ...]): the alleles asked about, as slugs.
        lengths (tuple[int, ...]): the lengths asked about.
        present (int): delivered files that exist.
        expected (int): delivered files a complete run would have written - two
            binder files per allele, plus one raw file per allele per length.
        missing (list[Path]): the files that are not there, in path order.
    """
    method: str
    alleles: tuple[str, ...]
    lengths: tuple[int, ...]
    present: int
    expected: int
    missing: list[Path] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        """bool: True if nothing is missing."""
        return not self.missing

    @property
    def fraction(self) -> float:
        """float: the share of expected shards that are present, 0 to 1."""
        return self.present / self.expected if self.expected else 1.0


def datastore_status(
    datastore_root: Path | str,
    alleles,
    lengths=DEFAULT_LENGTHS,
    method: str = DEFAULT_METHOD,
    keep_raw: bool = True,
) -> DatastoreStatus:
    """
    Ask the datastore what has been predicted and what has not.

    Asked of the filesystem through the layout contract's own enumerator rather
    than remembered from a previous run, so it stays true after an interruption,
    after the register grows, and when two runs have contributed.

    Args:
        datastore_root (Path | str): the datastore.
        alleles: allele numbers, names or slugs, or a path to a file of them.
        lengths: the peptide lengths to account for.
        method (str): the predictor and version to ask about.
        keep_raw (bool): whether the raw score shards count towards complete.

    Returns:
        DatastoreStatus: the counts and the missing paths.

    Raises:
        ConfigError: if peptide_datastore is not installed.
    """
    from peptide_datastore import allele_slug

    datastore_root = Path(datastore_root).expanduser()
    lengths = tuple(int(length) for length in lengths)
    # Slugged without resolving against an install, so status can be asked
    # without MixMHCpred present. An allele given as a MixMHCpred name rather
    # than a number will not slug the same way, which is why the CLI and
    # predict_datastore resolve first and this is the cheap path.
    slugs = tuple(allele_slug(allele) for allele in _as_alleles(alleles))

    expected: list[Path] = [
        path
        for slug in slugs
        for path in delivered_files(datastore_root, method, slug, lengths, keep_raw)
    ]
    missing = sorted(path for path in expected if not path.exists())
    return DatastoreStatus(
        method=method,
        alleles=slugs,
        lengths=lengths,
        present=len(expected) - len(missing),
        expected=len(expected),
        missing=missing,
    )


def read_allele_file(path: Path | str) -> list[str]:
    """
    Read a list of alleles from a file.

    Accepts a CSV with an `allele` column, or a bare list with one allele per
    line. Both are things people actually have, and telling them apart is a
    header check rather than a format to be declared.

    Args:
        path (Path | str): the file to read.

    Returns:
        list[str]: the allele names, in file order, with blanks and `#` comment
            lines dropped and duplicates removed.

    Raises:
        ConfigError: if the file is missing, or holds no alleles.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise ConfigError(f"No allele file at {path}")

    lines = [
        line.strip() for line in path.read_text().splitlines()
        if line.strip() and not line.strip().startswith('#')
    ]
    if not lines:
        raise ConfigError(f"{path} holds no alleles")

    # A header is the word the column would be called. Compared case
    # insensitively, and only on the first line, so an allele that happened to
    # be called 'allele' further down is not silently dropped.
    if lines[0].split(',')[0].strip().lower() == ALLELE_COLUMN:
        lines = lines[1:]

    # First field only, so a CSV carrying extra columns works without a parser.
    alleles = [line.split(',')[0].strip() for line in lines]
    alleles = [allele for allele in alleles if allele]
    if not alleles:
        raise ConfigError(f"{path} holds a header but no alleles")
    # Deduplicated in place: an allele twice would predict it twice and write
    # the second result over the first, which is waste rather than error.
    return list(dict.fromkeys(alleles))


def load_settings(folder: Path | str | None = None) -> dict:
    """
    Read `config.json`, overridden key by key by `local_config.json`.

    The same convention as proteome_preprocessor: the first is committed and
    shared, the second is machine-specific and not, because a datastore root is
    a property of the machine rather than of the project. A shared file pointing
    at someone else's external volume would send another machine's run
    somewhere that does not exist, or worse, somewhere that does.

    Args:
        folder (Path | str | None): where to look, or None for the working
            directory.

    Returns:
        dict: the merged settings. Empty if neither file is there, since both
            are optional and every setting has a default or a command line flag.

    Raises:
        ConfigError: if a file is present but cannot be read.
    """
    folder = Path(folder) if folder is not None else Path.cwd()
    settings: dict = {}
    for name in (CONFIG_FILE, LOCAL_CONFIG_FILE):
        candidate = folder / name
        if candidate.is_file():
            settings.update(read_config_file(candidate))
    return settings


def _as_alleles(alleles) -> list[str]:
    # A path, a single allele, or an iterable of them. Accepting a path here
    # rather than only in the CLI is deliberate: a pipeline is as likely to hold
    # a file of alleles as a list, and `inputs/alleles.csv` is how this run was
    # asked for in the first place.
    if isinstance(alleles, (str, Path)):
        text = str(alleles)
        if Path(text).expanduser().is_file():
            return read_allele_file(text)
        return [text]
    return [str(allele) for allele in alleles]


def _store(datastore_root: Path | str):
    try:
        from peptide_datastore import Datastore
    except ImportError as not_installed:
        raise ConfigError(
            "Working with the datastore needs peptide_datastore, which is not installed. "
            "Install this package with its 'datastore' extra."
        ) from not_installed
    return Datastore(Path(datastore_root).expanduser())


def _register_shards(datastore_root: Path, lengths, residues):
    # Enumerated through the datastore source, so this agrees with what a
    # prediction run would discover rather than guessing from the shard
    # alphabet - a length whose shards are absent is reported by the source,
    # with the lengths that are there.
    source = DATASTORE_MODE.sources[DATASTORE_MODE.default_source]
    peptide_files = source.discover(datastore_root, tuple(lengths))
    wanted = {residue.upper() for residue in residues} if residues is not None else None
    if wanted is not None:
        available = {each.dataset for each in peptide_files}
        unknown = sorted(wanted - available)
        if unknown:
            raise ConfigError(
                f"The register has no shard for residue {', '.join(unknown)}. "
                f"Found: {', '.join(sorted(available))}"
            )
    return [
        (each.length, each.dataset, each.path)
        for each in peptide_files
        if wanted is None or each.dataset in wanted
    ]


def _shard_peptide_count(path: Path) -> int:
    # From the parquet footer, not the data.
    return pl.scan_parquet(path).select(pl.len()).collect().item()


__all__ = [
    'ALLELE_COLUMN',
    'BINDER_CATEGORIES',
    'CONFIG_FILE',
    'DEFAULT_LENGTHS',
    'DEFAULT_METHOD',
    'LOCAL_CONFIG_FILE',
    'DatastoreResult',
    'DatastoreStatus',
    'ShardResult',
    'binder_file',
    'datastore_status',
    'load_settings',
    'predict_datastore',
    'raw_file',
    'read_allele_file',
    'staging_root',
]
