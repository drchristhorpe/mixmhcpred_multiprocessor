"""
Reading MixMHCpred's output.

MixMHCpred writes one tab-separated table per run, behind an eleven line
comment block, to the file named by -o rather than to stdout. The table is
*wide*: one row per peptide, and one `Score_<allele>`/`%Rank_<allele>` column
pair per allele asked for, plus three columns naming whichever allele scored
best. So a run against thirty-two alleles is split by selecting columns, not by
grouping rows - the opposite of netMHCpan, whose multi-allele output is one
block of rows per allele.

Two things are deliberately not carried through to the parquet.

    The best-allele columns. Within one allele's output file they restate that
    allele's own score, and across files they would be three columns whose value
    depends on which other alleles happened to be in the same batch - which is a
    chunking decision, not a fact about the peptide. A best allele over a
    panel is a one-line group_by over the written parquet, and that way it means
    the panel rather than the batch.

    MixMHCpred's rounding. It rounds to six decimal places on the way out, so
    that is the precision there is; nothing here pretends otherwise.

And one thing is added. MixMHCpred reports a score and a percentile rank but
does not classify binders, where netMHCpan marks each row SB or WB. Since the
whole point of this package is output that sits beside netmhcpan_multiprocessor's,
`bind_level` is derived here from the rank, with netMHCpan's own default
thresholds and a config key to change them. It is this package's derivation, not
MixMHCpred's judgement, which is why the thresholds travel with the result.
"""

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from mixmhcpred_multiprocessor.errors import MixMHCpredRunError


# The columns written to parquet, in order. Deliberately the same shape as
# netmhcpan_multiprocessor's: allele, peptide, score, rank, binder level. The
# score and rank carry a `_mix` suffix so that a frame joined against netMHCpan
# predictions for the same peptides has no column name collide, and so that
# nobody reads a MixMHCpred score as an eluted-ligand likelihood - it is a
# length-normalised log PWM score, shifted and scaled per allele, and the only
# meaningful comparison between alleles is through the rank.
PREDICTION_COLUMNS = ('allele_slug', 'peptide_sequence', 'score_mix', 'rank_mix', 'bind_level')

# The peptide column in MixMHCpred's own table, and the prefixes of the per
# allele pairs.
PEPTIDE_COLUMN = 'Peptide'
SCORE_PREFIX = 'Score_'
RANK_PREFIX = '%Rank_'

# The columns MixMHCpred adds to describe the best-scoring allele of the batch.
# Read to be ignored, and named here so that is visible.
BEST_ALLELE_COLUMNS = ('Score_bestAllele', 'BestAllele', '%Rank_bestAllele')

# netMHCpan's default percentile rank thresholds, adopted so that a binder here
# is a binder there. MixMHCpred's own papers use a 2% rank as the ligand cutoff,
# which is the weak binder threshold, so the two conventions agree where they
# overlap.
DEFAULT_STRONG_BINDER_RANK = 0.5
DEFAULT_WEAK_BINDER_RANK = 2.0

# The peptide lengths MixMHCpred3.0 scores. Anything outside this and main.py
# prints a message and exits 0, which is a failure the runner has to notice
# rather than a short result to be explained later.
MINIMUM_PEPTIDE_LENGTH = 8
MAXIMUM_PEPTIDE_LENGTH = 14


@dataclass(frozen=True)
class BinderThresholds:
    """
    The percentile rank cutoffs `bind_level` is derived from.

    Attributes:
        strong (float): ranks at or below this are 'SB'.
        weak (float): ranks at or below this, but above `strong`, are 'WB'.
            Anything above it has no bind level, as in netMHCpan's output.
    """
    strong: float = DEFAULT_STRONG_BINDER_RANK
    weak: float = DEFAULT_WEAK_BINDER_RANK

    def __post_init__(self):
        if self.strong <= 0 or self.weak <= 0:
            raise MixMHCpredRunError(
                f"Binder rank thresholds must be above zero, got strong={self.strong}, "
                f"weak={self.weak}"
            )
        if self.strong > self.weak:
            raise MixMHCpredRunError(
                f"The strong binder rank threshold must be at or below the weak one, got "
                f"strong={self.strong}, weak={self.weak}. Both are percentile ranks, where "
                "smaller is a better binder."
            )

    @property
    def description(self) -> str:
        """str: a one-line description, for a summary or a column of settings."""
        return f"SB at %Rank <= {self.strong:g}, WB at %Rank <= {self.weak:g}"


def score_column(mixmhcpred_name: str) -> str:
    """
    The name of one allele's score column in MixMHCpred's table.

    Args:
        mixmhcpred_name (str): the allele in MixMHCpred's own naming, e.g. 'A0201'.

    Returns:
        str: the column name, e.g. 'Score_A0201'.
    """
    return f"{SCORE_PREFIX}{mixmhcpred_name}"


def rank_column(mixmhcpred_name: str) -> str:
    """
    The name of one allele's percentile rank column in MixMHCpred's table.

    Args:
        mixmhcpred_name (str): the allele in MixMHCpred's own naming, e.g. 'A0201'.

    Returns:
        str: the column name, e.g. '%Rank_A0201'.
    """
    return f"{RANK_PREFIX}{mixmhcpred_name}"


def read_prediction_table(output_file: Path | str) -> pl.DataFrame:
    """
    Read one MixMHCpred output file into a frame, comment block and all stripped.

    Args:
        output_file (Path | str): the file MixMHCpred's -o option wrote.

    Returns:
        pl.DataFrame: one row per peptide in the order they were given, with
            MixMHCpred's own column names. Score and rank columns are floats;
            the peptide and best-allele columns are strings.

    Raises:
        MixMHCpredRunError: if the file is missing, holds no table, or holds no
            peptide column - each of which means MixMHCpred did not do what it
            was asked, however it exited.
    """
    output_file = Path(output_file)
    try:
        table = pl.read_csv(
            output_file,
            separator='\t',
            # The eleven line banner, which every run writes whatever was asked
            # for. Dropping it here means the header row is read as the header.
            comment_prefix='#',
            # The peptide and the best allele's name are strings, every score
            # and rank is a float, and there is nothing else. Inferring from the
            # whole file rather than a sample, because a column of integral
            # ranks - plausible for a tiny chunk - must still read as a float so
            # that chunks concatenate.
            infer_schema_length=None,
        )
    except OSError as missing:
        raise MixMHCpredRunError(
            f"MixMHCpred wrote no output to {output_file}: {missing}"
        ) from missing
    except pl.exceptions.PolarsError as unreadable:
        raise MixMHCpredRunError(
            f"Could not read MixMHCpred's output at {output_file}: {unreadable}"
        ) from unreadable

    if PEPTIDE_COLUMN not in table.columns:
        raise MixMHCpredRunError(
            f"MixMHCpred's output at {output_file} has no {PEPTIDE_COLUMN!r} column. "
            f"Found: {', '.join(table.columns) or 'nothing'}"
        )
    return table


def split_table_by_allele(
    table: pl.DataFrame,
    mixmhcpred_names: list[str],
) -> dict[str, pl.DataFrame]:
    """
    Take each allele's own two columns out of a wide MixMHCpred table.

    Args:
        table (pl.DataFrame): a table as read_prediction_table returns it.
        mixmhcpred_names (list[str]): the alleles asked for, in MixMHCpred's
            own naming.

    Returns:
        dict[str, pl.DataFrame]: one frame per allele, keyed by its MixMHCpred
            name, each holding the peptide and that allele's score and rank in
            the table's row order, under MixMHCpred's own column names. The
            names are kept rather than normalised here so that one
            representation serves both the raw output, which should read as
            MixMHCpred wrote it, and the parquet, which renames on the way out.

    Raises:
        MixMHCpredRunError: if an allele asked for has no columns in the table,
            or the table carries columns for an allele that was not asked for.
            Both mean the table is not the one these output paths are about, so
            neither is something to quietly drop.
    """
    missing = [
        name for name in mixmhcpred_names
        if score_column(name) not in table.columns or rank_column(name) not in table.columns
    ]
    if missing:
        raise MixMHCpredRunError(
            f"MixMHCpred returned no predictions for {', '.join(missing)}. "
            f"Its output holds: {', '.join(table.columns)}"
        )

    asked_for = {score_column(name) for name in mixmhcpred_names}
    asked_for |= {rank_column(name) for name in mixmhcpred_names}
    unexpected = sorted(
        column for column in table.columns
        if column not in asked_for
        and column != PEPTIDE_COLUMN
        and column not in BEST_ALLELE_COLUMNS
    )
    if unexpected:
        raise MixMHCpredRunError(
            "MixMHCpred returned predictions for alleles that were not asked for: "
            f"{', '.join(unexpected)}"
        )

    return {
        name: table.select(
            pl.col(PEPTIDE_COLUMN).cast(pl.String),
            pl.col(score_column(name)).cast(pl.Float64),
            pl.col(rank_column(name)).cast(pl.Float64),
        )
        for name in mixmhcpred_names
    }


def merge_allele_frames(allele_frames: list[pl.DataFrame]) -> pl.DataFrame:
    """
    Concatenate one allele's per-chunk frames back into peptide input order.

    Args:
        allele_frames (list[pl.DataFrame]): the allele's per-chunk frames, as
            split_table_by_allele produced them, in chunk order.

    Returns:
        pl.DataFrame: the frames end to end. Chunks finish out of order, so
            putting them back by chunk index is what restores the input peptide
            order; nothing sorts them after this, so the parquet joins back to
            the input peptide parquet row for row.

    Raises:
        MixMHCpredRunError: if there is nothing to merge.
    """
    if not allele_frames:
        raise MixMHCpredRunError("No MixMHCpred predictions to merge")
    if len(allele_frames) == 1:
        return allele_frames[0]
    return pl.concat(allele_frames, how='vertical')


def build_predictions_frame(
    predictions: pl.DataFrame,
    mixmhcpred_name: str,
    allele_slug: str,
    thresholds: BinderThresholds | None = None,
) -> pl.DataFrame:
    """
    Turn one allele's merged table into the frame that gets written to parquet.

    Args:
        predictions (pl.DataFrame): the allele's rows in peptide input order,
            under MixMHCpred's own column names, as merge_allele_frames returns
            them.
        mixmhcpred_name (str): the allele in MixMHCpred's own naming, which is
            what its score and rank columns are named after.
        allele_slug (str): the slugified allele, stored in place of MixMHCpred's
            own per-allele column names.
        thresholds (BinderThresholds | None): the rank cutoffs `bind_level` is
            derived from, or None for netMHCpan's defaults.

    Returns:
        pl.DataFrame: one row per prediction, in the order the peptides were
            given to MixMHCpred, so it lines up row for row with the input
            peptide parquet.
    """
    thresholds = thresholds or BinderThresholds()

    return predictions.rename({
        # peptide_sequence rather than Peptide to match what the peptide parquet
        # holds, so the two frames join directly.
        PEPTIDE_COLUMN: 'peptide_sequence',
        score_column(mixmhcpred_name): 'score_mix',
        rank_column(mixmhcpred_name): 'rank_mix',
    }).with_columns(
        pl.lit(allele_slug, dtype=pl.String).alias('allele_slug'),
        # Null rather than a sentinel above the weak threshold, matching the
        # absent BindLevel marker on a netMHCpan non-binder.
        pl.when(pl.col('rank_mix') <= thresholds.strong)
        .then(pl.lit('SB'))
        .when(pl.col('rank_mix') <= thresholds.weak)
        .then(pl.lit('WB'))
        .otherwise(None)
        .cast(pl.String)
        .alias('bind_level'),
    ).select(PREDICTION_COLUMNS)


def write_raw_predictions(predictions: pl.DataFrame, output_file: Path | str) -> None:
    """
    Write one allele's merged table out as MixMHCpred's own tab-separated table.

    Args:
        predictions (pl.DataFrame): the allele's rows in peptide input order,
            under MixMHCpred's own column names.
        output_file (Path | str): the path to write.

    Returns:
        None

    Note:
        Two things MixMHCpred would have written are absent, and both are
        absent on purpose. The eleven line banner names the chunk file as the
        input, so it would be wrong for a merged table, and everything it
        records is already in the run's summary. The three best-allele columns
        describe whichever allele of the batch scored best, which is a chunking
        decision rather than a fact about the peptide, so they are dropped here
        exactly as they are from the parquet.
    """
    predictions.write_csv(Path(output_file), separator='\t')
