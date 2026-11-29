"""
The boundary between a finished prediction and where it is kept.

`modes` is the input half of this package: it knows how a peptide set arrives.
This is the output half, and it exists for the same reason - nothing upstream of
the written file cares where the file goes. MixMHCpred produces a score and a
rank per peptide per allele either way.

What differs between places to keep predictions is more than the path:

    how many files one prediction becomes. A folder gets one parquet per
    allele per length. The shared datastore gets up to three: the full score
    distribution, and the strong and weak binders as separate categories,
    because that is what its layout has a segment for.

    what "already done" means. A run is skipped when its output is already
    there, so a destination that writes several files has to say whether all
    of them are, and a destination whose files can legitimately be empty has
    to write the empty one rather than leave a gap that reads as unfinished.

    how a file is written. A plain folder writes it here. The shared datastore
    writes it through the package that owns the layout, which applies its own
    compression and its own atomic replace.

Two destinations is not many, and the protocol is deliberately two methods
rather than plugin machinery. The point is that `predict` builds no paths and
writes no files itself, so a third place to put predictions is a new object
here and nothing else.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import polars as pl

from mixmhcpred_multiprocessor.alleles import ResolvedAllele
from mixmhcpred_multiprocessor.modes.base import PeptideFile


@dataclass(frozen=True)
class PredictionTargets:
    """
    The files one allele-by-length prediction will write.

    Attributes:
        primary (Path): the file that names the run in reports and summaries.
            For a destination writing several files this is the one a person
            would look for first, not an arbitrary member of `outputs`.
        outputs (tuple[Path, ...]): every file the run writes, including
            `primary`. This is what gets removed when a run fails, so it has to
            be complete: a file left out would survive a failure and then be
            read as though it belonged to the run that failed.
        raw (Path | None): the full score distribution, if it is being kept.
            Reported separately because it is optional and much the largest.
    """
    primary: Path
    outputs: tuple[Path, ...]
    raw: Path | None = None


@runtime_checkable
class PredictionDestination(Protocol):
    """A place to keep predictions, and the layout it keeps them in."""

    name: str

    def targets(self, peptide_file: PeptideFile, allele: ResolvedAllele) -> PredictionTargets:
        """
        Work out where one prediction's files will go.

        Called while planning, before anything is predicted, so that a run whose
        output is already present can be skipped without starting MixMHCpred.
        It must not create anything.

        Args:
            peptide_file (PeptideFile): the peptides being predicted.
            allele (ResolvedAllele): the allele they are being predicted for.

        Returns:
            PredictionTargets: the files this prediction will write.
        """
        ...

    def is_complete(self, targets: PredictionTargets) -> bool:
        """
        Whether this prediction has already been written in full.

        The destination decides rather than `predict`, because what counts as
        complete depends on the layout. A destination that writes a file per
        binding category has to treat a legitimately empty category as done,
        which it can only do if it wrote the empty file in the first place.

        Args:
            targets (PredictionTargets): the files the run would write.

        Returns:
            bool: True if the run can be skipped.
        """
        ...

    def write(
        self,
        peptide_file: PeptideFile,
        allele: ResolvedAllele,
        predictions: pl.DataFrame,
        table: pl.DataFrame,
    ) -> PredictionTargets:
        """
        Write one prediction's files.

        Args:
            peptide_file (PeptideFile): the peptides that were predicted.
            allele (ResolvedAllele): the allele they were predicted for.
            predictions (pl.DataFrame): this package's own schema -
                `allele_slug`, `peptide_sequence`, `score_mix`, `rank_mix`,
                `bind_level` - in peptide input order.
            table (pl.DataFrame): MixMHCpred's own wide table, with its own
                column names, for a destination that keeps the predictor's
                output as it came rather than this package's rendering of it.

        Returns:
            PredictionTargets: the files actually written. A destination may
                write fewer than it planned - an absent raw file, say - and the
                summary reports what happened rather than what was intended.
        """
        ...
