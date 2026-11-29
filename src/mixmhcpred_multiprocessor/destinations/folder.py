"""
Predictions as a folder tree, one parquet per allele per length.

    <predictions>/<allele_slug>/<N>mers/<dataset>.parquet

This is the package's own layout and its default, deliberately the same as
netmhcpan_multiprocessor's so that one pipeline can run both predictors over a
peptide set and put the outputs side by side. The parquet is in the same row
order as the peptide parquet it came from, so the two join positionally as well
as on `peptide_sequence`.
"""

import os
from pathlib import Path

import polars as pl

from mixmhcpred_multiprocessor.alleles import ResolvedAllele
from mixmhcpred_multiprocessor.destinations.base import PredictionTargets
from mixmhcpred_multiprocessor.modes.base import PeptideFile
from mixmhcpred_multiprocessor.parsing import write_raw_predictions


class FolderDestination:
    """
    Writes predictions into a folder tree.

    Args:
        output_folder (Path): the root the allele folders go under.
        raw_output_folder (Path | None): where to keep MixMHCpred's own tables,
            or None to discard them. They are the predictor's output as it came,
            kept for checking this package's reading of it rather than for use.
    """

    name = 'folder'

    def __init__(self, output_folder: Path, raw_output_folder: Path | None = None) -> None:
        self.output_folder = Path(output_folder)
        self.raw_output_folder = Path(raw_output_folder) if raw_output_folder else None

    def targets(self, peptide_file: PeptideFile, allele: ResolvedAllele) -> PredictionTargets:
        """
        Where one allele-by-length prediction goes. See PredictionDestination.

        Args:
            peptide_file (PeptideFile): the peptides being predicted.
            allele (ResolvedAllele): the allele they are being predicted for.

        Returns:
            PredictionTargets: the parquet, and the raw table if one is kept.
        """
        parquet_path = (
            self.output_folder / allele.slug
            / f"{peptide_file.length}mers" / f"{peptide_file.dataset}.parquet"
        )
        raw_path = None
        if self.raw_output_folder is not None:
            raw_path = self.raw_output_folder / (
                f"{peptide_file.dataset}__{peptide_file.length}mers_{allele.slug}.tsv"
            )
        outputs = (parquet_path,) if raw_path is None else (parquet_path, raw_path)
        return PredictionTargets(primary=parquet_path, outputs=outputs, raw=raw_path)

    def is_complete(self, targets: PredictionTargets) -> bool:
        """
        Whether the parquet is already there.

        Only the parquet is checked, not the raw table. The raw table is a
        by-product kept for inspection, and a run that was done once without it
        is not worth repeating just to produce one.

        Args:
            targets (PredictionTargets): the files the run would write.

        Returns:
            bool: True if the prediction parquet exists.
        """
        return targets.primary.exists()

    def write(
        self,
        peptide_file: PeptideFile,
        allele: ResolvedAllele,
        predictions: pl.DataFrame,
        table: pl.DataFrame,
    ) -> PredictionTargets:
        """
        Write the prediction parquet, and the raw table if one is wanted.

        Args:
            peptide_file (PeptideFile): the peptides that were predicted.
            allele (ResolvedAllele): the allele they were predicted for.
            predictions (pl.DataFrame): this package's schema, in input order.
            table (pl.DataFrame): MixMHCpred's own wide table.

        Returns:
            PredictionTargets: the files written.
        """
        targets = self.targets(peptide_file, allele)
        if targets.raw is not None:
            targets.raw.parent.mkdir(parents=True, exist_ok=True)
            write_raw_predictions(table, targets.raw)
        write_parquet_atomically(predictions, targets.primary)
        return targets


def write_parquet_atomically(frame: pl.DataFrame, parquet_path: Path) -> None:
    """
    Write a parquet by writing it beside the target and moving it into place.

    os.replace is atomic within a filesystem, so an interrupted run leaves
    either the previous file or none, never a half written one that reads as a
    short peptide set.

    Args:
        frame (pl.DataFrame): what to write.
        parquet_path (Path): where to write it. Parent directories are created.
    """
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    # Named for this process, so that two runs writing the same output at once
    # cannot publish or delete each other's half-written file.
    partial_path = parquet_path.with_name(f"{parquet_path.name}.{os.getpid()}.partial")
    try:
        frame.write_parquet(partial_path)
        os.replace(partial_path, parquet_path)
    finally:
        partial_path.unlink(missing_ok=True)
