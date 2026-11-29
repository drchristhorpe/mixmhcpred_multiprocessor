"""
The datastore peptide source: the shared deduplicated peptide register.

    <datastore>/processed_data/peptides/<length>/<first_residue>.parquet

A hundred shards - five lengths by twenty residues - holding every peptide that
any proteome, protein or variant tier in the datastore contains, each stored
once however many proteins contain it. That deduplication is the point: the
register is about 97 million peptides where the per-protein tables that produced
it hold about 106 million occurrences, and a predictor should pay for the former.

A shard is a peptide set like any other as far as this package is concerned, so
the shard's first residue becomes the `dataset` name. That is not a cosmetic
choice: predictions are sharded on the same `(length, first_residue)` key as the
register, so the dataset name is what carries the residue through to the output
path. `shard_residue` on the destination is the escape hatch for the case where
the two come apart.

The paths come from `peptide_datastore`, which the preprocessor that writes the
register imports too, so neither side can drift from the other's idea of where a
shard lives.
"""

from pathlib import Path

import polars as pl

from mixmhcpred_multiprocessor.errors import PeptideInputError
from mixmhcpred_multiprocessor.modes.base import PeptideFile


class DatastoreSource:
    """
    Reads peptide shards out of the shared datastore's register.

    Args:
        lengths (tuple[int, ...] | None): the lengths the register is expected
            to hold, used only to look for shards. Normally left to the config.
    """

    name = 'datastore'

    def discover(self, input_folder: Path, lengths: tuple[int, ...] | None) -> list[PeptideFile]:
        """
        Find the register shards to predict.

        Args:
            input_folder (Path): the datastore root, i.e. the directory holding
                `inputs`, `raw` and `processed_data`.
            lengths (tuple[int, ...] | None): the peptide lengths wanted, or
                None for every length the register holds.

        Returns:
            list[PeptideFile]: one entry per shard, ordered by length then
                residue, with the shard's first residue as the dataset name.

        Raises:
            PeptideInputError: if the datastore holds no register, or lacks a
                requested length.
        """
        store = _store(input_folder)
        register = store.processed / 'peptides'
        if not register.is_dir():
            raise PeptideInputError(
                f"No peptide register at {register}. The datastore source expects a "
                "datastore root whose processed_data/peptides holds the register "
                "written by proteome_preprocessor."
            )

        found: dict[int, list[Path]] = {}
        for candidate in sorted(register.iterdir()):
            if not candidate.is_dir() or not candidate.name.isdigit():
                continue
            # Asked of the contract rather than globbed, so this agrees with the
            # preprocessor about what a shard is called.
            shards = store.peptide_shards(int(candidate.name))
            if shards:
                found[int(candidate.name)] = shards

        if not found:
            raise PeptideInputError(f"The peptide register at {register} holds no shards")

        # An explicitly requested length that is absent is an error, not a
        # silent skip: a run that quietly predicts four of the five lengths
        # asked for is worse than one that stops.
        if lengths is not None:
            missing = [length for length in lengths if length not in found]
            if missing:
                available = ', '.join(str(length) for length in sorted(found))
                raise PeptideInputError(
                    f"The register at {register} has no shards for "
                    f"{', '.join(str(length) for length in missing)}. Found: {available}"
                )
            wanted = sorted(set(lengths))
        else:
            wanted = sorted(found)

        return [
            PeptideFile(
                length=length,
                path=path,
                # The shard's first residue, recovered through the contract's
                # own inverse rather than by slicing the filename.
                dataset=type(store).residue_from_path(path),
            )
            for length in wanted
            for path in found[length]
        ]

    def read_peptides(self, peptide_file: PeptideFile, peptide_column: str) -> list[str]:
        """
        Read one register shard's peptides.

        Args:
            peptide_file (PeptideFile): the shard to read.
            peptide_column (str): the column holding the peptide sequences.

        Returns:
            list[str]: the peptides, in shard order - which is sorted, because
                the register is written sorted within each shard.

        Raises:
            PeptideInputError: if the column is missing, holds nulls, or the
                shard does not hold what its path claims.
        """
        try:
            frame = pl.read_parquet(peptide_file.path, columns=[peptide_column])
        except pl.exceptions.ColumnNotFoundError as missing_column:
            available = ', '.join(pl.scan_parquet(peptide_file.path).collect_schema().names())
            raise PeptideInputError(
                f"{peptide_file.path} has no {peptide_column!r} column. Found: {available}"
            ) from missing_column

        peptides = frame[peptide_column]
        if peptides.len() == 0:
            raise PeptideInputError(f"{peptide_file.path} holds no peptides")
        if peptides.null_count():
            raise PeptideInputError(
                f"{peptide_file.path} has {peptides.null_count()} null peptides "
                f"in {peptide_column!r}"
            )

        # Both halves of the shard key are checked, as frame-wide aggregates so
        # the cost does not scale with the number of peptides. This is cheap and
        # it is the one place a datastore pointed at the wrong root, or a shard
        # written by a different sharding rule, becomes visible - the alternative
        # is predictions filed under a residue they do not belong to, which
        # nothing downstream would ever flag.
        peptide_lengths = peptides.str.len_chars()
        shortest, longest = peptide_lengths.min(), peptide_lengths.max()
        if shortest != peptide_file.length or longest != peptide_file.length:
            observed = f"{shortest}" if shortest == longest else f"{shortest}-{longest}"
            raise PeptideInputError(
                f"{peptide_file.path} is a {peptide_file.length}mer shard but holds "
                f"peptides of length {observed}"
            )

        residues = peptides.str.slice(0, 1).unique().to_list()
        if residues != [peptide_file.dataset]:
            raise PeptideInputError(
                f"{peptide_file.path} is the {peptide_file.dataset} shard but holds peptides "
                f"starting with {', '.join(sorted(residues))}"
            )
        return peptides.to_list()


def _store(root: Path):
    # Imported lazily, and reported as a configuration problem rather than an
    # ImportError, because the datastore mode is an extra: an install that only
    # predicts folders of parquet should not have to carry it.
    try:
        from peptide_datastore import Datastore
    except ImportError as not_installed:
        raise PeptideInputError(
            "The datastore mode needs peptide_datastore, which is not installed. "
            "Install this package with its 'datastore' extra."
        ) from not_installed

    root = Path(root)
    if not root.is_dir():
        raise PeptideInputError(f"No datastore at {root}")
    return Datastore(root)
