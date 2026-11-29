"""
The delivered datastore layout, and how shards are assembled into it.

Prediction has to happen a shard at a time: a prediction is held in memory
between being assembled and being written, so the register's hundred shards for
thirty-two alleles is three billion rows at once and one shard is forty-seven
million. But a shard is not a useful thing to read. What is wanted is a file per
allele:

    processed_data/predictions/{method}/{allele_slug}__{sb|wb}.parquet
    raw/predictions/{method}/{allele_slug}/{length}mer.parquet

So the two concerns are separated. `DatastoreDestination` writes the sharded
layout into a staging area, and this module reads that back and writes the files
above. The staging area is inside the datastore's own `tmp/`, and is removed once
assembly has succeeded - not before, because an assembly interrupted halfway
through has to be resumable from the shards rather than by re-predicting.

Both layouts are `peptide_datastore`'s. The contract separates them -
`predictions()` and `raw_predictions()` for what is delivered,
`staging_predictions()` for what is on the way there - so nothing here builds a
path by joining strings, and the preprocessor and every predictor agree on both.

What the flat shape costs, written down because neither cost is an oversight:

    "Which peptides have no score for this allele" is not a shard-local
    anti-join. It is a scan of one file per allele - about seven and a half
    million binder rows, or nineteen million raw rows per length - rather than
    one shard against one shard.

    Updating an allele after the register grows rewrites its whole file. That
    costs no extra bytes, since new peptides land across all twenty residues
    and the sharded layout would rewrite every shard too. What it costs is
    parallelism, because a hundred shards can be written at once and one file
    cannot, and resumability, because a failure part-way through one file loses
    more than a failure in one shard.

Keeping sorted order is what makes either tolerable, and the sort comes free in
one direction: every peptide in the `A` shard starts with `A`, so concatenating
shards in residue order is already sorted by peptide. Across lengths it is not,
so the binder files are sorted explicitly.
"""

import shutil
from pathlib import Path

import polars as pl

from mixmhcpred_multiprocessor.destinations.datastore import (
    CATEGORY_COLUMNS,
    SHARD_COLUMNS,
    STRONG_BINDER_CATEGORY,
    WEAK_BINDER_CATEGORY,
)


BINDER_CATEGORIES = (STRONG_BINDER_CATEGORY, WEAK_BINDER_CATEGORY)


def _as_store(datastore_root):
    # These functions take a root rather than a store so that a caller holding
    # only a path - the CLI, a config - does not have to build one. A Datastore
    # is a Path and nothing else, so making one per call costs nothing. An
    # already-built store is passed through, which is what assembly does.
    # Tested by type rather than by duck-typing on `.root`, because pathlib's
    # Path has a `root` of its own and would be mistaken for a store.
    from peptide_datastore import Datastore

    if isinstance(datastore_root, (str, Path)):
        return Datastore(datastore_root)
    return datastore_root


def staging_root(datastore_root: Path | str, method: str) -> Path:
    """
    Where the sharded intermediates for one method live.

    Inside the datastore's own `tmp/`, so it is on the same filesystem as the
    files it will be assembled into: `os.replace` is only atomic within one, and
    a staging area on another volume would quietly turn every write into a copy.

    Args:
        datastore_root (Path | str): the datastore.
        method (str): the predictor and version.

    Returns:
        Path: a directory to root a staging `Datastore` at. It holds the same
            trees the real datastore does, so the destination that writes into
            it needs to know nothing about staging.
    """
    return _as_store(datastore_root).staging(method)


def binder_file(datastore_root: Path | str, method: str, allele_slug: str, category: str) -> Path:
    """
    The delivered file holding one allele's binders of one category.

    One file for every length and every first residue, because what a reader
    wants is this allele's binders, not a hundred files of them.

    Args:
        datastore_root (Path | str): the datastore.
        method (str): the predictor and version, e.g. 'mixmhcpred3.0'.
        allele_slug (str): the allele, slugged by `peptide_datastore`.
        category (str): 'sb' or 'wb'.

    Returns:
        Path: the parquet's path, e.g. `hla_a_01_01__sb.parquet`. The double
            underscore is the contract's: a slug contains single underscores, so
            splitting `hla_a_01_01_sb` on one cannot say where the allele ends.
    """
    return _as_store(datastore_root).predictions(method, allele_slug, category)


def raw_file(datastore_root: Path | str, method: str, allele_slug: str, length: int) -> Path:
    """
    The delivered file holding one allele's every score at one length.

    Split by length rather than kept as one file per allele because the raw
    distribution is about forty times the size of the binders. It is also the
    record of what has been scored: a peptide absent from a binder file is
    either unscored or a scored non-binder, and only this distinguishes them.

    Args:
        datastore_root (Path | str): the datastore.
        method (str): the predictor and version.
        allele_slug (str): the allele, slugged by `peptide_datastore`.
        length (int): the peptide length.

    Returns:
        Path: the parquet's path.
    """
    return _as_store(datastore_root).raw_predictions(method, allele_slug, length)


def delivered_files(
    datastore_root: Path | str,
    method: str,
    allele_slug: str,
    lengths,
    keep_raw: bool = True,
) -> list[Path]:
    """
    Every file a complete allele should have in the delivered layout.

    Args:
        datastore_root (Path | str): the datastore.
        method (str): the predictor and version.
        allele_slug (str): the allele.
        lengths: the peptide lengths covered.
        keep_raw (bool): whether the raw files are expected.

    Returns:
        list[Path]: the two binder files, plus one raw file per length.
    """
    files = [
        binder_file(datastore_root, method, allele_slug, category)
        for category in BINDER_CATEGORIES
    ]
    if keep_raw:
        files.extend(
            raw_file(datastore_root, method, allele_slug, length) for length in lengths
        )
    return files


def assemble_allele(
    store,
    method: str,
    allele_slug: str,
    lengths,
    keep_raw: bool = True,
) -> list[Path]:
    """
    Assemble one allele's staged shards into the delivered files.

    One store, not two. The contract resolves the staging area itself - its
    `staging_predictions` and `staging_raw` are already under `tmp/` - so a
    second `Datastore` rooted at the staging directory would nest it twice.
    That mistake is invisible to a test in which the same helper both writes and
    reads, which is why this says so here.

    Args:
        store: the `peptide_datastore.Datastore`. Staged shards are read from it
            and delivered files written to it; both paths come from the contract.
        method (str): the predictor and version.
        allele_slug (str): the allele to assemble.
        lengths: the peptide lengths to cover.
        keep_raw (bool): whether to assemble the raw files too.

    Returns:
        list[Path]: the files written, in the order they were written.

    Raises:
        FileNotFoundError: if a shard this allele needs was never staged. Raised
            rather than skipped, because a quietly short output file is the one
            failure nothing downstream could detect.
    """
    written = []

    if keep_raw:
        for length in lengths:
            shards = _raw_shards(store, method, allele_slug, length)
            destination = raw_file(store, method, allele_slug, length)
            # Streamed rather than collected: nineteen million rows per length
            # per allele, and polars reads the row count from the footer.
            # Concatenated in residue order, which is already sorted by peptide
            # - every peptide in the A shard starts with A - so no sort is
            # needed here and none is done.
            frame = pl.concat(
                [pl.scan_parquet(shard) for shard in shards], how='vertical',
            ).select(SHARD_COLUMNS)
            store.write_parquet(frame, destination)
            written.append(destination)

    for category in BINDER_CATEGORIES:
        shards = _binder_shards(store, method, allele_slug, category, lengths)
        destination = binder_file(store, method, allele_slug, category)
        # Collected rather than streamed, because this one is sorted and a sort
        # cannot stream. Affordable precisely because it is the binders: a few
        # million rows per allele rather than a hundred million.
        frame = pl.concat(
            [pl.read_parquet(shard) for shard in shards], how='vertical',
        ).select(CATEGORY_COLUMNS).sort('peptide_length', 'peptide_sequence')
        store.write_parquet(frame, destination)
        written.append(destination)

    return written


def clear_staging(datastore_root: Path | str, method: str) -> None:
    """
    Remove one method's staging area.

    Called only once every allele has been assembled. An assembly interrupted
    halfway through has to be resumable from the shards, so removing them
    earlier would turn an interruption into a re-prediction.

    Args:
        datastore_root (Path | str): the datastore.
        method (str): the predictor and version.

    Returns:
        None
    """
    shutil.rmtree(staging_root(datastore_root, method), ignore_errors=True)


def _raw_shards(store, method: str, allele_slug: str, length: int) -> list[Path]:
    # In residue order, which is what makes the concatenation sorted. Asked of
    # the contract rather than globbed here, so the layout stays in one place.
    shards = store.staging_raw_shards(method, allele_slug, length)
    if not shards:
        raise FileNotFoundError(
            f"No staged raw shards for {allele_slug} at {length}mers under "
            f"{store.staging(method)}"
        )
    return shards


def _binder_shards(store, method: str, allele_slug: str, category: str, lengths) -> list[Path]:
    # Length-major, then residue, so the concatenation is in the order the
    # explicit sort will put it in anyway - which makes the sort nearly free.
    shards = []
    for length in lengths:
        found = store.staging_shards(method, allele_slug, category, length)
        if not found:
            raise FileNotFoundError(
                f"No staged {category} shards for {allele_slug} at {length}mers"
            )
        shards.extend(found)
    return shards


__all__ = [
    'BINDER_CATEGORIES',
    'assemble_allele',
    'binder_file',
    'clear_staging',
    'delivered_files',
    'raw_file',
    'staging_root',
]
