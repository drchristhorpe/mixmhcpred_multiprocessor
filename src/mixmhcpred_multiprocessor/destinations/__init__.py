"""
Where predictions are kept.

Two places, and they are chosen by what the run is for rather than configured
independently of it:

    folder      this package's own layout, one parquet per allele per length.
                The default, and the same layout netmhcpan_multiprocessor
                writes, so two predictors' output sits side by side.
    datastore   the shared peptide datastore, whose layout is owned by the
                `peptide_datastore` package rather than by this one.

A destination is built from the config, not looked up by name, because each
takes different things - a folder takes two folders, the datastore takes a store
object and a method name - and a registry that had to describe those differences
would be longer than the two constructors it replaced.

For the datastore there is a second step. `DatastoreDestination` writes the
sharded layout, which is the unit prediction can afford; `assembly` turns those
shards into the delivered one file per allele, which is the unit a reader wants.
"""

from mixmhcpred_multiprocessor.destinations.assembly import (
    BINDER_CATEGORIES,
    assemble_allele,
    binder_file,
    clear_staging,
    delivered_files,
    raw_file,
    staging_root,
)
from mixmhcpred_multiprocessor.destinations.base import (
    PredictionDestination,
    PredictionTargets,
)
from mixmhcpred_multiprocessor.destinations.datastore import (
    CATEGORY_COLUMNS,
    DEFAULT_METHOD,
    SHARD_COLUMNS,
    STRONG_BINDER_CATEGORY,
    WEAK_BINDER_CATEGORY,
    DatastoreDestination,
)
from mixmhcpred_multiprocessor.destinations.folder import (
    FolderDestination,
    write_parquet_atomically,
)


__all__ = [
    'BINDER_CATEGORIES',
    'CATEGORY_COLUMNS',
    'DEFAULT_METHOD',
    'assemble_allele',
    'binder_file',
    'clear_staging',
    'delivered_files',
    'raw_file',
    'staging_root',
    'DatastoreDestination',
    'FolderDestination',
    'PredictionDestination',
    'PredictionTargets',
    'SHARD_COLUMNS',
    'STRONG_BINDER_CATEGORY',
    'WEAK_BINDER_CATEGORY',
    'write_parquet_atomically',
]
