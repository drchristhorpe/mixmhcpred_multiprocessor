"""
Run MixMHCpred over peptide parquet sets in parallel, from a CLI or a pipeline.

Two steps, each callable as a function or a command, and the CLI is a thin
layer over exactly the functions a pipeline would call:

    prepare   a FASTA in, one peptide parquet per length out
    predict   peptide parquet in, one prediction parquet per length per allele out

The layout written by one is the layout read by the other:

    <peptides>/<N>mers/<dataset>.parquet
    <predictions>/<allele_slug>/<N>mers/<dataset>.parquet

and the prediction parquet is in the same row order as the peptide parquet it
came from, so the two join positionally as well as on `peptide_sequence`.

It is deliberately the same shape, the same layout and the same allele slugs as
netmhcpan_multiprocessor, so that one pipeline can run both predictors over the
same peptide set and put their outputs side by side. The score and rank columns
carry a `_mix` suffix to keep them apart once joined.

A minimal run, with MixMHCpred found through $MIXMHCPRED:

    from mixmhcpred_multiprocessor import predict

    result = predict(
        input_folder='peptides/influenza',
        output_folder='predictions',
        alleles=['HLA-A*02:01'],
    )
    print(result.peptide_count, 'predictions in', f"{result.elapsed_seconds:.1f}s")

The other way to run it is against the shared peptide datastore - one
deduplicated register of every peptide in every proteome, protein and variant
tier - whose layout `peptide_datastore` owns rather than this package. A whole
register is run a shard at a time, because a prediction is held in memory
between being assembled and being written:

    from mixmhcpred_multiprocessor import predict_datastore, datastore_status

    status = datastore_status('/path/to/new_datastore', 'inputs/alleles.csv')
    result = predict_datastore('/path/to/new_datastore', 'inputs/alleles.csv')
    print(f"{result.score_count:,} scores at {result.scores_per_second:,.0f}/s")

Both are a function first and a command second: the CLI builds a config and
calls exactly what a pipeline or an agent would call, so there is no path
through the CLI that a caller cannot also take.
"""

from mixmhcpred_multiprocessor.alleles import (
    ResolvedAllele,
    build_allele_index,
    list_alleles,
    resolve_allele,
    resolve_alleles,
    slugify,
)
from mixmhcpred_multiprocessor.chunking import (
    MINIMUM_AUTOMATIC_SCORES,
    PeptideChunk,
    plan_chunk_size,
)
from mixmhcpred_multiprocessor.config import (
    DEFAULT_PREPARE_LENGTHS,
    MIXMHCPRED_ENVIRONMENT_VARIABLE,
    PredictionConfig,
    PrepareConfig,
    read_config_file,
)
from mixmhcpred_multiprocessor.cores import (
    QOS_CLAMPS,
    WORKER_KEYWORDS,
    core_counts,
    describe_cores,
    resolve_qos,
    resolve_workers,
)
from mixmhcpred_multiprocessor.errors import (
    ConfigError,
    MixMHCpredMultiprocessorError,
    MixMHCpredNotFoundError,
    MixMHCpredRunError,
    PeptideInputError,
    PredictionFailedError,
    PreparationNotSupportedError,
    UnknownAlleleError,
    UnknownModeError,
    UnknownSourceError,
)
from mixmhcpred_multiprocessor.install import MixMHCpredInstall, resolve_install
from mixmhcpred_multiprocessor.modes import (
    DEFAULT_MODE,
    PeptideFile,
    PreparedFile,
    PrepareResult,
    get_preparer,
    registered_modes,
    registered_sources,
)
from mixmhcpred_multiprocessor.datastore import (
    DEFAULT_METHOD,
    DatastoreResult,
    DatastoreStatus,
    ShardResult,
    datastore_status,
    load_settings,
    predict_datastore,
    read_allele_file,
)
from mixmhcpred_multiprocessor.destinations import (
    DatastoreDestination,
    FolderDestination,
    PredictionDestination,
    PredictionTargets,
)
from mixmhcpred_multiprocessor.parsing import (
    PREDICTION_COLUMNS,
    BinderThresholds,
)
from mixmhcpred_multiprocessor.predict import PredictionResult, RunResult, predict
from mixmhcpred_multiprocessor.progress import NullProgressReporter, ProgressReporter


__version__ = '0.1.0'


def prepare(config: PrepareConfig | dict | None = None, **settings) -> PrepareResult:
    """
    Build a peptide set for prediction.

    Args:
        config (PrepareConfig | dict | None): the run's settings, as a config
            object or the dictionary a pipeline is likely to already hold.
        **settings: config keys given as keyword arguments, merged over config.

    Returns:
        PrepareResult: the peptide files written, one per length, in the layout
            predict() reads.

    Raises:
        ConfigError: if the settings are unusable, or the mode's optional
            dependencies are absent.
        PreparationNotSupportedError: if the mode has no preparation step.
        PeptideInputError: if the input yields no peptides at some length.
    """
    if isinstance(config, PrepareConfig) and not settings:
        resolved = config
    elif isinstance(config, PrepareConfig):
        base = {name: getattr(config, name) for name in config.__dataclass_fields__}
        resolved = PrepareConfig.from_dict({**base, **settings})
    else:
        resolved = PrepareConfig.from_dict({**(config or {}), **settings})
    return get_preparer(resolved.mode).prepare(resolved)


__all__ = [
    'BinderThresholds',
    'ConfigError',
    'DEFAULT_METHOD',
    'DEFAULT_MODE',
    'DEFAULT_PREPARE_LENGTHS',
    'DatastoreDestination',
    'DatastoreResult',
    'DatastoreStatus',
    'FolderDestination',
    'PredictionDestination',
    'PredictionTargets',
    'ShardResult',
    'datastore_status',
    'load_settings',
    'predict_datastore',
    'read_allele_file',
    'MINIMUM_AUTOMATIC_SCORES',
    'MIXMHCPRED_ENVIRONMENT_VARIABLE',
    'MixMHCpredInstall',
    'MixMHCpredMultiprocessorError',
    'MixMHCpredNotFoundError',
    'MixMHCpredRunError',
    'NullProgressReporter',
    'PREDICTION_COLUMNS',
    'QOS_CLAMPS',
    'WORKER_KEYWORDS',
    'PeptideChunk',
    'PeptideFile',
    'PeptideInputError',
    'PredictionConfig',
    'PredictionFailedError',
    'PredictionResult',
    'PrepareConfig',
    'PrepareResult',
    'PreparationNotSupportedError',
    'PreparedFile',
    'ProgressReporter',
    'ResolvedAllele',
    'RunResult',
    'UnknownAlleleError',
    'UnknownModeError',
    'UnknownSourceError',
    '__version__',
    'build_allele_index',
    'core_counts',
    'describe_cores',
    'get_preparer',
    'list_alleles',
    'plan_chunk_size',
    'predict',
    'prepare',
    'read_config_file',
    'registered_modes',
    'registered_sources',
    'resolve_allele',
    'resolve_alleles',
    'resolve_install',
    'resolve_qos',
    'resolve_workers',
    'slugify',
]
