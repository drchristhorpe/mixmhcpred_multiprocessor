"""
The datastore mode: the shared deduplicated peptide register.

Deliberately has no preparer. The register is built by `proteome_preprocessor`,
which downloads the proteomes, k-merises them, deduplicates across every protein
and proteome that contains a peptide, and folds in the variant tiers. That is a
pipeline in its own right, not a step this package should grow a second,
divergent copy of - and a predictor that could rebuild the register would be a
predictor that could quietly rebuild it differently.

So `prepare` is not supported for this mode, and the registry says so by name.
Preparing the register is `uv run proteome-preprocessor run` in that repo.
"""

from mixmhcpred_multiprocessor.modes.base import Mode
from mixmhcpred_multiprocessor.modes.datastore.source import DatastoreSource


DATASTORE_MODE = Mode(
    name='datastore',
    sources={DatastoreSource.name: DatastoreSource()},
    default_source=DatastoreSource.name,
    preparer=None,
)
