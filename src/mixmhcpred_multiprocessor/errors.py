"""
The package's error hierarchy.

Everything raised deliberately derives from MixMHCpredMultiprocessorError, so a
pipeline can catch the whole package with one except clause, while the CLI can
still turn each kind into its own message.
"""


class MixMHCpredMultiprocessorError(Exception):
    """Base class for every error this package raises deliberately."""


class ConfigError(MixMHCpredMultiprocessorError):
    """A configuration value is missing, unknown or unusable."""


class MixMHCpredNotFoundError(ConfigError):
    """No usable MixMHCpred installation could be resolved."""


class UnknownModeError(ConfigError):
    """The requested peptide set mode is not registered."""


class UnknownSourceError(ConfigError):
    """The requested source is not registered for the requested mode."""


class PreparationNotSupportedError(ConfigError):
    """The requested mode has no preparation step."""


class UnknownAlleleError(ConfigError):
    """An allele could not be resolved to a name MixMHCpred knows."""


class PeptideInputError(MixMHCpredMultiprocessorError):
    """The peptide input is missing, malformed, or not what it claims to be."""


class MixMHCpredRunError(MixMHCpredMultiprocessorError):
    """A MixMHCpred process failed, or returned less than it was asked for."""


class PredictionFailedError(MixMHCpredMultiprocessorError):
    """One or more prediction runs failed under strict=True."""
