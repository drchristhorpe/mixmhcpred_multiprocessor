"""
Configuration for the two things this package does.

One frozen dataclass per command, each the single source of truth for it. The
CLI builds one of these and calls exactly the function a pipeline would, so
there is no path through the CLI that a caller cannot also take.

Both accept a plain dictionary, because a pipeline usually already holds its
settings as one, and both validate at construction: a folder that is not there,
a mode that is not registered, a peptide length MixMHCpred cannot score or an
allele it has never heard of should stop the run in its first second, not after
the first long prediction.
"""

import json
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from mixmhcpred_multiprocessor.cores import (
    ALL_CORES,
    resolve_qos,
    resolve_workers,
)
from mixmhcpred_multiprocessor.destinations import (
    DEFAULT_METHOD,
    DatastoreDestination,
    FolderDestination,
)
from mixmhcpred_multiprocessor.errors import ConfigError
from mixmhcpred_multiprocessor.install import (
    MIXMHCPRED_ENVIRONMENT_VARIABLE,
    resolve_install,
)
from mixmhcpred_multiprocessor.modes import (
    DATASTORE_MODE,
    DEFAULT_MODE,
    get_preparer,
    resolve_source,
)
from mixmhcpred_multiprocessor.parsing import (
    DEFAULT_STRONG_BINDER_RANK,
    DEFAULT_WEAK_BINDER_RANK,
    MAXIMUM_PEPTIDE_LENGTH,
    MINIMUM_PEPTIDE_LENGTH,
    BinderThresholds,
)


# The lengths prepared when none are asked for. 8 to 12 covers what is
# presented by class I in practice; MixMHCpred will score 13mers and 14mers too,
# and the only reason they are not here by default is that they are rarely
# wanted and each length costs a whole pass over the proteome.
DEFAULT_PREPARE_LENGTHS = (8, 9, 10, 11, 12)

# Singular spellings accepted in a config dictionary, because 'allele' and
# 'length' read better than their plurals when only one is being given.
FIELD_ALIASES = {
    'allele': 'alleles',
    'length': 'lengths',
    'mixmhcpred': 'mixmhcpred_path',
    'python': 'python_path',
    'input': 'input_path',
}


def _coerce_lengths(lengths, required: bool) -> tuple[int, ...] | None:
    if lengths is None:
        return None
    # A string is iterable, so without this '11' would be read character by
    # character as the single length 1 - and '9' would work, which is exactly
    # how a caller ends up trusting the broken form.
    if isinstance(lengths, (int, str, bytes)):
        lengths = [lengths]
    try:
        coerced = sorted({int(length) for length in lengths})
    except (TypeError, ValueError) as bad_length:
        raise ConfigError(f"lengths must be whole numbers, got {lengths!r}") from bad_length
    if not coerced:
        if required:
            raise ConfigError("At least one length is needed")
        raise ConfigError("lengths was given but empty; leave it unset to predict every length found")
    unscorable = [
        length for length in coerced
        if not MINIMUM_PEPTIDE_LENGTH <= length <= MAXIMUM_PEPTIDE_LENGTH
    ]
    if unscorable:
        # Checked here rather than left to the predictor, which reports a length
        # it cannot handle by printing a message and exiting 0 - after the
        # peptides have been k-merised and the chunks written.
        raise ConfigError(
            f"MixMHCpred scores peptides of {MINIMUM_PEPTIDE_LENGTH} to "
            f"{MAXIMUM_PEPTIDE_LENGTH} residues; cannot use {sorted(unscorable)}"
        )
    return tuple(coerced)


def _coerce_strings(values) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        values = [values]
    return tuple(str(value) for value in values)


def normalise_config_keys(mapping: dict, config_class) -> dict:
    """
    Resolve a config mapping's aliases onto field names, rejecting what does not fit.

    Args:
        mapping (dict): config keys as supplied, aliases and all.
        config_class (type): the config dataclass the keys are for.

    Returns:
        dict: the same values under their field names.

    Raises:
        ConfigError: if a key is not a field of that config, or an alias and its
            own field name are both present.

    Note:
        Called at each mapping's own boundary, before anything is merged. Two
        already-normalised mappings can then be merged freely - which is what
        lets a keyword argument override a config object, and a command line
        option override a config file, without either looking like a conflict.
    """
    known = {field.name for field in fields(config_class)}
    values: dict = {}
    supplied_as: dict = {}
    for key, value in dict(mapping).items():
        name = FIELD_ALIASES.get(key, key)
        if name not in known:
            raise ConfigError(
                f"Unknown config key {key!r} for {config_class.__name__}. "
                f"Valid keys: {', '.join(sorted(known))}"
            )
        if name in values:
            # An alias and its own name in one mapping, e.g. 'allele' beside
            # 'alleles'. Whichever won would be down to dictionary order, so
            # neither does.
            raise ConfigError(
                f"Config keys {supplied_as[name]!r} and {key!r} both set {name!r}; "
                "give one or the other"
            )
        values[name] = value
        supplied_as[name] = key
    return values


class _ConfigFromMapping:
    """Shared dictionary and file loading for the config dataclasses."""

    @classmethod
    def from_dict(cls, mapping: dict):
        """
        Build a config from a dictionary, as a pipeline would hold it.

        Args:
            mapping (dict): config keys and values. Paths may be strings, and
                the singular aliases 'allele', 'length', 'mixmhcpred', 'python'
                and 'input' are accepted.

        Returns:
            The config, validated.

        Raises:
            ConfigError: if a key is not a config field, or a value is unusable.
        """
        try:
            return cls(**normalise_config_keys(mapping, cls))
        except TypeError as missing:
            raise ConfigError(f"{cls.__name__}: {missing}") from missing

    @classmethod
    def from_file(cls, config_file: Path | str, section: str | None = None):
        """
        Build a config from a TOML or JSON file.

        Args:
            config_file (Path | str): a .toml or .json file of config keys.
            section (str | None): a table within the file to prefer, e.g.
                'predict'. Keys in that table override same-named keys at the
                top level, so one file can configure a whole pipeline.

        Returns:
            The config, validated.

        Raises:
            ConfigError: if the file is missing, not readable as TOML or JSON,
                or holds a key that is not a config field.
        """
        return cls.from_dict(read_config_file(config_file, section))


def read_config_file(config_file: Path | str, section: str | None = None) -> dict:
    """
    Read a TOML or JSON config file into a dictionary.

    Args:
        config_file (Path | str): a .toml or .json file.
        section (str | None): a table within the file to prefer, e.g. 'predict'.
            Keys in that table override same-named keys at the top level.

    Returns:
        dict: the config keys, with any command tables other than the one asked
            for left out.

    Raises:
        ConfigError: if the file is missing or cannot be parsed.
    """
    config_file = Path(config_file).expanduser()
    if not config_file.is_file():
        raise ConfigError(f"No config file at {config_file}")

    suffix = config_file.suffix.lower()
    try:
        if suffix == '.json':
            document = json.loads(config_file.read_text())
        elif suffix in {'.toml', ''}:
            document = tomllib.loads(config_file.read_text())
        else:
            raise ConfigError(f"Config file {config_file} must be .toml or .json, not {suffix!r}")
    except (json.JSONDecodeError, ValueError) as bad_config:
        raise ConfigError(f"Could not read {config_file}: {bad_config}") from bad_config

    if not isinstance(document, dict):
        raise ConfigError(f"Config file {config_file} must hold a table of keys")

    # Tables named after a command are the sections; everything else at the top
    # level is shared. Dropping the other commands' tables is what lets one file
    # hold both a [prepare] and a [predict] block.
    section_names = {'predict', 'prepare'}
    shared = {key: value for key, value in document.items() if key not in section_names}
    chosen = document.get(section, {}) if section else {}
    if not isinstance(chosen, dict):
        raise ConfigError(f"[{section}] in {config_file} must be a table of keys")
    return {**shared, **chosen}


@dataclass(frozen=True)
class PredictionConfig(_ConfigFromMapping):
    """
    Everything one prediction run needs.

    Attributes:
        input_folder (Path): the peptide set, laid out as the source expects.
        output_folder (Path): written as <output>/<allele_slug>/<N>mers/<dataset>.parquet.
        alleles (tuple[str, ...]): allele numbers, MixMHCpred names and/or
            slugs, mixed freely.
        lengths (tuple[int, ...] | None): the peptide lengths to predict, or
            None for every length found in the input folder.
        datasets (tuple[str, ...] | None): the peptide sets to predict, by name,
            or None for every one found. For the datastore mode a dataset is a
            register shard and its name is the shard's first residue, so this is
            how one shard at a time is run - which is how a run over a hundred
            million peptides is kept to a bounded amount of memory, since a
            prediction is held in full between being assembled and being
            written. For the proteome mode it picks one peptide set out of a
            folder holding several.
        mode (str): the kind of peptide collection.
        source (str | None): the input handler for that mode, or None for the
            mode's default.
        mixmhcpred_path (Path | None): the MixMHCpred install directory, resolved
            at construction. None searches $MIXMHCPRED and then PATH.
        python_path (Path | None): the interpreter to run MixMHCpred's own
            `code/main.py` with. None uses the one running this package, which
            needs the `predictor` extra installed.
        chunk_size (int): peptides per MixMHCpred process, or 0 to size the
            chunks from the work there is. Unlike netMHCpan, a MixMHCpred
            process costs about 0.3 s before it scores anything, so a chunk
            wants to be in the hundreds of thousands rather than the thousands;
            see chunking.plan_chunk_size.
        alleles_per_process (int): how many alleles one MixMHCpred process
            scores at once, or 0 for all of them. Scoring itself is per allele,
            so a batch saves only the startup - but the startup is the whole
            overhead here, which is why 0 is the default and 1 is the setting
            that costs something.
        workers (int | str): concurrent MixMHCpred processes. A number, or one
            of 'all', 'performance' or 'efficiency' to take it from the cores
            there are. 'performance' is how a run is kept on the fast cluster:
            macOS has no affinity API, but with no more processes than there
            are performance cores the scheduler does not spill onto the slow
            ones. Resolved to a number at construction.
        qos (str | None): a macOS quality of service clamp - 'utility',
            'background' or 'maintenance' - which confines the run to the
            efficiency cores so it can share the machine. Every value the
            platform offers is a ceiling, so there is none that asks for the
            performance cores; `workers='performance'` is that lever.
        peptide_column (str): the column holding peptide sequences.
        strong_binder_rank (float): percentile ranks at or below this are
            marked 'SB'. MixMHCpred does not classify binders itself, so this
            is this package's own derivation; the default is netMHCpan's.
        weak_binder_rank (float): percentile ranks at or below this, but above
            strong_binder_rank, are marked 'WB'.
        raw_output_folder (Path | None): where to write MixMHCpred's own
            tab-separated table, best-allele columns and all, or None to write
            none. The folder layout only; the datastore keeps its own raw scores
            as parquet, governed by `keep_raw`.
        working_root (Path | None): where the per-run chunk and table folder is
            made, or None for the output folder. The default puts it on the same
            volume as the output rather than wherever $TMPDIR points, which on
            macOS is the boot disk. MixMHCpred's intermediate tables carry two
            columns per allele, so this churn scales with the allele count - at
            138 alleles it is about 2 GB per shard - and a job writing hundreds
            of gigabytes to an external volume should not spend that on the
            system disk.
        method (str): how the datastore names this predictor and version, e.g.
            'mixmhcpred3.0'. Unused by the folder layout.
        keep_raw (bool): for the datastore, whether to write the full score
            distribution as well as the binders. The binders are a few per cent
            of it, so this is the difference between tens of gigabytes and a
            few. Unused by the folder layout.
        validate_alleles (bool): check the alleles against MixMHCpred's own
            allele lists, and report which are trained and which pan-allelic.
        overwrite (bool): False skips any run whose output is already written.
            What counts as written is the destination's judgement: for the
            datastore that is every shard the run would produce, including the
            empty ones, not just the first.
        strict (bool): True raises on the first failed run instead of carrying on.
    """
    input_folder: Path
    output_folder: Path
    alleles: tuple[str, ...]
    lengths: tuple[int, ...] | None = None
    datasets: tuple[str, ...] | None = None
    mode: str = DEFAULT_MODE
    source: str | None = None
    mixmhcpred_path: Path | None = None
    python_path: Path | None = None
    chunk_size: int = 0
    alleles_per_process: int = 0
    workers: int | str = ALL_CORES
    qos: str | None = None
    peptide_column: str = 'peptide_sequence'
    strong_binder_rank: float = DEFAULT_STRONG_BINDER_RANK
    weak_binder_rank: float = DEFAULT_WEAK_BINDER_RANK
    raw_output_folder: Path | None = None
    working_root: Path | None = None
    method: str = DEFAULT_METHOD
    keep_raw: bool = True
    validate_alleles: bool = True
    overwrite: bool = True
    strict: bool = False

    def __post_init__(self):
        _set(self, 'input_folder', Path(self.input_folder).expanduser())
        _set(self, 'output_folder', Path(self.output_folder).expanduser())
        _set(self, 'alleles', _coerce_strings(self.alleles))
        _set(self, 'lengths', _coerce_lengths(self.lengths, required=False))
        if self.datasets is not None:
            _set(self, 'datasets', _coerce_strings(self.datasets))
            if not self.datasets:
                raise ConfigError(
                    "datasets was given but holds no names. Leave it out to predict every "
                    "peptide set found."
                )
        if self.raw_output_folder is not None:
            _set(self, 'raw_output_folder', Path(self.raw_output_folder).expanduser())
        if self.working_root is not None:
            _set(self, 'working_root', Path(self.working_root).expanduser())

        if not self.input_folder.is_dir():
            raise ConfigError(f"No input folder at {self.input_folder}")
        if not self.alleles:
            raise ConfigError("At least one allele is needed")
        if self.chunk_size < 0:
            raise ConfigError(
                f"chunk_size cannot be negative, got {self.chunk_size}. Use 0 to size "
                "the chunks from the work there is."
            )
        if self.alleles_per_process < 0:
            raise ConfigError(
                f"alleles_per_process cannot be negative, got {self.alleles_per_process}"
            )
        # Resolved to a number here, so that everything downstream sees a count
        # and the summary tables show what the run will actually do rather than
        # the keyword it was asked for.
        _set(self, 'workers', resolve_workers(self.workers))
        _set(self, 'qos', resolve_qos(self.qos))

        # Resolved rather than merely checked, so a mode, source, install or
        # threshold problem is reported here rather than after the peptides have
        # been read. The install is the expensive one to be wrong about.
        resolve_source(self.mode, self.source)
        # Built and thrown away, for the same reason: the datastore destination
        # refuses a layout whose predictions path has no length segment, and a
        # run of the size this mode is for would otherwise spend an hour
        # predicting before finding out it has nowhere to put the results.
        self.destination
        _set(self, '_install', resolve_install(self.mixmhcpred_path, self.python_path))
        _set(self, 'mixmhcpred_path', self._install.root)
        _set(self, 'python_path', self._install.python_path)
        try:
            _set(self, '_thresholds', BinderThresholds(
                strong=float(self.strong_binder_rank), weak=float(self.weak_binder_rank),
            ))
        except (TypeError, ValueError) as bad_threshold:
            raise ConfigError(
                f"Binder rank thresholds must be numbers, got strong="
                f"{self.strong_binder_rank!r}, weak={self.weak_binder_rank!r}"
            ) from bad_threshold
        except Exception as bad_threshold:
            # BinderThresholds raises MixMHCpredRunError for an unusable pair,
            # which is the right error from a parse and the wrong one from a
            # config. Re-raised as a ConfigError so the CLI reports it as the
            # settings problem it is.
            raise ConfigError(str(bad_threshold)) from bad_threshold

    @property
    def install(self):
        """MixMHCpredInstall: the resolved install this run will use."""
        return self._install

    @property
    def peptide_source(self):
        """PeptideSource: the input handler this run reads its peptides with."""
        return resolve_source(self.mode, self.source)

    @property
    def destination(self):
        """
        PredictionDestination: where this run's predictions will be written.

        Chosen by mode rather than configured separately. The datastore mode
        exists precisely to read the shared register and write back into it, so
        a datastore run writing a folder tree, or a proteome run writing into
        the datastore under a dataset name the register has never heard of,
        would both be mistakes rather than options.

        Built fresh each time rather than resolved once in `__post_init__`,
        because a destination holds an open-ended object - a Datastore - and a
        frozen config that carried one could not be pickled or compared.
        """
        if self.mode == DATASTORE_MODE.name:
            return DatastoreDestination(
                store=self._datastore(),
                method=self.method,
                keep_raw=self.keep_raw,
            )
        return FolderDestination(
            output_folder=self.output_folder,
            raw_output_folder=self.raw_output_folder,
        )

    def _datastore(self):
        # The output root, which is normally the same datastore the peptides are
        # read from. Kept separate so that a register on a read-only or slower
        # volume can be predicted into a writable one; the two only have to be
        # the same for the "which peptides have no score yet" anti-join to be a
        # single-filesystem operation.
        try:
            from peptide_datastore import Datastore
        except ImportError as not_installed:
            raise ConfigError(
                "The datastore mode needs peptide_datastore, which is not installed. "
                "Install this package with its 'datastore' extra."
            ) from not_installed
        return Datastore(self.output_folder)

    @property
    def thresholds(self) -> BinderThresholds:
        """BinderThresholds: the rank cutoffs `bind_level` is derived from."""
        return self._thresholds

    @property
    def chunk_root(self) -> Path:
        """
        Path: the folder the per-run chunk and table directory is made inside.

        `working_root` when it is set, and the output folder otherwise. Not
        $TMPDIR, which on macOS is on the boot disk: a run writing hundreds of
        gigabytes to an external volume would otherwise churn gigabytes per
        shard on the system disk, and MixMHCpred's `main.py` exits 0 when it
        fails, so running that disk out of space would show up as bad data
        rather than as an error.

        Created if it is missing, because the chunk directory is made inside it
        before any output has been written.
        """
        root = self.working_root or self.output_folder
        root.mkdir(parents=True, exist_ok=True)
        return root

    @property
    def source_name(self) -> str:
        """str: the name of the source in use, with the mode's default filled in."""
        return self.peptide_source.name


@dataclass(frozen=True)
class PrepareConfig(_ConfigFromMapping):
    """
    Everything one preparation run needs.

    Attributes:
        input_path (Path): the file to build a peptide set from; a FASTA, for
            the proteome mode.
        output_folder (Path): written as <output>/<N>mers/<dataset>.parquet, which
            is what a prediction run then takes as its input folder.
        lengths (tuple[int, ...]): the peptide lengths to generate. MixMHCpred
            scores 8 to 14.
        mode (str): the kind of peptide collection to prepare.
        dataset (str | None): the name for the peptide set, or None to take the
            input file's stem. It names the output files, and travels through
            prediction onto the prediction files.
        keep_nonstandard (bool): True keeps peptides containing residues outside
            the twenty standard amino acids, which MixMHCpred cannot score.
    """
    input_path: Path
    output_folder: Path
    lengths: tuple[int, ...] = DEFAULT_PREPARE_LENGTHS
    mode: str = DEFAULT_MODE
    dataset: str | None = None
    keep_nonstandard: bool = False

    def __post_init__(self):
        _set(self, 'input_path', Path(self.input_path).expanduser())
        _set(self, 'output_folder', Path(self.output_folder).expanduser())
        _set(self, 'lengths', _coerce_lengths(self.lengths, required=True))
        _set(self, 'dataset', self.dataset or self.input_path.stem)

        if not self.input_path.is_file():
            raise ConfigError(f"No input file at {self.input_path}")
        if not self.lengths:
            raise ConfigError("At least one length is needed")
        # Raises for an unregistered mode, and for a registered one that has no
        # preparation step. Both are worth knowing before the FASTA is opened.
        get_preparer(self.mode)


def _set(config, field_name: str, value) -> None:
    # Frozen dataclasses forbid assignment, including in __post_init__, so
    # coercion has to go around it. Kept to one helper so the intent is obvious.
    object.__setattr__(config, field_name, value)


__all__ = [
    'DEFAULT_PREPARE_LENGTHS',
    'FIELD_ALIASES',
    'MIXMHCPRED_ENVIRONMENT_VARIABLE',
    'PredictionConfig',
    'PrepareConfig',
    'normalise_config_keys',
    'read_config_file',
]
