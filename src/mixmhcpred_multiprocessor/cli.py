"""
The command line interface.

A thin layer over the same functions a pipeline calls: every command builds a
config and hands it straight to predict() or prepare(). The rich progress bar
and summary table live here rather than in the library, so importing the
package into a pipeline brings no terminal output with it.
"""

import click
from click.core import ParameterSource
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from mixmhcpred_multiprocessor.alleles import resolve_alleles
from mixmhcpred_multiprocessor.cores import (
    QOS_CLAMPS,
    WORKER_KEYWORDS,
    describe_cores,
    resolve_workers,
)
from mixmhcpred_multiprocessor.config import (
    DEFAULT_PREPARE_LENGTHS,
    MIXMHCPRED_ENVIRONMENT_VARIABLE,
    PredictionConfig,
    PrepareConfig,
    normalise_config_keys,
    read_config_file,
)
from mixmhcpred_multiprocessor.datastore import (
    CONFIG_FILE,
    DEFAULT_LENGTHS,
    DEFAULT_METHOD,
    LOCAL_CONFIG_FILE,
)
from mixmhcpred_multiprocessor.errors import MixMHCpredMultiprocessorError
from mixmhcpred_multiprocessor.modes import DEFAULT_MODE, MODES, get_preparer, registered_modes
from mixmhcpred_multiprocessor.predict import predict as run_prediction


class WorkerCount(click.ParamType):
    """
    A worker count: a number, or a kind of core to take the number from.

    Resolved by the config rather than here, so that `--workers performance`
    and `workers='performance'` in a pipeline go through exactly the same code.
    This only rejects what neither would accept, early enough to be a usage
    error rather than a failure.
    """

    name = 'count'

    def convert(self, value, parameter, context):
        """
        Check a worker count, leaving it in whichever form it was given.

        Args:
            value: the option's value, a number or a keyword.
            parameter: the click parameter, for the error message.
            context: the click context, for the error message.

        Returns:
            int | str: the value, validated but not resolved.
        """
        try:
            resolve_workers(value)
        except MixMHCpredMultiprocessorError as bad_workers:
            self.fail(str(bad_workers), parameter, context)
        return int(value) if str(value).isdigit() else str(value).lower()


def _mode_source_help() -> str:
    # Built from the registry rather than written out, so --help cannot drift
    # from what is actually registered.
    return '; '.join(f"{name}: {', '.join(mode.sources)}" for name, mode in MODES.items())


class RichProgressReporter:
    """Shows one progress bar per job, advancing as each chunk comes back."""

    def __init__(self, console: Console):
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("peptides"),
            TimeElapsedColumn(),
            console=console,
        )

    def __enter__(self):
        self.progress.__enter__()
        return self

    def __exit__(self, *exception):
        return self.progress.__exit__(*exception)

    def add_run(self, label: str, total: int):
        """
        Add a progress bar for a job.

        Args:
            label (str): the job's name.
            total (int): how many peptide scores it will produce.

        Returns:
            TaskID: the rich task to advance.
        """
        return self.progress.add_task(label, total=total)

    def advance(self, handle, amount: int = 1) -> None:
        """
        Advance a job's bar.

        Args:
            handle (TaskID): the job's task.
            amount (int): how many scores have been produced since the last call.

        Returns:
            None
        """
        self.progress.advance(handle, amount)

    def fail(self, handle, message: str) -> None:
        """
        Stop a failed job's bar, so it does not sit spinning at the end.

        Args:
            handle (TaskID): the job's task.
            message (str): why it failed; shown in the summary table instead.

        Returns:
            None
        """
        self.progress.stop_task(handle)


def _explicit_options(context: click.Context, names: tuple[str, ...]) -> dict:
    # Only options actually typed are merged over the config file. Using click's
    # own parameter source rather than testing for None is what lets a file set
    # a value that has a non-None default, such as workers or chunk_size.
    return {
        name: context.params[name]
        for name in names
        if context.get_parameter_source(name) is not ParameterSource.DEFAULT
    }


def _build_settings(
    context: click.Context,
    names: tuple[str, ...],
    config_file,
    section: str,
    config_class,
) -> dict:
    # The file's aliases are resolved before the merge, so a file using 'allele'
    # and a command line using --allele are the same key, and the option wins
    # rather than the two looking like a conflict.
    from_file = read_config_file(config_file, section) if config_file else {}
    return {
        **normalise_config_keys(from_file, config_class),
        **_explicit_options(context, names),
    }


@click.group()
@click.version_option(package_name='mixmhcpred-multiprocessor')
def cli() -> None:
    """Run MixMHCpred over peptide parquet sets, in parallel."""


@cli.command()
@click.option('--input-folder', 'input_folder', type=click.Path(file_okay=False),
              help="Folder holding the peptide set, laid out as the source expects.")
@click.option('--output-folder', 'output_folder', type=click.Path(file_okay=False),
              help="Written as <output>/<allele_slug>/<N>mers/<dataset>.parquet.")
@click.option('--allele', 'alleles', multiple=True,
              help="Allele to predict, as a number ('HLA-A*02:01'), a MixMHCpred name "
                   "('A0201') or a slug ('hla_a_02_01'). Repeat for several.")
@click.option('--length', 'lengths', multiple=True, type=int,
              help="Peptide length to predict. Repeat for several. Default: every length found.")
@click.option('--dataset', 'datasets', multiple=True,
              help="Predict only this peptide set, by name. Repeat for several. For the "
                   "datastore mode a dataset is a register shard, named for its first "
                   "residue. Default: every one found.")
@click.option('--method', 'method', default=PredictionConfig.method, show_default=True,
              help="How the datastore names this predictor and version. Datastore mode only.")
@click.option('--keep-raw/--no-keep-raw', 'keep_raw', default=PredictionConfig.keep_raw,
              show_default=True,
              help="Keep every score, not just the binders. About forty times the volume: "
                   "only 2.8% of scores are binders. Datastore mode only.")
@click.option('--mode', 'mode', default=DEFAULT_MODE, show_default=True,
              type=click.Choice(registered_modes()),
              help="The kind of peptide collection.")
@click.option('--source', 'source', default=None,
              help=f"Input handler for the mode. Default: the mode's own. [{_mode_source_help()}]")
# No envvar= here: click would report an environment value as an explicitly given
# option, which would then beat a mixmhcpred_path set in --config. The environment
# is a fallback, and resolve_install already reads it at that precedence.
@click.option('--mixmhcpred', 'mixmhcpred_path', type=click.Path(),
              help="The MixMHCpred install directory, the one holding code/ and lib/. "
                   f"Falls back to ${MIXMHCPRED_ENVIRONMENT_VARIABLE}, then PATH.")
@click.option('--python', 'python_path', type=click.Path(),
              help="Interpreter to run MixMHCpred's own code/main.py with. Default: the one "
                   "running this command, which needs the 'predictor' extra installed.")
@click.option('--chunk-size', 'chunk_size', type=int, default=PredictionConfig.chunk_size,
              show_default=True,
              help="Peptides per MixMHCpred process. 0 sizes the chunks from the work there "
                   "is. A process costs ~0.3s before it scores anything, so chunks want to "
                   "be large - unlike netMHCpan, where they want to be small.")
@click.option('--alleles-per-process', 'alleles_per_process', type=int,
              default=PredictionConfig.alleles_per_process, show_default=True,
              help="Alleles scored in one MixMHCpred process, or 0 for all of them. Scoring "
                   "is per allele, so a batch saves only the startup - but the startup is "
                   "the whole overhead here.")
@click.option('--workers', 'workers', type=WorkerCount(), default=PredictionConfig.workers,
              show_default=True,
              help=f"Concurrent MixMHCpred processes: a number, or one of "
                   f"{', '.join(WORKER_KEYWORDS)}. 'performance' keeps the run on the fast "
                   "cluster - macOS has no affinity API, but with no more processes than "
                   f"there are performance cores the scheduler does not spill onto the "
                   f"slow ones. This machine has {describe_cores()}.")
@click.option('--qos', 'qos', type=click.Choice(QOS_CLAMPS), default=None,
              help="Run under a macOS quality of service clamp, confining the processes to "
                   "the efficiency cores so a long run can share the machine. Every clamp "
                   "the platform offers is a ceiling, so there is none that asks for the "
                   "performance cores; use --workers performance for that.")
@click.option('--peptide-column', 'peptide_column', default=PredictionConfig.peptide_column,
              show_default=True, help="Column holding the peptide sequences.")
@click.option('--strong-binder-rank', 'strong_binder_rank', type=float,
              default=PredictionConfig.strong_binder_rank, show_default=True,
              help="%Rank at or below which bind_level is SB. MixMHCpred does not classify "
                   "binders itself; this is the derivation, and the default is netMHCpan's.")
@click.option('--weak-binder-rank', 'weak_binder_rank', type=float,
              default=PredictionConfig.weak_binder_rank, show_default=True,
              help="%Rank at or below which bind_level is WB.")
@click.option('--raw-output-folder', 'raw_output_folder', type=click.Path(file_okay=False),
              help="Also write MixMHCpred's own tab-separated table here. Off by default.")
@click.option('--working-root', 'working_root', type=click.Path(file_okay=False),
              help="Where to make the run's chunk and table folder. Default: the output "
                   "volume, not $TMPDIR, which on macOS is the boot disk. MixMHCpred's "
                   "tables are two columns per allele, so this is gigabytes per shard at "
                   "a hundred-odd alleles.")
@click.option('--validate-alleles/--no-validate-alleles', 'validate_alleles', default=True,
              show_default=True,
              help="Check the alleles against MixMHCpred's own allele lists first, and "
                   "report which have a fitted motif and which will be predicted.")
@click.option('--overwrite/--no-overwrite', 'overwrite', default=True, show_default=True,
              help="--no-overwrite skips any run whose output parquet already exists.")
@click.option('--strict', 'strict', is_flag=True, default=False,
              help="Stop and raise on the first failed run, rather than finishing the rest.")
@click.option('--config', 'config_file', type=click.Path(dir_okay=False),
              help="TOML or JSON file of the same settings. Options given here win.")
@click.option('--quiet', is_flag=True, default=False, help="No progress bar and no summary table.")
@click.option('--verbose', '-v', is_flag=True, default=False,
              help="Show the resolved settings, alleles and input files before running, "
                   "and anything MixMHCpred printed afterwards.")
@click.pass_context
def predict(context: click.Context, config_file, quiet, verbose, **_options) -> None:
    """
    Predict a peptide set against one or more alleles.

    Reads one peptide parquet per length and writes one prediction parquet per
    length per allele, in the same row order, so the two join directly.
    """
    _check_output_flags(quiet, verbose)
    console = Console(quiet=quiet)

    try:
        settings = _build_settings(
            context, PREDICT_OPTIONS, config_file, 'predict', PredictionConfig)
        config = PredictionConfig.from_dict(settings)
    except MixMHCpredMultiprocessorError as configuration_error:
        raise click.ClickException(str(configuration_error)) from configuration_error

    console.print(
        f"Predicting [bold]{config.input_folder}[/bold] "
        f"({config.mode}/{config.source_name}) for "
        f"[bold]{len(config.alleles)}[/bold] allele(s) over "
        f"[bold]{config.workers}[/bold] workers"
        + (f" clamped to {config.qos}" if config.qos else '')
        + f" on {describe_cores()}, with {config.install.label}"
    )
    if verbose:
        # Before the run rather than after: the point of asking is to check what
        # is about to happen, while stopping it is still cheap.
        try:
            _describe_prediction(console, config)
        except MixMHCpredMultiprocessorError as inspection_error:
            raise click.ClickException(str(inspection_error)) from inspection_error

    try:
        if quiet:
            result = run_prediction(config)
        else:
            with RichProgressReporter(console) as reporter:
                result = run_prediction(config, progress=reporter)
    except MixMHCpredMultiprocessorError as prediction_error:
        raise click.ClickException(str(prediction_error)) from prediction_error

    if not quiet:
        console.print(_prediction_summary(result, config))
    if verbose:
        _report_warnings(console, result)
    if result.failures:
        raise click.ClickException(
            f"{len(result.failures)} of {len(result.runs)} predictions failed"
        )


PREDICT_OPTIONS = (
    'input_folder', 'output_folder', 'alleles', 'lengths', 'datasets', 'mode', 'source',
    'mixmhcpred_path', 'python_path', 'chunk_size', 'alleles_per_process', 'workers', 'qos',
    'peptide_column', 'strong_binder_rank', 'weak_binder_rank', 'raw_output_folder',
    'working_root', 'method', 'keep_raw', 'validate_alleles', 'overwrite', 'strict',
)


@cli.command()
@click.option('--input-path', 'input_path', type=click.Path(dir_okay=False),
              help="The file to build a peptide set from; a FASTA, for the proteome mode.")
@click.option('--output-folder', 'output_folder', type=click.Path(file_okay=False),
              help="Written as <output>/<N>mers/<dataset>.parquet, ready to predict from.")
@click.option('--length', 'lengths', multiple=True, type=int,
              help="Peptide length to generate, 8 to 14. Repeat for several. "
                   f"[default: {' '.join(str(length) for length in DEFAULT_PREPARE_LENGTHS)}]")
@click.option('--mode', 'mode', default=DEFAULT_MODE, show_default=True,
              type=click.Choice(registered_modes()),
              help="The kind of peptide collection to prepare.")
@click.option('--dataset', 'dataset', default=None,
              help="Name for the peptide set. Default: the input file's stem.")
@click.option('--keep-nonstandard', 'keep_nonstandard', is_flag=True, default=False,
              help="Keep peptides with residues outside the twenty standard amino acids.")
@click.option('--config', 'config_file', type=click.Path(dir_okay=False),
              help="TOML or JSON file of the same settings. Options given here win.")
@click.option('--quiet', is_flag=True, default=False, help="No summary table.")
@click.option('--verbose', '-v', is_flag=True, default=False,
              help="Show the resolved settings before building.")
@click.pass_context
def prepare(context: click.Context, config_file, quiet, verbose, **_options) -> None:
    """
    Build a peptide set for prediction.

    For the proteome mode: every k-mer of every sequence in a FASTA, written as
    one parquet per length.
    """
    _check_output_flags(quiet, verbose)
    console = Console(quiet=quiet)

    try:
        settings = _build_settings(
            context, PREPARE_OPTIONS, config_file, 'prepare', PrepareConfig)
        config = PrepareConfig.from_dict(settings)
        console.print(
            f"Preparing [bold]{config.dataset}[/bold] ({config.mode}) from {config.input_path}"
        )
        if verbose:
            console.print(_settings_table(config, 'Settings'))
        result = get_preparer(config.mode).prepare(config)
    except MixMHCpredMultiprocessorError as preparation_error:
        raise click.ClickException(str(preparation_error)) from preparation_error

    if not quiet:
        console.print(_prepare_summary(result))


PREPARE_OPTIONS = ('input_path', 'output_folder', 'lengths', 'mode', 'dataset', 'keep_nonstandard')


@cli.command('alleles')
@click.option('--mixmhcpred', 'mixmhcpred_path', type=click.Path(),
              help="The MixMHCpred install directory. Falls back to "
                   f"${MIXMHCPRED_ENVIRONMENT_VARIABLE}, then PATH.")
@click.option('--trained-only', is_flag=True, default=False,
              help="List only the alleles MixMHCpred has a fitted motif for.")
@click.option('--search', default=None,
              help="Only alleles whose name, number or slug contains this, case-insensitively.")
def list_install_alleles(mixmhcpred_path, trained_only, search) -> None:
    """
    List the alleles a MixMHCpred install can predict.

    Of the ~19,500 it accepts, 143 have a fitted motif; the rest are predicted
    pan-allelically from the binding site sequence, which is slower and less
    certain. Both are valid to ask for, so the distinction is reported here
    rather than left to be discovered.
    """
    from mixmhcpred_multiprocessor.alleles import list_alleles, slugify, to_allele_number
    from mixmhcpred_multiprocessor.install import resolve_install

    console = Console()
    try:
        install = resolve_install(mixmhcpred_path)
        found = list_alleles(install.lib_folder)
    except MixMHCpredMultiprocessorError as listing_error:
        raise click.ClickException(str(listing_error)) from listing_error

    needle = search.lower() if search else None
    rows = []
    for name, trained in found:
        if trained_only and not trained:
            continue
        number = to_allele_number(name)
        slug = slugify(number)
        if needle and needle not in f"{name}\t{number}\t{slug}".lower():
            continue
        rows.append((name, number, slug, trained))

    listing = Table(title=f"{len(rows)} alleles in {install.label}", title_justify='left')
    listing.add_column('MixMHCpred -a')
    listing.add_column('number')
    listing.add_column('slug, and output folder')
    listing.add_column('motif')
    for name, number, slug, trained in rows:
        listing.add_row(
            name, number, slug,
            'fitted' if trained else '[yellow]predicted[/yellow]',
        )
    console.print(listing)


@cli.command('datastore')
@click.option('--datastore-root', 'datastore_root', type=click.Path(file_okay=False),
              help="The datastore to read the register from and write predictions into. "
                   f"Default: datastore_root from {LOCAL_CONFIG_FILE} or {CONFIG_FILE}.")
@click.option('--allele-file', 'allele_file', type=click.Path(dir_okay=False),
              help="File of alleles, one per line or a CSV with an 'allele' column. "
                   f"Default: allele_file from {CONFIG_FILE}.")
@click.option('--allele', 'alleles', multiple=True,
              help="Allele to predict. Repeat for several. Overrides --allele-file.")
@click.option('--length', 'lengths', multiple=True, type=int,
              help="Peptide length to predict. Repeat for several. "
                   f"[default: {' '.join(str(length) for length in DEFAULT_LENGTHS)}]")
@click.option('--residue', 'residues', multiple=True,
              help="Only the register shards whose peptides start with this residue. "
                   "Repeat for several. Default: all twenty.")
@click.option('--method', 'method', default=None,
              help=f"How the datastore names this predictor and version. [default: {DEFAULT_METHOD}]")
@click.option('--keep-raw/--no-keep-raw', 'keep_raw', default=None,
              help="Keep every score, not just the binders. About forty times the volume: "
                   "only 2.8% of scores are binders.  [default: keep]")
@click.option('--overwrite/--no-overwrite', 'overwrite', default=False, show_default=True,
              help="--no-overwrite skips shards already written in full, which is how an "
                   "interrupted run is resumed. --overwrite re-predicts everything, which is "
                   "what a threshold or predictor change needs, since the datastore's "
                   "staleness check sees data and not code.")
@click.option('--workers', 'workers', type=WorkerCount(), default=PredictionConfig.workers,
              show_default=True,
              help="Concurrent MixMHCpred processes, or 'all', 'performance' or 'efficiency'.")
@click.option('--qos', 'qos', type=click.Choice(QOS_CLAMPS), default=None,
              help="Confine the run to the efficiency cores so it can share the machine.")
@click.option('--mixmhcpred', 'mixmhcpred_path', type=click.Path(),
              help="The MixMHCpred install directory. "
                   f"Falls back to ${MIXMHCPRED_ENVIRONMENT_VARIABLE}, then PATH.")
@click.option('--strong-binder-rank', 'strong_binder_rank', type=float, default=None,
              help="Percentile ranks at or below this are SB.")
@click.option('--weak-binder-rank', 'weak_binder_rank', type=float, default=None,
              help="Percentile ranks at or below this, above strong, are WB.")
@click.option('--keep-staging/--no-keep-staging', 'keep_staging', default=False,
              show_default=True,
              help="Keep the sharded intermediates after assembling the per-allele files. "
                   "About the size of the raw output again, and rarely worth it: the raw "
                   "files already record every score. Matters with --no-keep-raw, where "
                   "nothing else does.")
@click.option('--dry-run', is_flag=True, default=False,
              help="Say what would be predicted and how much there is of it, then stop.")
@click.option('--quiet', is_flag=True, default=False, help="No progress bar and no summary.")
@click.option('--verbose', '-v', is_flag=True, default=False,
              help="Report every shard as it finishes rather than only the total.")
def datastore(
    datastore_root, allele_file, alleles, lengths, residues, method, keep_raw,
    overwrite, workers, qos, mixmhcpred_path, strong_binder_rank, weak_binder_rank,
    keep_staging, dry_run, quiet, verbose,
) -> None:
    """
    Predict the shared datastore's whole peptide register.

    Reads the deduplicated peptide register a shard at a time and writes the
    strong and weak binders, and optionally every score, back into the
    datastore under the layout peptide_datastore owns.

    A shard at a time because a prediction is held in memory between being
    assembled and being written, so the register's hundred shards for thirty-two
    alleles is three billion rows and one shard is forty-seven million. It also
    makes the run resumable: with --no-overwrite, running it again picks up
    whatever is not there.
    """
    from mixmhcpred_multiprocessor.datastore import (
        datastore_status,
        load_settings,
        predict_datastore,
        read_allele_file,
    )

    _check_output_flags(quiet, verbose)
    console = Console(quiet=quiet)

    # The two config files, then anything given on the command line. Only
    # options actually typed override, which is why the defaults above are None.
    settings = load_settings()
    root = datastore_root or settings.get('datastore_root')
    if not root:
        raise click.UsageError(
            f"No datastore. Give --datastore-root, or put datastore_root in "
            f"{LOCAL_CONFIG_FILE} or {CONFIG_FILE}."
        )
    chosen_method = method or settings.get('method') or DEFAULT_METHOD
    chosen_keep_raw = keep_raw if keep_raw is not None else bool(settings.get('keep_raw', True))
    chosen_lengths = tuple(lengths) or tuple(settings.get('lengths') or DEFAULT_LENGTHS)

    try:
        if alleles:
            allele_list = list(alleles)
        else:
            source_file = allele_file or settings.get('allele_file')
            if not source_file:
                raise click.UsageError(
                    f"No alleles. Give --allele or --allele-file, or put allele_file in "
                    f"{CONFIG_FILE}."
                )
            allele_list = read_allele_file(source_file)

        extra = {
            name: value for name, value in (
                ('strong_binder_rank', strong_binder_rank),
                ('weak_binder_rank', weak_binder_rank),
                ('qos', qos),
                ('mixmhcpred_path', mixmhcpred_path),
            ) if value is not None
        }

        status = datastore_status(
            root, allele_list, lengths=chosen_lengths,
            method=chosen_method, keep_raw=chosen_keep_raw,
        )
    except MixMHCpredMultiprocessorError as setup_error:
        raise click.ClickException(str(setup_error)) from setup_error

    console.print(
        f"Datastore [bold]{root}[/bold] · method [bold]{chosen_method}[/bold] · "
        f"[bold]{len(allele_list)}[/bold] alleles · "
        f"lengths {', '.join(str(length) for length in chosen_lengths)} · "
        f"raw {'kept' if chosen_keep_raw else 'discarded'}"
    )
    console.print(
        f"Already written: [bold]{status.present:,}[/bold] of {status.expected:,} shards "
        f"({status.fraction:.1%})"
    )

    if dry_run:
        console.print("[yellow]--dry-run: nothing predicted.[/yellow]")
        return

    try:
        if quiet:
            result = predict_datastore(
                root, allele_list, lengths=chosen_lengths, residues=residues or None,
                method=chosen_method, keep_raw=chosen_keep_raw, overwrite=overwrite,
                keep_staging=keep_staging, workers=workers, **extra,
            )
        else:
            with _DatastoreProgress(console, verbose) as reporter:
                result = predict_datastore(
                    root, allele_list, lengths=chosen_lengths, residues=residues or None,
                    method=chosen_method, keep_raw=chosen_keep_raw, overwrite=overwrite,
                    keep_staging=keep_staging, workers=workers,
                    progress=reporter, on_shard=reporter.shard_done,
                    on_assembled=reporter.allele_assembled, **extra,
                )
    except MixMHCpredMultiprocessorError as prediction_error:
        raise click.ClickException(str(prediction_error)) from prediction_error

    if not quiet:
        console.print(_datastore_summary(result))
    if result.failures:
        raise click.ClickException(
            f"{len(result.failures)} allele-by-shard predictions failed"
        )


@cli.command('datastore-status')
@click.option('--datastore-root', 'datastore_root', type=click.Path(file_okay=False),
              help=f"The datastore. Default: datastore_root from {LOCAL_CONFIG_FILE}.")
@click.option('--allele-file', 'allele_file', type=click.Path(dir_okay=False),
              help=f"File of alleles. Default: allele_file from {CONFIG_FILE}.")
@click.option('--allele', 'alleles', multiple=True, help="Allele to account for.")
@click.option('--length', 'lengths', multiple=True, type=int, help="Length to account for.")
@click.option('--method', 'method', default=None, help=f"[default: {DEFAULT_METHOD}]")
@click.option('--keep-raw/--no-keep-raw', 'keep_raw', default=None,
              help="Whether raw score shards count towards complete.  [default: keep]")
@click.option('--show-missing', is_flag=True, default=False,
              help="List the missing shard paths rather than only counting them.")
def datastore_status_command(
    datastore_root, allele_file, alleles, lengths, method, keep_raw, show_missing,
) -> None:
    """
    Report what the datastore holds for a method, and what is missing.

    Asked of the datastore rather than remembered, so it stays true after an
    interruption, after the register grows, and when two runs have contributed.
    """
    from mixmhcpred_multiprocessor.datastore import (
        datastore_status,
        load_settings,
        read_allele_file,
    )

    console = Console()
    settings = load_settings()
    root = datastore_root or settings.get('datastore_root')
    if not root:
        raise click.UsageError(f"No datastore. Give --datastore-root or set it in {CONFIG_FILE}.")

    try:
        if alleles:
            allele_list = list(alleles)
        else:
            source_file = allele_file or settings.get('allele_file')
            if not source_file:
                raise click.UsageError("No alleles. Give --allele or --allele-file.")
            allele_list = read_allele_file(source_file)
        status = datastore_status(
            root, allele_list,
            lengths=tuple(lengths) or tuple(settings.get('lengths') or DEFAULT_LENGTHS),
            method=method or settings.get('method') or DEFAULT_METHOD,
            keep_raw=keep_raw if keep_raw is not None else bool(settings.get('keep_raw', True)),
        )
    except MixMHCpredMultiprocessorError as status_error:
        raise click.ClickException(str(status_error)) from status_error

    table = Table(title=f"{status.method} in {root}", title_justify='left')
    table.add_column('alleles', justify='right')
    table.add_column('lengths')
    table.add_column('shards present', justify='right')
    table.add_column('expected', justify='right')
    table.add_column('complete', justify='right')
    table.add_row(
        str(len(status.alleles)),
        ', '.join(str(length) for length in status.lengths),
        f"{status.present:,}",
        f"{status.expected:,}",
        '[green]yes[/green]' if status.complete else f"{status.fraction:.1%}",
    )
    console.print(table)
    if show_missing and status.missing:
        console.print(f"[yellow]{len(status.missing):,} missing:[/yellow]")
        for path in status.missing:
            console.print(f"  {path}")


class _DatastoreProgress:
    """
    One bar for the whole datastore run, not one per shard.

    A hundred shards by thirty-two alleles is three thousand two hundred runs,
    and a bar each would be a wall of bars rather than a progress report. So
    every run reported by `predict` funnels into one scores bar, with a second
    bar counting shards, and the per-shard detail is behind --verbose.
    """

    def __init__(self, console: Console, verbose: bool) -> None:
        self.console = console
        self.verbose = verbose
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn('[progress.description]{task.description}'),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        )
        self.shards = None
        self.scores = None
        self.failures = 0

    def __enter__(self):
        self.progress.__enter__()
        self.shards = self.progress.add_task('shards', total=None)
        self.scores = self.progress.add_task('scores', total=None)
        return self

    def __exit__(self, *exception):
        return self.progress.__exit__(*exception)

    # -- the ProgressReporter protocol, funnelled into one task ------------

    def add_run(self, label: str, total: int) -> object:
        # The grand total is not known until the register has been walked, and
        # walking it is the run. So the scores bar grows its own total as each
        # shard's work is registered, which still reads as progress because the
        # shards bar says how much of the register is accounted for.
        task = self.progress.tasks[self.scores]
        self.progress.update(self.scores, total=(task.total or 0) + total)
        return self.scores

    def advance(self, handle: object, amount: int = 1) -> None:
        self.progress.advance(self.scores, amount)

    def fail(self, handle: object, message: str) -> None:
        self.failures += 1
        self.console.print(f"[red]failed:[/red] {message}")

    # -- the per-shard callback -------------------------------------------

    def shard_done(self, shard) -> None:
        """
        Advance the shard bar, and report the shard if asked to.

        Args:
            shard (ShardResult): the shard that has just finished.

        Returns:
            None
        """
        self.progress.advance(self.shards, 1)
        if not self.verbose:
            return
        if shard.skipped:
            self.console.print(
                f"  {shard.length}mer {shard.residue}: [yellow]already written[/yellow]"
            )
            return
        strong = sum(run.strong_binders for run in shard.result.runs)
        weak = sum(run.weak_binders for run in shard.result.runs)
        self.console.print(
            f"  {shard.length}mer {shard.residue}: {shard.score_count:,} scores "
            f"in {shard.result.elapsed_seconds:.1f}s · SB {strong:,} · WB {weak:,}"
        )

    def allele_assembled(self, allele_slug, written) -> None:
        """
        Report an allele's delivered files as they are written.

        Args:
            allele_slug (str): the allele just assembled.
            written (list[Path]): the files written for it.

        Returns:
            None
        """
        if self.verbose:
            self.console.print(f"  assembled {allele_slug}: {len(written)} files")


def _datastore_summary(result) -> Table:
    predicted = [shard for shard in result.shards if not shard.skipped]
    skipped = len(result.shards) - len(predicted)
    summary = Table(
        title=f"MixMHCpred finished the datastore in {result.elapsed_seconds / 60:.1f} min"
    )
    summary.add_column('shards', justify='right')
    summary.add_column('scores', justify='right')
    summary.add_column('scores/s', justify='right')
    summary.add_column('SB', justify='right')
    summary.add_column('WB', justify='right')
    summary.add_column('failed', justify='right')
    summary.add_row(
        f"{len(predicted):,}" + (f" (+{skipped:,} skipped)" if skipped else ''),
        f"{result.score_count:,}",
        f"{result.scores_per_second:,.0f}",
        f"{result.strong_binders:,}",
        f"{result.weak_binders:,}",
        '[red]' + f"{len(result.failures):,}" + '[/red]' if result.failures else '0',
    )
    binder_share = (
        (result.strong_binders + result.weak_binders) / result.score_count
        if result.score_count else 0.0
    )
    summary.caption = (
        f"{binder_share:.2%} of scores are binders · method {result.method} · "
        f"{len(result.alleles)} alleles"
    )
    summary.caption_justify = 'left'
    return summary


def _check_output_flags(quiet: bool, verbose: bool) -> None:
    if quiet and verbose:
        raise click.UsageError("--quiet and --verbose ask for opposite things; use one")


def _settings_table(config, title: str) -> Table:
    # Every field of the config, so what is shown is what the run will use -
    # including the values that came from a file, an alias, or a default, which
    # are exactly the ones worth checking.
    settings = Table(title=title, show_header=False, title_justify='left')
    settings.add_column('setting', style='bold')
    settings.add_column('value')
    for name in config.__dataclass_fields__:
        settings.add_row(name, str(getattr(config, name)))
    return settings


def _describe_prediction(console: Console, config) -> None:
    console.print(_settings_table(config, 'Settings'))

    alleles = Table(title='Alleles', title_justify='left')
    alleles.add_column('given')
    alleles.add_column('number')
    alleles.add_column('MixMHCpred -a')
    alleles.add_column('slug, and output folder')
    alleles.add_column('motif')
    for supplied, allele in zip(
        config.alleles,
        resolve_alleles(config.alleles, config.install.lib_folder, config.validate_alleles),
    ):
        alleles.add_row(
            supplied, allele.number, allele.mixmhcpred_name, allele.slug,
            'fitted' if allele.trained else '[yellow]predicted[/yellow]',
        )
    console.print(alleles)

    found = Table(title='Peptide files', title_justify='left')
    found.add_column('length')
    found.add_column('dataset')
    found.add_column('path')
    for peptide_file in config.peptide_source.discover(config.input_folder, config.lengths):
        found.add_row(f"{peptide_file.length}mers", peptide_file.dataset, str(peptide_file.path))
    console.print(found)


def _report_warnings(console: Console, result) -> None:
    reported = [run for run in result.runs if run.warnings]
    if not reported:
        console.print("MixMHCpred printed nothing but its progress.")
        return
    for run in reported:
        console.print(f"[yellow]MixMHCpred said, during {run.label}:[/yellow]")
        for warning in run.warnings:
            console.print(f"  {warning}")


def _prediction_summary(result, config) -> Table:
    chunking = f", {result.chunk_size:,} peptides per process" if result.chunk_size else ''
    summary = Table(
        title=f"MixMHCpred finished in {result.elapsed_seconds:.1f}s{chunking}"
    )
    summary.add_column("run")
    summary.add_column("chunks", justify="right")
    summary.add_column("predictions", justify="right")
    summary.add_column("SB", justify="right")
    summary.add_column("WB", justify="right")
    summary.add_column("parquet")
    for run in result.runs:
        if run.error:
            summary.add_row(run.label, str(run.chunk_count), "[red]failed[/red]", "", "", run.error)
        elif run.skipped:
            summary.add_row(run.label, "", "[yellow]skipped[/yellow]", "", "", str(run.parquet_path))
        else:
            summary.add_row(
                run.label,
                str(run.chunk_count),
                f"{run.peptide_count:,}",
                f"{run.strong_binders:,}",
                f"{run.weak_binders:,}",
                str(run.parquet_path),
            )
    summary.caption = f"bind_level derived here: {config.thresholds.description}"
    summary.caption_justify = 'left'
    return summary


def _prepare_summary(result) -> Table:
    summary = Table(title=f"Prepared {result.dataset} in {result.elapsed_seconds:.1f}s")
    summary.add_column("length")
    summary.add_column("peptides", justify="right")
    summary.add_column("parquet")
    for prepared in result.files:
        summary.add_row(f"{prepared.length}mers", f"{prepared.peptide_count:,}", str(prepared.path))
    return summary


if __name__ == '__main__':
    cli()
