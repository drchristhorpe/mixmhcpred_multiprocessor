"""
The prediction run itself.

Peptides in as parquet, predictions out as parquet. Everything between is about
using more than one core well, and MixMHCpred's cost profile decides how.

    Each process is single threaded, so the work is cut into chunks and handed
    to a pool of them.

    A process costs about 0.3 s of interpreter, numpy, pandas and model loading
    before it scores a peptide, against about 4 us to score one. So the chunks
    are large - hundreds of thousands of peptides, not thousands - and every
    allele asked for is scored in the same process by default, because scoring
    is per allele but the startup is not. `alleles_per_process` is what trades
    that saving back for finer-grained scheduling.

    Lengths cost nearly the same per peptide, unlike netMHCpan where an 11mer
    costs ten times a 9mer. So there is no need to schedule the long lengths
    first; a flat pool of chunks is enough, and it still absorbs the real source
    of imbalance on Apple silicon, which is that the efficiency cores run at
    about a third of the speed of the performance cores.
"""

import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from mixmhcpred_multiprocessor.alleles import ResolvedAllele, resolve_alleles
from mixmhcpred_multiprocessor.chunking import PeptideChunk, plan_chunk_size, write_chunk_files
from mixmhcpred_multiprocessor.config import PredictionConfig, normalise_config_keys
from mixmhcpred_multiprocessor.destinations.base import (
    PredictionDestination,
    PredictionTargets,
)
from mixmhcpred_multiprocessor.errors import (
    MixMHCpredMultiprocessorError,
    PeptideInputError,
    PredictionFailedError,
)
from mixmhcpred_multiprocessor.modes.base import PeptideFile
from mixmhcpred_multiprocessor.parsing import (
    build_predictions_frame,
    merge_allele_frames,
    split_table_by_allele,
)
from mixmhcpred_multiprocessor.progress import (
    GuardedProgressReporter,
    NullProgressReporter,
    ProgressReporter,
)
from mixmhcpred_multiprocessor.runner import run_chunk


# How many distinct lines of MixMHCpred output to keep per run. Enough to see
# what it is complaining about, few enough that a program stuck in a warning
# loop cannot fill memory with it.
MAX_WARNINGS_PER_RUN = 20


@dataclass
class RunResult:
    """
    What one allele-by-length prediction produced.

    Attributes:
        length (int): the peptide length predicted.
        allele (str): the allele number, e.g. 'HLA-A*02:01'.
        allele_slug (str): the slug naming its folder and its column value.
        mixmhcpred_name (str): the name MixMHCpred was given, e.g. 'A0201'.
        trained (bool): True if MixMHCpred had a fitted motif for the allele,
            False if the motif was predicted pan-allelically from sequence.
        dataset (str): the peptide set's name, from the input file name. For a
            datastore register shard that is the shard's first residue.
        parquet_path (Path): the main prediction file, written or intended. With
            a destination that writes several - the datastore writes a strong
            and a weak binder shard - this is the one to look for first, and
            `output_paths` has all of them.
        raw_path (Path | None): the full raw output, if it was kept. MixMHCpred's
            own table for the folder layout, the full score distribution as
            parquet for the datastore.
        output_paths (tuple[Path, ...]): every file this run writes, including
            parquet_path. What a failed run removes, and what "already done"
            is judged on.
        peptide_count (int): how many peptides were predicted.
        chunk_count (int): how many MixMHCpred processes it took.
        strong_binders (int): predictions whose derived bind_level is SB.
        weak_binders (int): predictions whose derived bind_level is WB.
        error (str | None): why the run failed, or None if it did not.
        skipped (bool): True if the output already existed and overwrite was off.
        warnings (list[str]): distinct lines MixMHCpred printed while
            succeeding. Usually empty, and never fatal, but the first place to
            look when a run finishes and the numbers seem wrong.
    """
    length: int
    allele: str
    allele_slug: str
    dataset: str
    parquet_path: Path
    mixmhcpred_name: str = ''
    trained: bool = True
    raw_path: Path | None = None
    output_paths: tuple[Path, ...] = ()
    peptide_count: int = 0
    chunk_count: int = 0
    strong_binders: int = 0
    weak_binders: int = 0
    error: str | None = None
    skipped: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        """bool: True if the run produced predictions, or was deliberately skipped."""
        return self.error is None

    @property
    def label(self) -> str:
        """str: a short human-readable name for the run."""
        return f"{self.dataset} {self.length}mers {self.allele}"


@dataclass
class PredictionResult:
    """
    What a whole prediction run produced.

    Attributes:
        runs (list[RunResult]): one entry per allele-by-length prediction, in
            the order they were planned.
        elapsed_seconds (float): how long the run took.
        chunk_size (int): the chunk size actually used, which with the default
            `chunk_size=0` was decided from the work there was.
    """
    runs: list[RunResult] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    chunk_size: int = 0

    @property
    def failures(self) -> list[RunResult]:
        """list[RunResult]: the runs that failed."""
        return [run for run in self.runs if run.error is not None]

    @property
    def succeeded(self) -> bool:
        """bool: True if no run failed."""
        return not self.failures

    @property
    def peptide_count(self) -> int:
        """int: predictions written across every run."""
        return sum(run.peptide_count for run in self.runs)

    def frame(self) -> pl.DataFrame:
        """
        The summary as data, for a pipeline to log or store.

        Returns:
            pl.DataFrame: one row per run, with the paths as strings so the
                frame can be written straight out.
        """
        return pl.DataFrame([
            {
                'dataset': run.dataset,
                'length': run.length,
                'allele': run.allele,
                'allele_slug': run.allele_slug,
                'mixmhcpred_name': run.mixmhcpred_name,
                'trained': run.trained,
                'parquet_path': str(run.parquet_path),
                'raw_path': str(run.raw_path) if run.raw_path else None,
                'peptide_count': run.peptide_count,
                'chunk_count': run.chunk_count,
                'strong_binders': run.strong_binders,
                'weak_binders': run.weak_binders,
                'skipped': run.skipped,
                'error': run.error,
            }
            for run in self.runs
        ], schema={
            'dataset': pl.String, 'length': pl.Int64, 'allele': pl.String,
            'allele_slug': pl.String, 'mixmhcpred_name': pl.String, 'trained': pl.Boolean,
            'parquet_path': pl.String, 'raw_path': pl.String,
            'peptide_count': pl.Int64, 'chunk_count': pl.Int64,
            'strong_binders': pl.Int64, 'weak_binders': pl.Int64,
            'skipped': pl.Boolean, 'error': pl.String,
        })


@dataclass(frozen=True)
class _PlannedRun:
    """One allele-by-length prediction, and everything needed to carry it out."""
    peptide_file: PeptideFile
    allele: ResolvedAllele
    targets: PredictionTargets

    @property
    def key(self) -> tuple[int, str, str]:
        return (self.peptide_file.length, self.peptide_file.dataset, self.allele.slug)

    @property
    def label(self) -> str:
        return f"{self.peptide_file.length}mers {self.allele.number}"


@dataclass(frozen=True)
class _PlannedJob:
    """The runs that share one set of MixMHCpred processes, scored in the same calls."""
    peptide_file: PeptideFile
    runs: tuple[_PlannedRun, ...]

    @property
    def allele_names(self) -> list[str]:
        return [run.allele.mixmhcpred_name for run in self.runs]

    @property
    def label(self) -> str:
        # One allele reads as it always has; a batch says how many rather than
        # listing thirty-two names into a progress bar.
        if len(self.runs) == 1:
            return self.runs[0].label
        return f"{self.peptide_file.length}mers {len(self.runs)} alleles"


def predict(
    config: PredictionConfig | dict | None = None,
    *,
    progress: ProgressReporter | None = None,
    **settings,
) -> PredictionResult:
    """
    Run MixMHCpred over a peptide set for one or more alleles.

    Args:
        config (PredictionConfig | dict | None): the run's settings, as a config
            object or the dictionary a pipeline is likely to already hold.
        progress (ProgressReporter | None): where to report progress, or None
            for silence.
        **settings: config keys given as keyword arguments, merged over config.

    Returns:
        PredictionResult: one RunResult per allele-by-length prediction, whether
            it succeeded or failed. Nothing is raised for a failed run unless
            the config asks for it, so one bad allele does not lose the rest of
            a long run's work.

    Raises:
        ConfigError: if the settings are unusable.
        MixMHCpredNotFoundError: if no complete MixMHCpred install was found.
        UnknownAlleleError: if an allele cannot be resolved.
        PeptideInputError: if the peptide input is missing or malformed, or a
            requested dataset is not there.
        PredictionFailedError: if a run failed and strict is set.
    """
    config = _as_config(config, settings)
    # Guarded, because the reporter comes from the caller and a display that
    # raises must not be able to lose the results of a long run.
    reporter = GuardedProgressReporter(progress or NullProgressReporter())

    alleles = resolve_alleles(
        config.alleles, config.install.lib_folder, config.validate_alleles
    )
    source = config.peptide_source
    destination = config.destination
    peptide_files = source.discover(config.input_folder, config.lengths)
    peptide_files = _select_datasets(peptide_files, config.datasets)

    planned, results = _plan_runs(config, destination, peptide_files, alleles)
    if not planned:
        return PredictionResult(runs=_ordered_results(results, peptide_files, alleles))

    started = time.perf_counter()
    # Chunks live only for the run, and so do MixMHCpred's own output files:
    # the peptide parquet is the input of record, and a half-written chunk
    # folder left behind would be a trap for the next run.
    # Made inside `chunk_root` - the output volume by default - rather than
    # $TMPDIR, so the churn lands on the disk that was sized for the job. A
    # SIGKILL still leaves the folder behind; it is named for what made it so
    # the orphan is identifiable.
    with tempfile.TemporaryDirectory(
        prefix='mixmhcpred_chunks_', dir=config.chunk_root,
    ) as working_folder:
        working_folder = Path(working_folder)
        chunks_by_file, chunk_size = _chunk_peptide_files(
            config, source, planned, working_folder / 'chunks'
        )
        results.update(_run_predictions(
            config, destination, planned, chunks_by_file, working_folder / 'tables', reporter,
        ))
    elapsed = time.perf_counter() - started

    result = PredictionResult(
        runs=_ordered_results(results, peptide_files, alleles),
        elapsed_seconds=elapsed,
        chunk_size=chunk_size,
    )
    if config.strict and result.failures:
        raise PredictionFailedError(
            f"{len(result.failures)} of {len(result.runs)} predictions failed: "
            + '; '.join(f"{run.label}: {run.error}" for run in result.failures)
        )
    return result


def _select_datasets(
    peptide_files: list[PeptideFile],
    datasets: tuple[str, ...] | None,
) -> list[PeptideFile]:
    # Applied after discovery rather than inside a source, because every source
    # names its peptide sets and none of them should have to learn to filter.
    if datasets is None:
        return peptide_files
    wanted = set(datasets)
    selected = [each for each in peptide_files if each.dataset in wanted]
    # A requested dataset that is not there is an error, not a silent skip, for
    # the same reason a requested length is: a run that predicts nothing and
    # reports success is the hardest kind of failure to notice, and the obvious
    # way to reach it is a typo in a shard name.
    missing = sorted(wanted - {each.dataset for each in peptide_files})
    if missing:
        available = ', '.join(sorted({each.dataset for each in peptide_files}))
        raise PeptideInputError(
            f"No peptide set named {', '.join(missing)}. Found: {available}"
        )
    return selected


def _as_config(config, settings: dict) -> PredictionConfig:
    if isinstance(config, PredictionConfig) and not settings:
        return config
    # Each mapping's aliases are resolved before the merge, so 'allele' given as
    # a keyword overrides an 'alleles' already on the config rather than looking
    # like two keys fighting over one field.
    settings = normalise_config_keys(settings, PredictionConfig)
    if isinstance(config, PredictionConfig):
        # Keyword arguments over a config object: rebuilt through from_dict so
        # the merged values get the same validation as any other route in.
        base = {name: getattr(config, name) for name in config.__dataclass_fields__}
        return PredictionConfig.from_dict({**base, **settings})
    return PredictionConfig.from_dict(
        {**normalise_config_keys(config or {}, PredictionConfig), **settings}
    )


def _plan_runs(
    config: PredictionConfig,
    destination: PredictionDestination,
    peptide_files: list[PeptideFile],
    alleles: list[ResolvedAllele],
) -> tuple[list[_PlannedJob], dict[tuple, RunResult]]:
    # Returns the jobs that still have to be run, and the results of everything
    # that does not - today only the runs skipped because their output is
    # already there. Batched after skipping rather than before, so a resumed run
    # fills its processes with the alleles still missing instead of carrying the
    # gaps left by the ones already done.
    planned: list[_PlannedRun] = []
    skipped: dict[tuple, RunResult] = {}
    for peptide_file in peptide_files:
        for allele in alleles:
            # The destination owns the layout, so it owns both where the files
            # go and whether they are already all there.
            run = _PlannedRun(peptide_file, allele, destination.targets(peptide_file, allele))
            if not config.overwrite and destination.is_complete(run.targets):
                skipped[run.key] = _run_result(
                    run, peptide_count=0, chunk_count=0, error=None, skipped=True,
                )
                continue
            planned.append(run)
    return _batch_into_jobs(planned, config.alleles_per_process), skipped


def _batch_into_jobs(planned: list[_PlannedRun], alleles_per_process: int) -> list[_PlannedJob]:
    # Grouped by peptide file, because one MixMHCpred call takes one peptide
    # file and any number of alleles.
    runs_by_file: dict[Path, list[_PlannedRun]] = defaultdict(list)
    for run in planned:
        runs_by_file[run.peptide_file.path].append(run)

    jobs = []
    for runs in runs_by_file.values():
        batch_size = alleles_per_process or len(runs)
        for start in range(0, len(runs), batch_size):
            batch = runs[start:start + batch_size]
            jobs.append(_PlannedJob(peptide_file=batch[0].peptide_file, runs=tuple(batch)))
    return jobs


def _chunk_peptide_files(
    config: PredictionConfig,
    source,
    jobs: list[_PlannedJob],
    chunk_folder: Path,
) -> tuple[dict[Path, list[PeptideChunk]], int]:
    # Chunked once per peptide file rather than once per allele: the chunks are
    # the same peptides whichever allele is being predicted, so every extra
    # allele would otherwise rewrite the whole peptide set to disk again.
    chunk_folder.mkdir(parents=True, exist_ok=True)
    jobs_by_file: dict[Path, list[_PlannedJob]] = defaultdict(list)
    for job in jobs:
        jobs_by_file[job.peptide_file.path].append(job)

    chunks_by_file: dict[Path, list[PeptideChunk]] = {}
    chunk_size = 0
    for path, file_jobs in jobs_by_file.items():
        peptide_file = file_jobs[0].peptide_file
        peptides = source.read_peptides(peptide_file, config.peptide_column)
        # Sized from this file's own work: how many peptides there are, how many
        # alleles each process will score, and how many allele batches are
        # already sharing the chunks out. With an explicit chunk_size this is
        # just that number back.
        chunk_size = plan_chunk_size(
            peptide_count=len(peptides),
            workers=config.workers,
            chunk_size=config.chunk_size,
            alleles_per_chunk=max(len(job.runs) for job in file_jobs),
            batches=len(file_jobs),
        )
        chunks_by_file[path] = write_chunk_files(
            peptides,
            chunk_size=chunk_size,
            chunk_folder=chunk_folder,
            name=f"{peptide_file.dataset}__{peptide_file.length}mers",
        )
    return chunks_by_file, chunk_size


def _run_predictions(
    config: PredictionConfig,
    destination: PredictionDestination,
    jobs: list[_PlannedJob],
    chunks_by_file: dict[Path, list[PeptideChunk]],
    table_folder: Path,
    reporter: ProgressReporter,
) -> dict[tuple, RunResult]:
    # One bar per job rather than per run, because a job's alleles are scored in
    # the same processes and so make progress together. With one allele per
    # process a job is a run, and the bars read one to one with the output.
    table_folder.mkdir(parents=True, exist_ok=True)
    handles = {}
    for job_index, job in enumerate(jobs):
        peptide_count = sum(chunk.peptide_count for chunk in chunks_by_file[job.peptide_file.path])
        handles[job_index] = reporter.add_run(job.label, peptide_count * len(job.runs))

    results: dict[tuple, RunResult] = {}
    frames_by_run: dict[tuple, dict[int, pl.DataFrame]] = defaultdict(dict)
    # Appended to from the worker threads. list.append is atomic under the GIL,
    # and the same warning from every chunk is deduplicated when the run is
    # assembled, so a bounded number of distinct lines survives however many
    # chunks repeat them.
    warnings_by_run: dict[tuple, list[str]] = defaultdict(list)
    outstanding = {
        run.key: len(chunks_by_file[job.peptide_file.path]) for job in jobs for run in job.runs
    }
    failures: dict[tuple, str] = {}
    runs_by_key = {run.key: run for job in jobs for run in job.runs}

    # Threads rather than processes because the work happens in a subprocess, so
    # the GIL is released for the whole of the wait. One flat pool of chunk jobs
    # rather than a pool per length, so a worker that finishes a chunk picks up
    # the next one straight away instead of waiting on its own length - which on
    # Apple silicon is what keeps the four performance cores from idling while
    # the six efficiency cores finish.
    executor = ThreadPoolExecutor(max_workers=config.workers)
    try:
        futures = {}
        for job_index, job in enumerate(jobs):
            for chunk_index, chunk in enumerate(chunks_by_file[job.peptide_file.path]):
                futures[executor.submit(
                    run_chunk,
                    install=config.install,
                    chunk=chunk,
                    # A path of its own per chunk per job: MixMHCpred writes the
                    # whole file, so two jobs sharing one would overwrite each
                    # other's results.
                    output_file=table_folder / f"job{job_index:04d}_chunk{chunk_index:05d}.tsv",
                    alleles=job.allele_names,
                    qos=config.qos,
                    advance=lambda amount, key=job_index: reporter.advance(handles[key], amount),
                    on_warning=lambda line, job=job: [
                        warnings_by_run[run.key].append(line) for run in job.runs
                    ],
                )] = (job_index, chunk_index)

        for future in as_completed(futures):
            job_index, chunk_index = futures[future]
            job = jobs[job_index]
            # Recording failures per run means one bad allele cannot pass for a
            # successful run, while the other runs still finish. Every exception
            # is caught, not just this package's own: a chunk that fails for a
            # reason nobody anticipated - a reporter that raises, an unreadable
            # table - must still leave the other runs their results, which is
            # what a caller is promised when strict is off. A chunk carries every
            # allele in its job, so its failure is all of their failures.
            try:
                table = future.result()
                for name, frame in split_table_by_allele(table, job.allele_names).items():
                    frames_by_run[_run_key_for(job, name)][chunk_index] = frame
                # Released as soon as it is split: the wide table holds a column
                # pair per allele, and on a thirty-two allele batch that is most
                # of the memory the run uses.
                del table
            except Exception as chunk_error:
                error = _describe(chunk_error)
                if not any(run.key in failures for run in job.runs):
                    reporter.fail(handles[job_index], error)
                for run in job.runs:
                    failures.setdefault(run.key, error)

            stop = False
            for run in job.runs:
                run_key = run.key
                outstanding[run_key] -= 1
                if outstanding[run_key]:
                    continue
                # Assembled and written as soon as its last chunk lands, rather
                # than after the whole pool drains, so a finished allele's rows
                # can be released instead of every run's rows piling up.
                results[run_key] = _finalise_run(
                    runs_by_key[run_key],
                    frames_by_run.pop(run_key, {}),
                    destination=destination,
                    chunk_count=len(chunks_by_file[runs_by_key[run_key].peptide_file.path]),
                    thresholds=config.thresholds,
                    error=failures.get(run_key),
                    warnings=warnings_by_run.pop(run_key, []),
                )
                if config.strict and results[run_key].error:
                    stop = True

            if stop:
                # Nothing queued is worth running once a result is known to be
                # a failure, so give back the workers rather than the wall clock.
                executor.shutdown(wait=False, cancel_futures=True)
                break
    except BaseException:
        # Ctrl-C, most likely. Without cancelling the queue, shutting down would
        # quietly work through every chunk still waiting - minutes or hours of
        # what looks like a hang - and then discard the results anyway.
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        executor.shutdown(wait=True)

    # Anything still outstanding was abandoned by a strict stop. Some of it may
    # have finished, since a run is only assembled once its last chunk is
    # collected, so this says the run was abandoned rather than that it was
    # never started.
    job_index_by_run = {run.key: index for index, job in enumerate(jobs) for run in job.runs}
    reported = set()
    for run_key in outstanding:
        if run_key not in results:
            run = runs_by_key[run_key]
            error = failures.get(run_key, 'abandoned: an earlier failure stopped the run')
            # Once per bar, not once per allele sharing it.
            job_index = job_index_by_run[run_key]
            if run_key not in failures and job_index not in reported:
                reported.add(job_index)
                reporter.fail(handles[job_index], error)
            # Abandoned counts as failed, so its path must not keep an earlier
            # run's parquet either.
            _clear_stale_output(run)
            results[run_key] = _run_result(
                run,
                peptide_count=0,
                chunk_count=len(chunks_by_file[run.peptide_file.path]),
                error=error,
            )
    return results


def _run_key_for(job: _PlannedJob, mixmhcpred_name: str) -> tuple:
    # The table's columns are named after the MixMHCpred name, which is what
    # maps a column pair back onto the run whose parquet it belongs in.
    for run in job.runs:
        if run.allele.mixmhcpred_name == mixmhcpred_name:
            return run.key
    # split_table_by_allele is given this job's own allele names, so it can only
    # return those - but a KeyError here would be an unreadable way to find out
    # otherwise.
    raise MixMHCpredMultiprocessorError(
        f"MixMHCpred returned predictions for {mixmhcpred_name}, which is not in this job"
    )


def _describe(error: Exception) -> str:
    # An unanticipated failure needs its type in the message, since something
    # like a bare KeyError says nothing on its own.
    if isinstance(error, MixMHCpredMultiprocessorError):
        return str(error)
    return f"{type(error).__name__}: {error}"


def _finalise_run(
    run: _PlannedRun,
    frames_by_chunk: dict[int, pl.DataFrame],
    destination: PredictionDestination,
    chunk_count: int,
    thresholds,
    error: str | None,
    warnings: list[str] | None = None,
) -> RunResult:
    # Deduplicated and capped: every chunk of a long run tends to repeat the same
    # complaint, and the point is to see what MixMHCpred said, not how often.
    warnings = list(dict.fromkeys(warnings or []))[:MAX_WARNINGS_PER_RUN]
    if error is not None:
        _clear_stale_output(run)
        return _run_result(
            run, peptide_count=0, chunk_count=chunk_count, error=error, warnings=warnings,
        )

    try:
        # Chunks finish out of order, so reassemble by chunk index to put the
        # predictions back into peptide input order.
        merged = merge_allele_frames(
            [frames_by_chunk[chunk_index] for chunk_index in sorted(frames_by_chunk)]
        )
        predictions = build_predictions_frame(
            merged, run.allele.mixmhcpred_name, run.allele.slug, thresholds,
        )
        # The destination decides the layout, the file count and the write
        # mechanism, and reports back what it actually wrote.
        written = destination.write(run.peptide_file, run.allele, predictions, merged)
    except Exception as writing_error:
        # Broad, because assembling and writing go through polars, which raises
        # its own exceptions. Letting one of those out would lose every other
        # run's results on the way past.
        _clear_stale_output(run)
        return _run_result(
            run, peptide_count=0, chunk_count=chunk_count,
            error=_describe(writing_error), warnings=warnings,
        )

    binder_counts = predictions['bind_level'].value_counts().to_dict(as_series=False)
    binder_counts = dict(zip(binder_counts['bind_level'], binder_counts['count']))
    return _run_result(
        run,
        peptide_count=predictions.height,
        chunk_count=chunk_count,
        error=None,
        strong_binders=binder_counts.get('SB', 0),
        weak_binders=binder_counts.get('WB', 0),
        written=written,
        warnings=warnings,
    )


def _clear_stale_output(run: _PlannedRun) -> None:
    # A failed run must not leave the previous run's output sitting at the paths
    # it was asked to replace. They no longer correspond to anything: the peptide
    # set may have changed underneath them, and the documented positional join
    # would then be silently wrong. Worse, a retry with overwrite off would skip
    # the paths as though they held this run's results.
    # Every path the destination planned, not just the first: a destination that
    # writes a file per binding category could otherwise leave one category of a
    # failed run behind, which is the worst of both - present enough to be read,
    # and not present enough to be complete.
    # Best effort: a read-only output tree, or a directory sitting where a
    # parquet should go, must not turn one run's failure into the loss of every
    # other run's results on the way out.
    for path in run.targets.outputs:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _run_result(
    run: _PlannedRun,
    peptide_count: int,
    chunk_count: int,
    error: str | None,
    strong_binders: int = 0,
    weak_binders: int = 0,
    written: PredictionTargets | None = None,
    warnings: list[str] | None = None,
    skipped: bool = False,
) -> RunResult:
    # What was written if the run wrote anything, what was planned otherwise, so
    # that a failed or skipped run still reports the paths it concerns.
    targets = written or run.targets
    return RunResult(
        skipped=skipped,
        length=run.peptide_file.length,
        allele=run.allele.number,
        allele_slug=run.allele.slug,
        mixmhcpred_name=run.allele.mixmhcpred_name,
        trained=run.allele.trained,
        dataset=run.peptide_file.dataset,
        parquet_path=targets.primary,
        raw_path=targets.raw if written is not None else None,
        output_paths=tuple(targets.outputs),
        peptide_count=peptide_count,
        chunk_count=chunk_count,
        strong_binders=strong_binders,
        weak_binders=weak_binders,
        error=error,
        warnings=warnings or [],
    )


def _ordered_results(
    results: dict[tuple, RunResult],
    peptide_files: list[PeptideFile],
    alleles: list[ResolvedAllele],
) -> list[RunResult]:
    # Reported in the order the runs were planned - by length, then dataset,
    # then the order the alleles were given - rather than the order they
    # happened to finish in, so two runs of the same job read the same.
    ordered = []
    for peptide_file in peptide_files:
        for allele in alleles:
            key = (peptide_file.length, peptide_file.dataset, allele.slug)
            if key in results:
                ordered.append(results[key])
    return ordered
