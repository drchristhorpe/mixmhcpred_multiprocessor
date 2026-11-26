"""
Running MixMHCpred over a single chunk of peptides.

One process per chunk. Everything about detecting a failed run lives here,
because MixMHCpred has more than one way of not doing what was asked, and one
of them is particularly easy to miss:

    `code/main.py` reports every input problem by printing a message and
    calling `exit()` with no argument - which is exit status 0. An unknown
    allele, a peptide of the wrong length, a residue outside the twenty, an
    empty input file: all of them are a clean exit with no output file written.
    So the return code cannot be trusted on its own, and the real contract is
    the output file: it must exist, hold one row per peptide, and hold them in
    the order they were given.

A chunk can be scored against several alleles in the one process. Scoring is
per allele - the cost rises with every one - but the 0.3 s of interpreter and
model loading is paid once, so a batch of alleles is worth having whenever
there are more alleles than chunks to keep the workers busy.

MixMHCpred writes its table to the file named by -o rather than to stdout, so
unlike netMHCpan there is nothing to count as it streams. Progress therefore
advances a chunk at a time, which is the other reason chunk sizing matters.
"""

import os
import signal
import subprocess
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

import polars as pl

from mixmhcpred_multiprocessor.chunking import PeptideChunk
from mixmhcpred_multiprocessor.errors import MixMHCpredRunError
from mixmhcpred_multiprocessor.install import MixMHCpredInstall
from mixmhcpred_multiprocessor.parsing import PEPTIDE_COLUMN, read_prediction_table


# How long to give a MixMHCpred that has closed its pipes but not yet exited.
# Generous, because this is only ever reached when something is already wrong,
# and stingy enough that one stuck process cannot hold a worker indefinitely.
SHUTDOWN_TIMEOUT_SECONDS = 30

# How long to keep collecting output after MixMHCpred has exited. Short,
# because by then everything it wrote is already in the pipe.
OUTPUT_GRACE_SECONDS = 5

# Lines on stdout that mean main.py gave up. It exits 0 when it does, so these
# are the only early warning there is - but they are a courtesy, not the
# contract: the output file checks below catch a failure whether or not its
# message was one of these.
FAILURE_MARKERS = (
    'ERROR',
    'Error in input sequence',
    'Incompatible peptide length',
    'Empty peptide file',
    'Please make sure you have the correct name',
    'Traceback (most recent call last)',
)

# What a completed run prints last. Not required - a run that wrote a correct
# table has done its job however it announced it - but useful in an error
# message, since its absence says the program stopped early rather than
# producing something unreadable.
COMPLETION_MARKER = 'DONE'

# How many characters of a failed run's output to quote. Enough for main.py's
# multi-line messages and the tail of a traceback, bounded so that a program
# stuck in a print loop cannot put a megabyte into an exception.
MAX_REPORTED_OUTPUT = 4000


def run_chunk(
    install: MixMHCpredInstall,
    chunk: PeptideChunk,
    output_file: Path,
    alleles: str | Sequence[str],
    qos: str | None = None,
    advance: Callable[[int], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
) -> pl.DataFrame:
    """
    Run MixMHCpred over one chunk of peptides, against one or more alleles.

    Args:
        install (MixMHCpredInstall): the resolved MixMHCpred installation.
        chunk (PeptideChunk): the chunk file and how many peptides it holds.
        output_file (Path): where this chunk's table should be written. It has
            to be a path of its own per chunk, since MixMHCpred writes the whole
            file; the caller owns it and may delete it afterwards.
        alleles (str | Sequence[str]): the alleles in MixMHCpred's own naming,
            e.g. 'A0201', or several of them to score in this one process.
        qos (str | None): a macOS quality of service clamp to run under, which
            confines the process to the efficiency cores so a long run can
            share the machine. None runs at normal priority.
        advance (Callable[[int], None] | None): called once, with the chunk's
            peptide count times the number of alleles, when the chunk is done.
            MixMHCpred writes to a file rather than to stdout, so there is
            nothing to report before then.
        on_warning (Callable[[str], None] | None): called with each line
            MixMHCpred wrote on a run that otherwise succeeded. On a failed run
            the same output goes into the error instead, so it is never lost
            twice.

    Returns:
        pl.DataFrame: the chunk's table, in MixMHCpred's own wide layout: one
            row per peptide in the order they were given, and one score and rank
            column per allele.

    Raises:
        MixMHCpredRunError: if MixMHCpred could not be started, exited non-zero,
            reported a problem, wrote no table, or returned anything other than
            one row per peptide in the order they were supplied.
    """
    allele_names = [alleles] if isinstance(alleles, str) else list(alleles)
    if not allele_names:
        raise MixMHCpredRunError("At least one allele is needed to run a chunk")

    output_file = Path(output_file)
    # Removed before the run, not after: main.py writes the file at the very
    # end, so anything already at the path would otherwise be indistinguishable
    # from this run's result if the run failed before writing.
    output_file.unlink(missing_ok=True)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    process, lines = _start(install.command(chunk.path, output_file, allele_names, qos))
    output = _collect(process, lines)

    failures = [line for line in output.splitlines() if any(
        marker in line for marker in FAILURE_MARKERS
    )]
    if process.returncode != 0:
        raise MixMHCpredRunError(f"exit {process.returncode}: {_quote(output) or 'no output'}")
    if failures:
        # main.py exits 0 after printing these, so this is the only place the
        # return code would have let them through.
        raise MixMHCpredRunError(_quote('\n'.join(failures)))
    if not output_file.is_file():
        raise MixMHCpredRunError(
            "MixMHCpred exited 0 but wrote no output file"
            + ('' if COMPLETION_MARKER in output else ' and did not finish')
            + (f". It said: {_quote(output)}" if output.strip() else '')
        )

    table = read_prediction_table(output_file)
    _check_peptides(table, chunk)

    # Only on the way out of a successful run: a chunk that failed has already
    # put this same output into its error message.
    if on_warning is not None:
        for line in output.splitlines():
            line = line.strip()
            if line and line != COMPLETION_MARKER:
                on_warning(line)
    if advance is not None:
        advance(chunk.peptide_count * len(allele_names))
    return table


def _start(command: list[str]) -> tuple[subprocess.Popen, list[str]]:
    # No shell. MixMHCpred's own wrapper builds its python call as a string and
    # runs it through eval, which is why a path with a space in it defeats it;
    # main.py is invoked directly here, with the arguments as a list.
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            # Merged, because main.py prints its failures to stdout and its
            # tracebacks to stderr, and an error message wants both in the order
            # they happened.
            stderr=subprocess.STDOUT,
            text=True,
            # Undecodable bytes are replaced rather than raised on: a stray byte
            # in a warning should not lose a chunk's worth of real predictions.
            errors='replace',
            # Its own process group, so that killing it kills what it started.
            start_new_session=True,
        )
    except OSError as start_error:
        raise MixMHCpredRunError(
            f"Could not run {' '.join(command[:2])}: {start_error}"
        ) from start_error
    return process, []


def _collect(process: subprocess.Popen, lines: list[str]) -> str:
    # Drained by its own thread rather than read after waiting. The output is
    # only a handful of lines in the normal case, but a traceback or a numpy
    # warning per peptide would overflow the pipe buffer, and a MixMHCpred
    # blocked on its own write would then hang this wait for good.
    reader = threading.Thread(target=lines.extend, args=(process.stdout,), daemon=True)
    try:
        reader.start()
    except BaseException:
        _terminate(process)
        raise

    try:
        process.wait()
    except BaseException:
        # Ctrl-C, most likely. Killed rather than left running: without this the
        # process keeps its pipes open and the thread pool's shutdown waits on
        # it for ever.
        _terminate(process)
        raise
    finally:
        # It has exited, so everything it wrote is already in the pipe; this is
        # a short grace to collect it, not a wait on anything.
        reader.join(timeout=OUTPUT_GRACE_SECONDS)
        if not reader.is_alive():
            process.stdout.close()
    return ''.join(lines)


def _terminate(process: subprocess.Popen) -> None:
    # The whole process group, not just the process: numpy and pandas both start
    # helper threads, and a python that has been signalled while importing can
    # leave a child holding the pipes open - which is the hang this prevents.
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (OSError, AttributeError):
        # No process group to kill, or a platform without them.
        process.kill()
    try:
        process.wait(timeout=SHUTDOWN_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        pass


def _check_peptides(table: pl.DataFrame, chunk: PeptideChunk) -> None:
    # The output parquet is written in this order and joined back to the peptide
    # parquet positionally, so 'MixMHCpred answers in the order it was asked' is
    # load bearing - and it is not free: main.py sorts the peptides by length to
    # score them and sorts them back afterwards. It is also the one assumption
    # nothing else would catch, since a reordered result is self-consistent: the
    # peptide column comes from MixMHCpred's own output, so the frame would look
    # right and silently mismatch the input instead.
    if table.height != chunk.peptide_count:
        raise MixMHCpredRunError(
            f"expected {chunk.peptide_count} predictions, got {table.height}"
        )

    expected = [line for line in chunk.path.read_text().splitlines() if line.strip()]
    returned = table[PEPTIDE_COLUMN].cast(pl.String).to_list()
    if returned == expected:
        return

    difference = next(
        (index for index, (was, got) in enumerate(zip(expected, returned)) if was != got),
        min(len(expected), len(returned)),
    )
    raise MixMHCpredRunError(
        "MixMHCpred returned peptides in a different order to the input: position "
        f"{difference + 1} was {expected[difference] if difference < len(expected) else 'nothing'!r}, "
        f"got {returned[difference] if difference < len(returned) else 'nothing'!r}"
    )


def _quote(output: str) -> str:
    output = ' '.join(output.split())
    if len(output) <= MAX_REPORTED_OUTPUT:
        return output
    return f"{output[:MAX_REPORTED_OUTPUT]}... (truncated)"
