"""
Splitting a peptide set into chunk files.

MixMHCpred takes a file of one peptide per line and scores it in a single
thread, so the only way to use more than one core is to hand several processes a
piece of the work each. Chunks are written into a temporary folder and never
persisted: the peptide parquet is the input of record.

How big a chunk should be is the one tuning decision that matters, and the
answer is nothing like netMHCpan's.

    A MixMHCpred process costs about 0.3 s before it scores anything. It is a
    Python program, and that is the cost of the interpreter, numpy, pandas, and
    reading the PWMs and per-rank tables for seven peptide lengths out of a
    111 MB library. A pan-allelic allele costs more again, since its motif is
    predicted rather than read.

    Scoring itself costs about 4 us per peptide per allele - roughly 250,000
    peptides a second on one performance core.

So the startup is worth about 75,000 peptides. netmhcpan_multiprocessor's
5,000-peptide chunks would spend 94% of every process on startup; here a chunk
wants to be in the hundreds of thousands. That is in direct tension with
balancing the workers, which wants chunks small enough that no worker is left
holding the last big one - and on Apple silicon the imbalance is real whatever
the scheduler does, because the efficiency cores run at around a third of the
speed of the performance cores.

`plan_chunk_size` resolves the tension by sizing chunks from the work there
actually is: enough chunks to keep every worker fed a few times over, but never
so small that startup dominates. A peptide set too small to fill one chunk per
worker simply runs in fewer processes, which is the right answer - two cores
finishing in 0.4 s beats ten cores finishing in 0.35 s and is far easier to
reason about.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from mixmhcpred_multiprocessor.errors import ConfigError


# The floor on an automatically sized chunk, counted in peptide scores rather
# than peptides: a chunk scored against eight alleles does eight times the work
# per peptide, and it is the work that has to outweigh the startup. One
# MixMHCpred startup buys about 75,000 scores, so a floor of 50,000 spends
# roughly 40% of its process getting ready. That is as much waste as is worth
# tolerating to get another core working, and below it the next core stops
# paying for itself.
MINIMUM_AUTOMATIC_SCORES = 50_000

# The floor on an automatically sized chunk counted in peptides, which is the
# one that binds when many alleles are asked for at once.
#
# The floor above assumes a startup costs a fixed number of scores. It does not:
# a process loads a model per allele, so startup grows with the alleles asked
# for. Measured over the 170-allele register run, one process costs about 112 s
# at 138 alleles - 0.81 s per allele - against about 10 us per score.
#
# Both sides of that scale with the allele count, so it cancels, and the
# break-even is a number of peptides alone: about 78,000 peptides per chunk for
# scoring to equal startup, whether the run asks for one allele or two hundred.
# 100,000 keeps startup to a little under half of a chunk and is what the
# measurements supported - at 138 alleles, chunks of 109,000 peptides beat
# 51,000 by 1.08x and 25,000 by 1.63x.
#
# This is why MINIMUM_AUTOMATIC_SCORES cannot do the job: divided by 138
# alleles it permits chunks of 362 peptides, so it stops binding at exactly the
# allele counts where startup has become the whole cost.
MINIMUM_AUTOMATIC_PEPTIDES = 100_000

# How many chunks each worker should get, when there is enough work to go round.
# Four is the usual compromise: enough that a worker which draws a slow chunk,
# or runs on an efficiency core, can be overtaken rather than deciding the
# finishing time, and few enough that the startup overhead stays near its floor.
# It is a ceiling, not a target: `plan_chunk_size` will use fewer when the
# chunks would fall below the floors above.
CHUNKS_PER_WORKER = 4


@dataclass(frozen=True)
class PeptideChunk:
    """
    One chunk file handed to a single MixMHCpred process.

    Attributes:
        path (Path): the chunk file, one peptide per line.
        peptide_count (int): how many peptides it holds, so a short result can
            be caught.
    """
    path: Path
    peptide_count: int


def plan_chunk_size(
    peptide_count: int,
    workers: int,
    chunk_size: int = 0,
    alleles_per_chunk: int = 1,
    batches: int = 1,
) -> int:
    """
    Decide how many peptides one MixMHCpred process should score.

    Args:
        peptide_count (int): how many peptides there are to score.
        workers (int): how many concurrent processes will share them.
        chunk_size (int): an explicit size, used as it is. 0 sizes the chunks
            from the work there is.
        alleles_per_chunk (int): how many alleles one process scores at once.
            A chunk's work is its peptides times this, which is what the floor
            is measured against.
        batches (int): how many allele batches the run is split into. Each batch
            scores every chunk, so the chunks are already shared out `batches`
            times over and only need dividing by what is left.

    Returns:
        int: the chunk size to use, at least 1.

    Raises:
        ConfigError: if chunk_size is negative, or workers or alleles_per_chunk
            is less than 1.

    Note:
        The automatic size aims for CHUNKS_PER_WORKER pieces of work per worker
        and cuts that back when the pieces would fall below
        MINIMUM_AUTOMATIC_PEPTIDES, which is where a process spends more time
        starting up than scoring. It still gives every worker a piece while the
        pieces clear MINIMUM_AUTOMATIC_SCORES, and drops to a single chunk when
        the whole peptide set is smaller than that - one chunk, one process, and
        there was never enough work to spread.

        With many alleles the peptide floor is the one that binds, because
        startup grows with the alleles a process loads while the scores floor
        does not: at 138 alleles this returns one chunk per worker, where the
        old sizing returned four and spent 80% of the run on startup.
    """
    if chunk_size < 0:
        raise ConfigError(f"chunk_size cannot be negative, got {chunk_size}")
    if workers < 1:
        raise ConfigError(f"workers must be at least 1, got {workers}")
    if alleles_per_chunk < 1:
        raise ConfigError(f"alleles_per_chunk must be at least 1, got {alleles_per_chunk}")
    if chunk_size:
        return chunk_size
    if peptide_count < 1:
        return 1

    # How many pieces to cut the work into, rather than how big a piece is:
    # the startups run in parallel, one per worker, so cutting the work more
    # finely is free up to one piece per worker and costs a whole startup per
    # piece after that. Three things bound it.
    #
    # What the workers could use, which is the ceiling:
    ceiling = max(1, (workers * CHUNKS_PER_WORKER) // max(1, batches))
    # What the peptides can carry: past one piece per worker, each further
    # round of pieces buys load balancing and costs a startup wave, and is
    # only worth it while a piece still has MINIMUM_AUTOMATIC_PEPTIDES in it.
    # This is the bound that binds when many alleles are asked for.
    wanted = max(workers, peptide_count // MINIMUM_AUTOMATIC_PEPTIDES)
    pieces = max(1, min(ceiling, wanted, peptide_count))

    # Rounding up means the last chunk is the short one rather than there being
    # an extra chunk of a handful of peptides, which would cost a whole startup.
    size = max(1, math.ceil(peptide_count / pieces))

    # Then the floor in scores, which is a lower bound on the size and not on
    # the count. It does one job the peptide floor cannot: stop a set small
    # enough for a single process fanning out over every core, where the
    # startups would be most of the wall clock. It cannot decide how many
    # pieces to cut, because dividing it by the allele count makes it vanish
    # at exactly the allele counts where startup has become the whole cost.
    return max(size, min(peptide_count, MINIMUM_AUTOMATIC_SCORES // max(1, alleles_per_chunk)))


def write_chunk_files(
    peptides: Sequence[str],
    chunk_size: int,
    chunk_folder: Path,
    name: str,
) -> list[PeptideChunk]:
    """
    Split a list of peptides into chunk files small enough to spread across workers.

    Args:
        peptides (Sequence[str]): the peptides, in the order they are to be predicted.
        chunk_size (int): the maximum number of peptides per chunk.
        chunk_folder (Path): a directory to write the chunk files into.
        name (str): a name for the chunk files, unique within the folder.

    Returns:
        list[PeptideChunk]: each chunk in input order. Reassembling the chunks in
            this order reproduces the input peptide order exactly, which is what
            lets the output parquet be joined back positionally.

    Raises:
        ConfigError: if chunk_size is less than 1.
    """
    if chunk_size < 1:
        raise ConfigError(f"chunk_size must be at least 1, got {chunk_size}")

    chunk_folder = Path(chunk_folder)
    chunks = []
    for chunk_index, start in enumerate(range(0, len(peptides), chunk_size)):
        chunk_peptides = peptides[start:start + chunk_size]
        chunk_path = chunk_folder / f"{name}__chunk{chunk_index:04d}.txt"
        chunk_path.write_text('\n'.join(chunk_peptides))
        chunks.append(PeptideChunk(path=chunk_path, peptide_count=len(chunk_peptides)))
    return chunks
