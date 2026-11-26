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

# How many chunks each worker should get, when there is enough work to go round.
# Four is the usual compromise: enough that a worker which draws a slow chunk,
# or runs on an efficiency core, can be overtaken rather than deciding the
# finishing time, and few enough that the startup overhead stays near its floor.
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
        The automatic size aims for CHUNKS_PER_WORKER pieces of work per worker,
        counting an allele batch over a chunk as one piece, and will not put
        fewer than MINIMUM_AUTOMATIC_SCORES scores in a chunk unless the whole
        peptide set is smaller than that - in which case it is one chunk, one
        process, and there was never enough work to spread.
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

    # Divide the work evenly first, then raise it to the floor. Rounding up
    # means the last chunk is the short one rather than there being an extra
    # chunk of a handful of peptides, which would cost a whole process startup.
    wanted_pieces = max(1, (workers * CHUNKS_PER_WORKER) // max(1, batches))
    wanted = math.ceil(peptide_count / wanted_pieces)
    floor = max(1, MINIMUM_AUTOMATIC_SCORES // alleles_per_chunk)
    return max(min(peptide_count, floor), wanted)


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
