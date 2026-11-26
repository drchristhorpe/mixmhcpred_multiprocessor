"""
Chunk sizing and chunk files.

The sizing is the one piece of tuning this package does on the user's behalf, so
the tests are about the two ways it can be wrong: chunks so small that process
startup dominates, and chunks so few that workers sit idle.
"""

import pytest

from mixmhcpred_multiprocessor.chunking import (
    CHUNKS_PER_WORKER,
    MINIMUM_AUTOMATIC_SCORES,
    plan_chunk_size,
    write_chunk_files,
)
from mixmhcpred_multiprocessor.errors import ConfigError


def test_an_explicit_chunk_size_is_used_as_it_is():
    assert plan_chunk_size(peptide_count=10_000_000, workers=8, chunk_size=1234) == 1234


def test_chunks_are_sized_to_keep_every_worker_fed():
    size = plan_chunk_size(peptide_count=10_000_000, workers=10)
    chunks = -(-10_000_000 // size)
    assert chunks == 10 * CHUNKS_PER_WORKER


def test_chunks_do_not_go_below_the_startup_floor():
    # Ten workers over 100,000 peptides would be 2,500 each by even division,
    # which would spend most of every process starting up. The floor wins.
    size = plan_chunk_size(peptide_count=100_000, workers=10)
    assert size == MINIMUM_AUTOMATIC_SCORES


def test_a_peptide_set_smaller_than_the_floor_is_one_chunk():
    # There was never enough work to spread, and one process finishing quickly
    # beats ten processes each paying 0.3 s to start.
    size = plan_chunk_size(peptide_count=5_000, workers=10)
    assert size == 5_000


def test_the_floor_is_measured_in_scores_not_peptides():
    # A chunk scored against ten alleles does ten times the work per peptide, so
    # it needs a tenth as many peptides to outweigh the same startup.
    one = plan_chunk_size(peptide_count=100_000, workers=10, alleles_per_chunk=1)
    ten = plan_chunk_size(peptide_count=100_000, workers=10, alleles_per_chunk=10)
    assert one == MINIMUM_AUTOMATIC_SCORES
    assert ten == MINIMUM_AUTOMATIC_SCORES // 10


def test_allele_batches_already_share_the_chunks_out():
    # With four batches each scoring every chunk, the chunks are already handed
    # out four times over, so they do not also need dividing by four.
    alone = plan_chunk_size(peptide_count=10_000_000, workers=10, batches=1)
    batched = plan_chunk_size(peptide_count=10_000_000, workers=10, batches=4)
    assert batched > alone


@pytest.mark.parametrize('arguments', [
    dict(peptide_count=1000, workers=0),
    dict(peptide_count=1000, workers=4, chunk_size=-1),
    dict(peptide_count=1000, workers=4, alleles_per_chunk=0),
])
def test_unusable_sizing_arguments_are_rejected(arguments):
    with pytest.raises(ConfigError):
        plan_chunk_size(**arguments)


def test_chunk_files_preserve_input_order(tmp_path):
    peptides = [f"PEPTIDE{index:03d}" for index in range(25)]
    chunks = write_chunk_files(peptides, chunk_size=10, chunk_folder=tmp_path, name='set')

    assert [chunk.peptide_count for chunk in chunks] == [10, 10, 5]
    # Reassembling in chunk order has to reproduce the input exactly: that is
    # what lets the output parquet be joined back positionally.
    rejoined = [
        line for chunk in chunks for line in chunk.path.read_text().splitlines() if line
    ]
    assert rejoined == peptides


def test_chunk_files_are_named_uniquely_within_a_folder(tmp_path):
    first = write_chunk_files(['AAAAAAAAA'], 1, tmp_path, name='set__9mers')
    second = write_chunk_files(['CCCCCCCCC'], 1, tmp_path, name='set__10mers')
    assert first[0].path != second[0].path
    assert first[0].path.read_text() == 'AAAAAAAAA'


def test_a_chunk_size_below_one_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match='at least 1'):
        write_chunk_files(['AAAAAAAAA'], chunk_size=0, chunk_folder=tmp_path, name='set')
