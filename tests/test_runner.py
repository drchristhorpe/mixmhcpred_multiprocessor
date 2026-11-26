"""
Running one chunk, and noticing when it did not work.

This is where the stand-in predictor earns its place. MixMHCpred's own main.py
reports every input problem by printing a message and calling exit() with no
argument - status 0, no output file - so the return code proves nothing. These
tests pin down that the runner's real contract is the output file: present, one
row per peptide, in the order they were given.
"""

import pytest

from mixmhcpred_multiprocessor.chunking import write_chunk_files
from mixmhcpred_multiprocessor.errors import MixMHCpredRunError
from mixmhcpred_multiprocessor.install import resolve_install
from mixmhcpred_multiprocessor.parsing import split_table_by_allele
from mixmhcpred_multiprocessor.runner import run_chunk


@pytest.fixture
def install(fake_install, predictor_python):
    return resolve_install(fake_install, predictor_python)


@pytest.fixture
def chunk(tmp_path):
    peptides = ['AAAAAAAAA', 'CDEFGHIKL', 'MNPQRSTVW', 'YACDEFGHI']
    return write_chunk_files(peptides, 10, tmp_path, name='set__9mers')[0]


def test_a_chunk_comes_back_in_input_order(install, chunk, tmp_path):
    table = run_chunk(install, chunk, tmp_path / 'out.tsv', ['A0201'])

    assert table.height == chunk.peptide_count
    assert table['Peptide'].to_list() == chunk.path.read_text().splitlines()
    assert 'Score_A0201' in table.columns
    assert '%Rank_A0201' in table.columns


def test_several_alleles_come_back_as_columns(install, chunk, tmp_path):
    table = run_chunk(install, chunk, tmp_path / 'out.tsv', ['A0201', 'B0702'])

    # Wide, not stacked: one row per peptide however many alleles were asked
    # for, which is the opposite of netMHCpan's one block of rows per allele.
    assert table.height == chunk.peptide_count
    split = split_table_by_allele(table, ['A0201', 'B0702'])
    assert set(split) == {'A0201', 'B0702'}
    assert all(frame.height == chunk.peptide_count for frame in split.values())


def test_progress_is_advanced_once_per_chunk(install, chunk, tmp_path):
    advanced = []
    run_chunk(
        install, chunk, tmp_path / 'out.tsv', ['A0201', 'B0702'],
        advance=advanced.append,
    )
    # MixMHCpred writes to a file rather than streaming, so there is nothing to
    # report until the chunk is done - and then it is one score per peptide per
    # allele.
    assert advanced == [chunk.peptide_count * 2]


def test_warnings_are_reported_on_a_successful_run(install, chunk, tmp_path, monkeypatch):
    monkeypatch.setenv('FAKE_WARN', 'a numpy thing happened')
    warnings = []
    run_chunk(install, chunk, tmp_path / 'out.tsv', ['A0201'], on_warning=warnings.append)
    assert 'a numpy thing happened' in warnings


def test_a_silent_failure_is_caught(install, chunk, tmp_path, monkeypatch):
    # The one that matters most: exit 0, nothing printed, no file written.
    monkeypatch.setenv('FAKE_FAIL', 'silent')
    with pytest.raises(MixMHCpredRunError, match='wrote no output file'):
        run_chunk(install, chunk, tmp_path / 'out.tsv', ['A0201'])


def test_a_printed_error_with_a_zero_exit_is_caught(install, chunk, tmp_path, monkeypatch):
    monkeypatch.setenv('FAKE_FAIL', 'message')
    with pytest.raises(MixMHCpredRunError, match='ERROR'):
        run_chunk(install, chunk, tmp_path / 'out.tsv', ['A0201'])


def test_a_nonzero_exit_is_caught(install, chunk, tmp_path, monkeypatch):
    monkeypatch.setenv('FAKE_FAIL', 'nonzero')
    with pytest.raises(MixMHCpredRunError, match='exit 1'):
        run_chunk(install, chunk, tmp_path / 'out.tsv', ['A0201'])


def test_a_traceback_is_caught(install, chunk, tmp_path, monkeypatch):
    monkeypatch.setenv('FAKE_FAIL', 'traceback')
    with pytest.raises(MixMHCpredRunError):
        run_chunk(install, chunk, tmp_path / 'out.tsv', ['A0201'])


def test_a_short_result_is_caught(install, chunk, tmp_path, monkeypatch):
    monkeypatch.setenv('FAKE_FAIL', 'short')
    with pytest.raises(MixMHCpredRunError, match='expected 4 predictions, got 3'):
        run_chunk(install, chunk, tmp_path / 'out.tsv', ['A0201'])


def test_reordered_peptides_are_caught(install, chunk, tmp_path, monkeypatch):
    # A reordered result is self-consistent - the peptide column comes from the
    # predictor's own output - so nothing else would notice, and the documented
    # positional join would be silently wrong.
    monkeypatch.setenv('FAKE_FAIL', 'reorder')
    with pytest.raises(MixMHCpredRunError, match='different order'):
        run_chunk(install, chunk, tmp_path / 'out.tsv', ['A0201'])


def test_a_stale_output_file_cannot_pass_for_a_result(install, chunk, tmp_path, monkeypatch):
    output = tmp_path / 'out.tsv'
    run_chunk(install, chunk, output, ['A0201'])
    assert output.is_file()

    # The predictor writes its file last, so a previous run's file sitting at
    # the path would otherwise be indistinguishable from this run's result.
    monkeypatch.setenv('FAKE_FAIL', 'silent')
    with pytest.raises(MixMHCpredRunError, match='wrote no output file'):
        run_chunk(install, chunk, output, ['A0201'])
    assert not output.exists()


def test_no_alleles_is_rejected_before_starting_a_process(install, chunk, tmp_path):
    with pytest.raises(MixMHCpredRunError, match='At least one allele'):
        run_chunk(install, chunk, tmp_path / 'out.tsv', [])
