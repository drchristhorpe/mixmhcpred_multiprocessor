"""
The orchestration: planning, batching, writing, and surviving a failure.

The invariant worth most here is that chunking is invisible: a run split eleven
ways has to produce the same parquet as a run that was not split at all. The
whole package is built on the output joining back to the input peptide parquet
row for row, and a chunk reassembled in the wrong order would look perfectly
self-consistent while being silently wrong.
"""

import polars as pl
import pytest

from mixmhcpred_multiprocessor.errors import ConfigError, PredictionFailedError
from mixmhcpred_multiprocessor.parsing import PREDICTION_COLUMNS
from mixmhcpred_multiprocessor.predict import predict


@pytest.fixture
def settings(fake_install, predictor_python, peptide_set, tmp_path):
    return dict(
        input_folder=peptide_set,
        output_folder=tmp_path / 'predictions',
        mixmhcpred_path=fake_install,
        python_path=predictor_python,
        alleles=['HLA-A*02:01'],
    )


def test_a_run_writes_one_parquet_per_length_per_allele(settings, tmp_path):
    result = predict(settings, alleles=['HLA-A*02:01', 'HLA-B*07:02'])

    assert result.succeeded, [run.error for run in result.failures]
    assert len(result.runs) == 4
    for slug in ('hla_a_02_01', 'hla_b_07_02'):
        for length in (9, 10):
            written = tmp_path / 'predictions' / slug / f"{length}mers" / 'testset.parquet'
            assert written.is_file()
            frame = pl.read_parquet(written)
            assert frame.columns == list(PREDICTION_COLUMNS)
            assert frame.height == 25
            assert frame['allele_slug'].unique().to_list() == [slug]
            assert frame['peptide_sequence'].str.len_chars().unique().to_list() == [length]


def test_the_output_joins_back_to_the_input_row_for_row(settings, peptide_set, tmp_path):
    predict(settings)

    peptides = pl.read_parquet(peptide_set / '9mers' / 'testset.parquet')
    predictions = pl.read_parquet(
        tmp_path / 'predictions' / 'hla_a_02_01' / '9mers' / 'testset.parquet'
    )
    assert predictions['peptide_sequence'].to_list() == peptides['peptide_sequence'].to_list()


@pytest.mark.parametrize('chunk_size, alleles_per_process', [
    (0, 0), (1, 1), (3, 1), (3, 2), (7, 0), (25, 1), (1000, 0),
])
def test_chunking_and_batching_do_not_change_the_output(
    settings, tmp_path, chunk_size, alleles_per_process,
):
    panel = ['HLA-A*02:01', 'HLA-B*07:02', 'HLA-C*07:01']
    reference = predict(
        settings, alleles=panel, output_folder=tmp_path / 'reference',
        chunk_size=1000, alleles_per_process=1, workers=1,
    )
    assert reference.succeeded

    split = predict(
        settings, alleles=panel, output_folder=tmp_path / 'split',
        chunk_size=chunk_size, alleles_per_process=alleles_per_process, workers=4,
    )
    assert split.succeeded, [run.error for run in split.failures]

    for slug in ('hla_a_02_01', 'hla_b_07_02', 'hla_c_07_01'):
        for length in (9, 10):
            path = f"{slug}/{length}mers/testset.parquet"
            assert pl.read_parquet(tmp_path / 'reference' / path).equals(
                pl.read_parquet(tmp_path / 'split' / path)
            ), f"{path} changed at chunk_size={chunk_size}"


def test_bind_level_is_derived_from_the_rank(settings, tmp_path):
    result = predict(settings, strong_binder_rank=10.0, weak_binder_rank=40.0)
    assert result.succeeded

    frame = pl.read_parquet(
        tmp_path / 'predictions' / 'hla_a_02_01' / '9mers' / 'testset.parquet'
    )
    assert frame.filter(pl.col('rank_mix') <= 10.0)['bind_level'].unique().to_list() == ['SB']
    assert frame.filter(
        (pl.col('rank_mix') > 10.0) & (pl.col('rank_mix') <= 40.0)
    )['bind_level'].unique().to_list() == ['WB']
    # Null above the weak threshold, matching netMHCpan's absent marker.
    assert frame.filter(pl.col('rank_mix') > 40.0)['bind_level'].null_count() == \
        frame.filter(pl.col('rank_mix') > 40.0).height
    assert result.runs[0].strong_binders == frame.filter(pl.col('bind_level') == 'SB').height


def test_thresholds_the_wrong_way_round_are_rejected(settings):
    with pytest.raises(ConfigError, match='strong binder rank'):
        predict(settings, strong_binder_rank=5.0, weak_binder_rank=1.0)


def test_raw_output_keeps_mixmhcpreds_own_column_names(settings, tmp_path):
    predict(settings, raw_output_folder=tmp_path / 'raw')

    raw = pl.read_csv(tmp_path / 'raw' / 'testset__9mers_hla_a_02_01.tsv', separator='\t')
    assert raw.columns == ['Peptide', 'Score_A0201', '%Rank_A0201']
    # The best-allele columns describe the batch, not the peptide, so they are
    # dropped here exactly as they are from the parquet.
    assert 'BestAllele' not in raw.columns
    assert raw.height == 25


def test_a_finished_run_can_be_skipped(settings, tmp_path):
    first = predict(settings)
    assert first.succeeded
    written = tmp_path / 'predictions' / 'hla_a_02_01' / '9mers' / 'testset.parquet'
    before = written.stat().st_mtime_ns

    second = predict(settings, overwrite=False)
    assert all(run.skipped for run in second.runs)
    assert written.stat().st_mtime_ns == before


def test_a_resumed_run_only_fills_what_is_missing(settings, tmp_path):
    predict(settings, alleles=['HLA-A*02:01'])
    resumed = predict(
        settings, alleles=['HLA-A*02:01', 'HLA-B*07:02'], overwrite=False,
    )
    done = {run.allele: run.skipped for run in resumed.runs}
    assert done == {'HLA-A*02:01': True, 'HLA-B*07:02': False}


def test_one_failed_allele_does_not_lose_the_others(settings, tmp_path, monkeypatch):
    # The predictor fails for everything, so this checks the shape of the
    # reporting rather than a partial failure: every run is marked failed, with
    # its own reason, and nothing is raised.
    monkeypatch.setenv('FAKE_FAIL', 'silent')
    result = predict(settings, alleles=['HLA-A*02:01', 'HLA-B*07:02'])

    assert not result.succeeded
    assert len(result.failures) == 4
    assert all('wrote no output file' in run.error for run in result.failures)
    assert result.peptide_count == 0


def test_strict_raises_on_the_first_failure(settings, monkeypatch):
    monkeypatch.setenv('FAKE_FAIL', 'nonzero')
    with pytest.raises(PredictionFailedError, match='predictions failed'):
        predict(settings, strict=True)


def test_a_failed_run_does_not_leave_the_previous_parquet_behind(
    settings, tmp_path, monkeypatch,
):
    predict(settings)
    written = tmp_path / 'predictions' / 'hla_a_02_01' / '9mers' / 'testset.parquet'
    assert written.is_file()

    # The peptide set may have changed underneath it, so a stale parquet at this
    # path would make the documented positional join silently wrong - and a
    # retry with overwrite off would skip it as though it held real results.
    monkeypatch.setenv('FAKE_FAIL', 'silent')
    result = predict(settings)
    assert not result.succeeded
    assert not written.exists()


def test_warnings_are_collected_and_deduplicated(settings, monkeypatch):
    monkeypatch.setenv('FAKE_WARN', 'the same complaint every chunk')
    result = predict(settings, chunk_size=2)

    assert result.succeeded
    # Every chunk repeats it; the point is to see what it said, not how often.
    assert result.runs[0].warnings.count('the same complaint every chunk') == 1


def test_only_the_lengths_asked_for_are_predicted(settings, tmp_path):
    result = predict(settings, lengths=[9])
    assert [run.length for run in result.runs] == [9]
    assert not (tmp_path / 'predictions' / 'hla_a_02_01' / '10mers').exists()


def test_the_summary_frame_describes_every_run(settings):
    result = predict(settings, alleles=['HLA-A*02:01', 'HLA-A*31:01'])
    frame = result.frame()

    assert frame.height == 4
    assert set(frame['allele_slug'].unique()) == {'hla_a_02_01', 'hla_a_31_01'}
    # A0201 has a fitted motif in the fake install's list; A3101 does not.
    trained = dict(zip(frame['allele_slug'], frame['trained']))
    assert trained == {'hla_a_02_01': True, 'hla_a_31_01': False}


def test_the_resolved_chunk_size_is_reported(settings):
    result = predict(settings, chunk_size=0, workers=4)
    # With 25 peptides there was never enough work to spread, so it is one
    # chunk - and saying so is the point of reporting it.
    assert result.chunk_size == 25
    assert all(run.chunk_count == 1 for run in result.runs)
