"""
Reading MixMHCpred's table.

The table is wide - one column pair per allele - so splitting a multi-allele run
means selecting columns, and getting that wrong would put one allele's scores in
another's parquet. Which is why an allele that is missing, or one that was never
asked for, is a failure rather than something to quietly drop.
"""

import polars as pl
import pytest

from mixmhcpred_multiprocessor.errors import MixMHCpredRunError
from mixmhcpred_multiprocessor.parsing import (
    PREDICTION_COLUMNS,
    BinderThresholds,
    build_predictions_frame,
    merge_allele_frames,
    read_prediction_table,
    split_table_by_allele,
    write_raw_predictions,
)


BANNER = '\n'.join([
    '####################',
    '# Output from MixMHCpred (v3.0)',
    '# Alleles: A0201, B0702',
    '# Closest Allele (distance score): A0201 (0.0) -- B0702 (0.0)',
    '# Input file: chunk.txt',
    '# MixMHCpred is freely available for academic users.',
    '# ',
    '# To cite MixMHCpred3.0, please refer to:',
    '# Tadros et al., BioRxiv (2024).',
    '####################',
])


def _table_file(tmp_path, body: str, name='out.tsv'):
    path = tmp_path / name
    path.write_text(f"{BANNER}\n{body}")
    return path


@pytest.fixture
def two_allele_table(tmp_path):
    return _table_file(tmp_path, '\n'.join([
        'Peptide\tScore_bestAllele\tBestAllele\t%Rank_bestAllele'
        '\tScore_A0201\t%Rank_A0201\tScore_B0702\t%Rank_B0702',
        'AAAAAAAAA\t0.5\tA0201\t0.25\t0.5\t0.25\t-1.2\t12.5',
        'CDEFGHIKL\t-0.1\tB0702\t1.75\t-2.0\t44.0\t-0.1\t1.75',
        'MNPQRSTVW\t-3.0\tA0201\t60.0\t-3.0\t60.0\t-4.0\t80.0',
    ]) + '\n')


def test_the_banner_is_stripped_and_the_types_are_read(two_allele_table):
    table = read_prediction_table(two_allele_table)

    assert table.height == 3
    assert table['Peptide'].dtype == pl.String
    assert table['Score_A0201'].dtype == pl.Float64
    assert table['%Rank_A0201'].dtype == pl.Float64
    assert not any(column.startswith('#') for column in table.columns)


def test_a_missing_file_is_reported(tmp_path):
    with pytest.raises(MixMHCpredRunError, match='wrote no output'):
        read_prediction_table(tmp_path / 'nothing.tsv')


def test_a_table_without_a_peptide_column_is_reported(tmp_path):
    path = _table_file(tmp_path, 'Something\tElse\n1\t2\n')
    with pytest.raises(MixMHCpredRunError, match="no 'Peptide' column"):
        read_prediction_table(path)


def test_each_allele_is_taken_out_by_its_own_columns(two_allele_table):
    split = split_table_by_allele(read_prediction_table(two_allele_table), ['A0201', 'B0702'])

    assert set(split) == {'A0201', 'B0702'}
    # MixMHCpred's own column names are kept, so one representation serves both
    # the raw output and the parquet.
    assert split['A0201'].columns == ['Peptide', 'Score_A0201', '%Rank_A0201']
    assert split['A0201']['%Rank_A0201'].to_list() == [0.25, 44.0, 60.0]
    assert split['B0702']['%Rank_B0702'].to_list() == [12.5, 1.75, 80.0]


def test_the_best_allele_columns_are_read_to_be_ignored(tmp_path):
    # They describe whichever allele of the batch scored best, which is a
    # chunking decision rather than a fact about the peptide. Present in the
    # table, absent from everything downstream.
    path = _table_file(tmp_path, '\n'.join([
        'Peptide\tScore_bestAllele\tBestAllele\t%Rank_bestAllele'
        '\tScore_A0201\t%Rank_A0201',
        'AAAAAAAAA\t0.5\tA0201\t0.25\t0.5\t0.25',
    ]) + '\n')
    table = read_prediction_table(path)

    assert 'BestAllele' in table.columns
    assert 'BestAllele' not in split_table_by_allele(table, ['A0201'])['A0201'].columns


def test_an_allele_with_no_columns_is_a_failure(two_allele_table):
    with pytest.raises(MixMHCpredRunError, match='no predictions for C0701'):
        split_table_by_allele(read_prediction_table(two_allele_table), ['A0201', 'C0701'])


def test_an_allele_nobody_asked_for_is_a_failure(two_allele_table):
    # The table cannot then be trusted to be the one these output paths are
    # about, so it is a failure rather than something to drop.
    with pytest.raises(MixMHCpredRunError, match='not asked for'):
        split_table_by_allele(read_prediction_table(two_allele_table), ['A0201'])


def test_chunks_merge_back_in_order(two_allele_table):
    split = split_table_by_allele(read_prediction_table(two_allele_table), ['A0201', 'B0702'])
    first, second = split['A0201'][:2], split['A0201'][2:]
    merged = merge_allele_frames([first, second])

    assert merged['Peptide'].to_list() == ['AAAAAAAAA', 'CDEFGHIKL', 'MNPQRSTVW']


def test_merging_nothing_is_a_failure():
    with pytest.raises(MixMHCpredRunError, match='No MixMHCpred predictions'):
        merge_allele_frames([])


def test_the_parquet_frame_is_renamed_and_classified(two_allele_table):
    split = split_table_by_allele(read_prediction_table(two_allele_table), ['A0201', 'B0702'])
    frame = build_predictions_frame(split['A0201'], 'A0201', 'hla_a_02_01')

    assert frame.columns == list(PREDICTION_COLUMNS)
    assert frame['allele_slug'].unique().to_list() == ['hla_a_02_01']
    assert frame['peptide_sequence'].to_list() == ['AAAAAAAAA', 'CDEFGHIKL', 'MNPQRSTVW']
    # A0201's own ranks are 0.25, 44.0 and 60.0 - not the best-allele ranks in
    # the next column along, which is the mistake this asserts against. 0.25 is
    # SB; the other two are neither, and get a null rather than a sentinel,
    # matching netMHCpan's absent marker.
    assert frame['rank_mix'].to_list() == [0.25, 44.0, 60.0]
    assert frame['bind_level'].to_list() == ['SB', None, None]

    # B0702's 1.75 is the weak binder in this table.
    weak = build_predictions_frame(split['B0702'], 'B0702', 'hla_b_07_02')
    assert weak['bind_level'].to_list() == [None, 'WB', None]


def test_the_thresholds_can_be_changed(two_allele_table):
    split = split_table_by_allele(read_prediction_table(two_allele_table), ['A0201', 'B0702'])
    frame = build_predictions_frame(
        split['A0201'], 'A0201', 'hla_a_02_01', BinderThresholds(strong=50.0, weak=70.0),
    )
    assert frame['bind_level'].to_list() == ['SB', 'SB', 'WB']


@pytest.mark.parametrize('strong, weak', [(5.0, 1.0), (0, 2.0), (0.5, -1)])
def test_unusable_thresholds_are_refused(strong, weak):
    with pytest.raises(MixMHCpredRunError):
        BinderThresholds(strong=strong, weak=weak)


def test_the_thresholds_describe_themselves():
    assert BinderThresholds().description == 'SB at %Rank <= 0.5, WB at %Rank <= 2'


def test_raw_output_is_mixmhcpreds_own_columns(two_allele_table, tmp_path):
    split = split_table_by_allele(read_prediction_table(two_allele_table), ['A0201', 'B0702'])
    write_raw_predictions(split['B0702'], tmp_path / 'raw.tsv')

    written = pl.read_csv(tmp_path / 'raw.tsv', separator='\t')
    assert written.columns == ['Peptide', 'Score_B0702', '%Rank_B0702']
    assert written.height == 3
