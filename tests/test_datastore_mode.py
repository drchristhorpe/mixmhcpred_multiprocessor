"""
Reading the shared datastore's peptide register.

The source's job is small - find a hundred shards and read one - but the two
checks in `read_peptides` are the only place a datastore pointed at the wrong
root, or a shard that does not hold what its path claims, becomes visible.
Predictions filed under a residue they do not belong to is the failure these
prevent, and nothing downstream would ever flag it.
"""

import polars as pl
import pytest

from mixmhcpred_multiprocessor.errors import PeptideInputError
from mixmhcpred_multiprocessor.modes import get_mode, get_preparer, resolve_source
from mixmhcpred_multiprocessor.modes.base import PeptideFile


@pytest.fixture
def source():
    return resolve_source('datastore')


def test_the_mode_is_registered_with_a_datastore_source():
    mode = get_mode('datastore')
    assert mode.name == 'datastore'
    assert 'datastore' in mode.sources


def test_the_mode_has_no_preparer_and_says_so():
    # The register is built by proteome_preprocessor. A predictor that could
    # rebuild it would be a predictor that could rebuild it differently.
    from mixmhcpred_multiprocessor.errors import PreparationNotSupportedError

    with pytest.raises(PreparationNotSupportedError, match='datastore'):
        get_preparer('datastore')


def test_every_shard_is_found_with_its_residue_as_the_dataset(source, datastore_root):
    found = source.discover(datastore_root, None)

    assert len(found) == 4
    assert {(each.length, each.dataset) for each in found} == {
        (9, 'A'), (9, 'W'), (10, 'A'), (10, 'W'),
    }


def test_the_shards_are_ordered_by_length_then_residue(source, datastore_root):
    found = source.discover(datastore_root, None)

    assert [(each.length, each.dataset) for each in found] == [
        (9, 'A'), (9, 'W'), (10, 'A'), (10, 'W'),
    ]


def test_a_length_can_be_asked_for(source, datastore_root):
    found = source.discover(datastore_root, (9,))

    assert {each.length for each in found} == {9}


def test_a_missing_length_is_an_error_not_a_silent_skip(source, datastore_root):
    # A run that quietly predicts four of the five lengths asked for is worse
    # than one that stops.
    with pytest.raises(PeptideInputError, match='11'):
        source.discover(datastore_root, (9, 11))


def test_a_datastore_with_no_register_says_which_folder_is_missing(source, tmp_path):
    (tmp_path / 'processed_data').mkdir()

    with pytest.raises(PeptideInputError, match='peptides'):
        source.discover(tmp_path, None)


def test_a_shard_reads_back_sorted_and_in_file_order(source, datastore_root):
    peptide_file = next(
        each for each in source.discover(datastore_root, (9,)) if each.dataset == 'W'
    )
    peptides = source.read_peptides(peptide_file, 'peptide_sequence')

    assert peptides == sorted(peptides)
    assert all(len(peptide) == 9 for peptide in peptides)
    assert all(peptide.startswith('W') for peptide in peptides)


def test_a_missing_peptide_column_lists_what_is_there(source, datastore_root):
    peptide_file = source.discover(datastore_root, (9,))[0]

    with pytest.raises(PeptideInputError, match='peptide_sequence'):
        source.read_peptides(peptide_file, 'sequence')


def test_a_shard_holding_the_wrong_length_is_refused(source, tmp_path):
    shard = tmp_path / 'processed_data' / 'peptides' / '9' / 'a.parquet'
    shard.parent.mkdir(parents=True)
    pl.DataFrame({'peptide_sequence': ['AAAAAAAAAA']}).write_parquet(shard)

    with pytest.raises(PeptideInputError, match='length 10'):
        source.read_peptides(
            PeptideFile(length=9, path=shard, dataset='A'), 'peptide_sequence',
        )


def test_a_shard_holding_the_wrong_residue_is_refused(source, tmp_path):
    # The other half of the shard key, and the one whose failure is invisible
    # downstream: these peptides would be scored correctly and filed wrongly.
    shard = tmp_path / 'processed_data' / 'peptides' / '9' / 'a.parquet'
    shard.parent.mkdir(parents=True)
    pl.DataFrame({'peptide_sequence': ['AAAAAAAAA', 'WAAAAAAAA']}).write_parquet(shard)

    with pytest.raises(PeptideInputError, match='starting with'):
        source.read_peptides(
            PeptideFile(length=9, path=shard, dataset='A'), 'peptide_sequence',
        )


def test_an_empty_shard_is_refused(source, tmp_path):
    shard = tmp_path / 'processed_data' / 'peptides' / '9' / 'a.parquet'
    shard.parent.mkdir(parents=True)
    pl.DataFrame({'peptide_sequence': []}, schema={'peptide_sequence': pl.String}).write_parquet(
        shard
    )

    with pytest.raises(PeptideInputError, match='no peptides'):
        source.read_peptides(
            PeptideFile(length=9, path=shard, dataset='A'), 'peptide_sequence',
        )
