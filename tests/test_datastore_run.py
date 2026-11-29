"""
Running the whole datastore, and knowing what is left to do.

Two things are worth testing here that one-shard-at-a-time prediction does not
cover. One is that the loop is complete: every shard the register holds gets
predicted, and every shard a complete allele should have ends up written, which
is the only way a ninety-seven million peptide run can be trusted to have
covered the register. The other is that it is resumable honestly - that "what is
left" is asked of the datastore and not remembered, so an interrupted run
finishes rather than starting again or, worse, reporting success over a gap.
"""

from pathlib import Path

import polars as pl
import pytest

from mixmhcpred_multiprocessor.datastore import (
    binder_file,
    datastore_status,
    load_settings,
    predict_datastore,
    raw_file,
    read_allele_file,
    staging_root,
)
from mixmhcpred_multiprocessor.errors import ConfigError


ALLELES = ('HLA-A*02:01', 'HLA-B*07:02')

# The stand-in predictor's rank is a function of the sum of a peptide's
# character codes, so for a fixture built from one rotating alphabet the ranks
# are clumped into a narrow band rather than spread over 0-100. At the real
# thresholds every binder file would be empty, and a test about what a binder
# file holds would pass on nothing at all. These thresholds are above that band,
# so everything is a strong binder: biologically meaningless, and right for a
# test about the layout. Where the split between the two categories matters, the
# test derives its thresholds from the data instead - see `_thirds`.
GENEROUS = {'strong_binder_rank': 30.0, 'weak_binder_rank': 60.0}


def _thirds(ranks) -> dict:
    # Thresholds that put roughly a third of these rows in each category,
    # whatever band the stand-in predictor's ranks happen to fall in. Derived
    # from the raw output, which is written before any threshold is applied and
    # so is the same whatever thresholds a run used.
    return {
        'strong_binder_rank': float(ranks.quantile(1 / 3)),
        'weak_binder_rank': float(ranks.quantile(2 / 3)),
    }


@pytest.fixture
def run(fake_install, predictor_python, datastore_root):
    """A predict_datastore call already pointed at the fake install."""
    def go(**settings):
        return predict_datastore(
            datastore_root,
            settings.pop('alleles', ALLELES),
            mixmhcpred_path=fake_install,
            python_path=predictor_python,
            **settings,
        )
    return go


class TestReadAlleleFile:
    """How a run gets its thirty-two alleles."""

    def test_a_csv_with_a_header_is_read(self, tmp_path):
        path = tmp_path / 'alleles.csv'
        path.write_text('allele\nHLA-A*02:01\nHLA-B*07:02\n')

        assert read_allele_file(path) == ['HLA-A*02:01', 'HLA-B*07:02']

    def test_a_bare_list_is_read(self, tmp_path):
        path = tmp_path / 'alleles.txt'
        path.write_text('HLA-A*02:01\nHLA-B*07:02\n')

        assert read_allele_file(path) == ['HLA-A*02:01', 'HLA-B*07:02']

    def test_blanks_and_comments_are_dropped(self, tmp_path):
        path = tmp_path / 'alleles.txt'
        path.write_text('# the panel\nHLA-A*02:01\n\n  \nHLA-B*07:02\n')

        assert read_allele_file(path) == ['HLA-A*02:01', 'HLA-B*07:02']

    def test_extra_columns_are_ignored(self, tmp_path):
        path = tmp_path / 'alleles.csv'
        path.write_text('allele,frequency\nHLA-A*02:01,0.25\n')

        assert read_allele_file(path) == ['HLA-A*02:01']

    def test_a_duplicate_allele_is_dropped(self, tmp_path):
        # Predicting it twice would write the second result over the first:
        # waste rather than error, but waste worth removing at this scale.
        path = tmp_path / 'alleles.txt'
        path.write_text('HLA-A*02:01\nHLA-B*07:02\nHLA-A*02:01\n')

        assert read_allele_file(path) == ['HLA-A*02:01', 'HLA-B*07:02']

    def test_a_missing_file_is_a_config_error(self, tmp_path):
        with pytest.raises(ConfigError, match='No allele file'):
            read_allele_file(tmp_path / 'absent.csv')

    def test_a_header_with_no_alleles_is_an_error(self, tmp_path):
        path = tmp_path / 'alleles.csv'
        path.write_text('allele\n')

        with pytest.raises(ConfigError, match='no alleles'):
            read_allele_file(path)


class TestLoadSettings:
    """The two config files, and which one wins."""

    def test_the_local_file_overrides_the_shared_one_key_by_key(self, tmp_path):
        (tmp_path / 'config.json').write_text(
            '{"datastore_root": "../new_datastore", "method": "mixmhcpred3.0"}'
        )
        (tmp_path / 'local_config.json').write_text('{"datastore_root": "/Volumes/scratch"}')

        settings = load_settings(tmp_path)
        assert settings['datastore_root'] == '/Volumes/scratch'
        # The key the local file did not mention survives.
        assert settings['method'] == 'mixmhcpred3.0'

    def test_no_config_files_is_not_an_error(self, tmp_path):
        # Both are optional: every setting has a default or a command line flag.
        assert load_settings(tmp_path) == {}


class TestDatastoreStatus:
    """What is there, asked of the filesystem rather than remembered."""

    def test_an_empty_datastore_is_nothing_of_everything(self, datastore_root):
        status = datastore_status(datastore_root, ALLELES, lengths=(9, 10))

        # Per allele: one binder file per category, plus one raw file per length.
        assert status.expected == 2 * (2 + 2)
        assert status.present == 0
        assert status.complete is False
        assert status.fraction == 0.0

    def test_keep_raw_off_expects_only_the_binder_files(self, datastore_root):
        with_raw = datastore_status(datastore_root, ALLELES, lengths=(9, 10))
        without = datastore_status(datastore_root, ALLELES, lengths=(9, 10), keep_raw=False)

        assert without.expected < with_raw.expected
        assert without.expected == 2 * 2

    def test_a_finished_run_reports_complete(self, run, datastore_root):
        run(lengths=(9, 10))
        status = datastore_status(datastore_root, ALLELES, lengths=(9, 10))

        assert status.missing == []
        assert status.complete is True
        assert status.present == status.expected == 2 * (2 + 2)

    def test_the_missing_paths_are_the_ones_not_written(self, run, datastore_root):
        # One allele of the two, so the other's files are the missing ones.
        run(alleles=('HLA-A*02:01',), lengths=(9,))
        status = datastore_status(datastore_root, ALLELES, lengths=(9,))

        assert all(not path.exists() for path in status.missing)
        assert status.present == 3  # one allele: sb + wb + one length of raw
        assert all('hla_b_07_02' in str(path) for path in status.missing)


class TestPredictDatastore:
    """The loop over the register."""

    def test_every_shard_of_every_length_is_predicted(self, run):
        result = run(lengths=(9, 10))

        assert len(result.shards) == 4
        assert {(shard.length, shard.residue) for shard in result.shards} == {
            (9, 'A'), (9, 'W'), (10, 'A'), (10, 'W'),
        }
        assert result.succeeded
        assert result.failures == []
        # Every shard did work, so none was silently skipped as already there.
        assert all(shard.score_count > 0 for shard in result.shards)

    def test_a_length_and_a_residue_can_be_narrowed(self, run):
        result = run(lengths=(9,), residues=('W',))

        assert [(shard.length, shard.residue) for shard in result.shards] == [(9, 'W')]

    def test_an_unknown_residue_is_refused(self, run):
        with pytest.raises(ConfigError, match='no shard for residue'):
            run(lengths=(9,), residues=('B',))

    def test_the_raw_file_covers_every_residue_of_its_length(self, run, datastore_root):
        from peptide_datastore import Datastore

        run(lengths=(9,))
        store = Datastore(datastore_root)
        register = pl.concat([
            pl.read_parquet(store.peptides(9, residue)) for residue in ('A', 'W')
        ])
        raw = pl.read_parquet(raw_file(datastore_root, 'mixmhcpred3.0', 'hla_a_02_01', 9))

        # Assembled from both residue shards, not just one.
        assert raw.height == register.height
        assert set(raw['peptide_sequence'].str.slice(0, 1)) == {'A', 'W'}
        # Not merely the same count: the same peptides. A file that lost one and
        # gained a duplicate would pass a count check.
        assert raw['peptide_sequence'].to_list() == sorted(
            register['peptide_sequence'].to_list()
        )

    def test_the_raw_file_is_sorted_by_peptide(self, run, datastore_root):
        # Free, because every peptide in the A shard sorts before every peptide
        # in the W shard, so concatenating in residue order is already sorted.
        run(lengths=(9,))
        raw = pl.read_parquet(raw_file(datastore_root, 'mixmhcpred3.0', 'hla_a_02_01', 9))

        assert raw['peptide_sequence'].is_sorted()

    def test_one_raw_file_per_length(self, run, datastore_root):
        run(lengths=(9, 10))

        for length in (9, 10):
            path = raw_file(datastore_root, 'mixmhcpred3.0', 'hla_a_02_01', length)
            assert path.name == f"{length}mer.parquet"
            assert pl.read_parquet(path)['peptide_length'].unique().to_list() == [length]

    def test_the_binder_file_covers_every_length_and_residue(self, run, datastore_root):
        run(lengths=(9, 10), **GENEROUS)
        strong = pl.read_parquet(
            binder_file(datastore_root, 'mixmhcpred3.0', 'hla_a_02_01', 'sb')
        )

        # One file for the whole allele, so both lengths and both residues.
        assert set(strong['peptide_length']) == {9, 10}
        assert set(strong['peptide_sequence'].str.slice(0, 1)) == {'A', 'W'}
        assert strong['category'].unique().to_list() == ['sb']

    def test_the_binder_file_is_sorted_by_length_then_peptide(self, run, datastore_root):
        # Across lengths a peptide sort is not free, so it is done explicitly.
        run(lengths=(9, 10), **GENEROUS)
        strong = pl.read_parquet(
            binder_file(datastore_root, 'mixmhcpred3.0', 'hla_a_02_01', 'sb')
        )

        assert strong.height > 1
        assert strong.sort('peptide_length', 'peptide_sequence').equals(strong)

    def test_the_binders_are_exactly_the_thresholded_subsets_of_raw(self, run, datastore_root):
        # First pass to get the raw scores, which are written before any
        # threshold is applied; then thresholds chosen from them, so that both
        # categories genuinely have rows to be right or wrong about.
        run(lengths=(9,))
        raw_path = raw_file(datastore_root, 'mixmhcpred3.0', 'hla_a_02_01', 9)
        thresholds = _thirds(pl.read_parquet(raw_path)['rank_mix'])
        run(lengths=(9,), overwrite=True, **thresholds)

        raw = pl.read_parquet(raw_path)
        strong = pl.read_parquet(
            binder_file(datastore_root, 'mixmhcpred3.0', 'hla_a_02_01', 'sb')
        )
        weak = pl.read_parquet(
            binder_file(datastore_root, 'mixmhcpred3.0', 'hla_a_02_01', 'wb')
        )

        strong_cutoff = thresholds['strong_binder_rank']
        weak_cutoff = thresholds['weak_binder_rank']
        expected_strong = raw.filter(pl.col('rank_mix') <= strong_cutoff)
        expected_weak = raw.filter(
            (pl.col('rank_mix') > strong_cutoff) & (pl.col('rank_mix') <= weak_cutoff)
        )

        assert strong.height == expected_strong.height > 0
        assert weak.height == expected_weak.height > 0
        assert sorted(strong['peptide_sequence']) == sorted(expected_strong['peptide_sequence'])
        assert sorted(weak['peptide_sequence']) == sorted(expected_weak['peptide_sequence'])
        # A peptide is in one category or the other, never both.
        assert not set(strong['peptide_sequence']) & set(weak['peptide_sequence'])
        # And the non-binders are in neither, but still in raw.
        assert raw.height > strong.height + weak.height

    def test_the_staging_area_is_removed_once_assembled(self, run, datastore_root):
        run(lengths=(9,))

        assert not staging_root(datastore_root, 'mixmhcpred3.0').exists()

    def test_the_staging_area_can_be_kept(self, run, datastore_root):
        # Keeping it makes a later run over a grown register cheaper, since only
        # the new shards need predicting.
        run(lengths=(9,), keep_staging=True)

        assert staging_root(datastore_root, 'mixmhcpred3.0').is_dir()

    def test_a_second_run_skips_what_is_already_there(self, run):
        first = run(lengths=(9,))
        second = run(lengths=(9,))

        assert first.score_count > 0
        # Nothing re-predicted, and reported as skipped rather than as zero work.
        assert second.score_count == 0
        assert second.shards == []
        assert set(second.skipped_alleles) == set(ALLELES)

    def test_overwrite_predicts_it_again(self, run):
        run(lengths=(9,))
        again = run(lengths=(9,), overwrite=True)

        assert again.score_count > 0
        assert again.skipped_alleles == ()

    def test_an_allele_missing_a_delivered_file_is_redone(self, run, datastore_root):
        run(lengths=(9,))
        # Exactly the state an interruption between the two categories leaves.
        weak = binder_file(datastore_root, 'mixmhcpred3.0', 'hla_a_02_01', 'wb')
        weak.unlink()

        resumed = run(lengths=(9,))

        assert weak.exists()
        # Only the incomplete allele was predicted again; the other was skipped
        # without starting MixMHCpred for it at all.
        assert resumed.score_count > 0
        assert resumed.skipped_alleles == ('HLA-B*07:02',)

    def test_the_summary_frame_has_a_row_per_shard_per_allele(self, run):
        result = run(lengths=(9,))
        frame = result.frame()

        # Two residues by two alleles.
        assert frame.height == 4
        assert set(frame['first_residue'].unique()) == {'A', 'W'}
        assert frame['method'].unique().to_list() == ['mixmhcpred3.0']

    def test_the_shard_callback_sees_each_shard_as_it_finishes(self, run):
        seen = []
        run(lengths=(9,), on_shard=seen.append)

        assert [shard.residue for shard in seen] == ['A', 'W']

    def test_a_method_name_puts_the_predictions_somewhere_else(self, run, datastore_root):
        run(lengths=(9,), method='mixmhcpred9.9')
        predictions = datastore_root / 'processed_data' / 'predictions'

        assert (predictions / 'mixmhcpred9.9').is_dir()
        assert not (predictions / 'mixmhcpred3.0').exists()

    def test_the_delivered_file_names_are_the_asked_for_shape(self, run, datastore_root):
        # The layout the data's reader asked for, asserted literally rather
        # than through the helpers, so a change to the helpers cannot quietly
        # redefine what this test is checking.
        run(lengths=(9, 10), alleles=('HLA-A*01:01',))

        assert (
            datastore_root / 'processed_data' / 'predictions' / 'mixmhcpred3.0'
            / 'hla_a_01_01__sb.parquet'
        ).is_file()
        assert (
            datastore_root / 'processed_data' / 'predictions' / 'mixmhcpred3.0'
            / 'hla_a_01_01__wb.parquet'
        ).is_file()
        assert (
            datastore_root / 'raw' / 'predictions' / 'mixmhcpred3.0'
            / 'hla_a_01_01' / '9mer.parquet'
        ).is_file()
        # And no leftover shard directories beside them.
        processed = datastore_root / 'processed_data' / 'predictions' / 'mixmhcpred3.0'
        assert [path.name for path in sorted(processed.iterdir())] == [
            'hla_a_01_01__sb.parquet', 'hla_a_01_01__wb.parquet',
        ]

    def test_keep_raw_off_writes_only_the_binders(self, run, datastore_root):
        run(lengths=(9,), keep_raw=False)

        assert not raw_file(datastore_root, 'mixmhcpred3.0', 'hla_a_02_01', 9).exists()
        assert binder_file(datastore_root, 'mixmhcpred3.0', 'hla_a_02_01', 'sb').is_file()

    def test_alleles_can_be_given_as_a_file(self, run, tmp_path):
        path = tmp_path / 'panel.csv'
        path.write_text('allele\nHLA-A*02:01\n')
        result = run(alleles=path, lengths=(9,), residues=('W',))

        assert result.alleles == ('HLA-A*02:01',)


class TestWhereTheChunksGo:
    """
    A datastore run's intermediate chunks belong on the datastore's volume.

    The register is on whichever disk was big enough for it, and MixMHCpred's
    tables are two columns per allele - gigabytes per shard at a hundred-odd
    alleles. Writing those to $TMPDIR puts the churn on the boot disk instead.
    """

    def test_nothing_is_left_in_the_system_temp_folder(
        self, run, datastore_root, monkeypatch, tmp_path,
    ):
        sentinel = tmp_path / 'system_temp'
        sentinel.mkdir()
        monkeypatch.setenv('TMPDIR', str(sentinel))

        run(lengths=(9,))

        assert list(sentinel.iterdir()) == []

    def test_the_chunks_go_under_the_datastore_tmp(
        self, run, datastore_root, monkeypatch,
    ):
        # Under `tmp/` rather than at the datastore root, because the layout
        # there belongs to peptide_datastore and a chunk folder beside `raw/`
        # would read as part of it.
        # Reached through sys.modules: the package's __init__ rebinds the name
        # `predict` to the function, so the module is not an attribute of it.
        import sys
        predict_module = sys.modules['mixmhcpred_multiprocessor.predict']
        seen = []
        real = predict_module.tempfile.TemporaryDirectory

        def spy(*args, **kwargs):
            seen.append(kwargs.get('dir'))
            return real(*args, **kwargs)

        monkeypatch.setattr(predict_module.tempfile, 'TemporaryDirectory', spy)
        run(lengths=(9,))

        assert seen, "no chunk folder was made"
        assert all(Path(where) == datastore_root / 'tmp' for where in seen), seen
