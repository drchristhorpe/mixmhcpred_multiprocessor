"""
Where predictions are written.

The destinations are the only part of the package that builds a path or touches
the filesystem, so these tests are about the layout contract on both sides: that
the folder tree is what netmhcpan_multiprocessor's reader expects, and that the
datastore tree is what `peptide_datastore` says it is - asked of the contract in
the test as well as in the code, so that a change to the layout fails here
rather than silently relocating a hundred million rows.
"""

from pathlib import Path

import polars as pl
import pytest

from mixmhcpred_multiprocessor.alleles import ResolvedAllele
from mixmhcpred_multiprocessor.destinations import (
    STRONG_BINDER_CATEGORY,
    WEAK_BINDER_CATEGORY,
    DatastoreDestination,
    FolderDestination,
    assemble_allele,
    binder_file,
    clear_staging,
    delivered_files,
    raw_file,
    staging_root,
)
from mixmhcpred_multiprocessor.errors import ConfigError
from mixmhcpred_multiprocessor.modes.base import PeptideFile


@pytest.fixture
def allele():
    return ResolvedAllele(
        number='HLA-A*02:01', mixmhcpred_name='A0201', slug='hla_a_02_01', trained=True,
    )


@pytest.fixture
def peptide_file(tmp_path):
    # The datastore names a register shard for its first residue, which is what
    # carries the residue through to the output path.
    return PeptideFile(length=9, path=tmp_path / 'w.parquet', dataset='W')


@pytest.fixture
def predictions():
    # One of each binding class, so that a destination splitting on bind_level
    # has something in every bucket and an empty bucket cannot pass for success.
    return pl.DataFrame({
        'allele_slug': ['hla_a_02_01'] * 3,
        # Deliberately not in sorted order: the datastore has to sort, and a
        # pre-sorted fixture would not notice if it stopped.
        'peptide_sequence': ['WYYYYYYYY', 'WAAAAAAAA', 'WMMMMMMMM'],
        'score_mix': [0.9, 0.5, -0.4],
        'rank_mix': [0.1, 1.5, 40.0],
        'bind_level': ['SB', 'WB', None],
    })


@pytest.fixture
def store(datastore_root):
    from peptide_datastore import Datastore

    return Datastore(datastore_root)


class TestFolderDestination:
    """The package's own layout, unchanged by the destination refactor."""

    def test_the_path_is_allele_then_length_then_dataset(self, tmp_path, peptide_file, allele):
        destination = FolderDestination(output_folder=tmp_path / 'predictions')
        targets = destination.targets(peptide_file, allele)

        assert targets.primary == (
            tmp_path / 'predictions' / 'hla_a_02_01' / '9mers' / 'W.parquet'
        )
        assert targets.raw is None
        assert targets.outputs == (targets.primary,)

    def test_the_raw_table_is_an_extra_output_when_asked_for(self, tmp_path, peptide_file, allele):
        destination = FolderDestination(
            output_folder=tmp_path / 'predictions', raw_output_folder=tmp_path / 'raw',
        )
        targets = destination.targets(peptide_file, allele)

        assert targets.raw is not None
        assert targets.raw.suffix == '.tsv'
        assert set(targets.outputs) == {targets.primary, targets.raw}

    def test_completeness_ignores_the_raw_table(self, tmp_path, peptide_file, allele):
        # A run done once without the raw table is not worth repeating just to
        # produce one, so the parquet alone decides.
        destination = FolderDestination(
            output_folder=tmp_path / 'predictions', raw_output_folder=tmp_path / 'raw',
        )
        targets = destination.targets(peptide_file, allele)
        targets.primary.parent.mkdir(parents=True)
        targets.primary.touch()

        assert destination.is_complete(targets) is True


class TestDatastoreDestination:
    """The shared layout, which `peptide_datastore` owns."""

    def test_the_paths_come_from_the_contract(self, store, peptide_file, allele):
        destination = DatastoreDestination(store=store)
        targets = destination.targets(peptide_file, allele)

        # The staging path, not the delivered one: this destination writes the
        # shards that assembly then concatenates. Asked of the contract here
        # too, so that if the layout moves this comparison moves with it and the
        # test keeps meaning what it meant.
        assert targets.primary == store.staging_predictions(
            'mixmhcpred3.0', 'hla_a_02_01', STRONG_BINDER_CATEGORY, 9, 'W',
        )
        assert targets.outputs[1] == store.staging_predictions(
            'mixmhcpred3.0', 'hla_a_02_01', WEAK_BINDER_CATEGORY, 9, 'W',
        )

    def test_a_shard_is_never_written_to_a_delivered_path(self, store, peptide_file, allele):
        # The failure this guards against is quiet and total: every shard of an
        # allele would go to the same delivered file, each overwriting the last,
        # leaving a plausible parquet holding one residue of one length.
        destination = DatastoreDestination(store=store)
        targets = destination.targets(peptide_file, allele)

        delivered = {
            store.predictions('mixmhcpred3.0', 'hla_a_02_01', STRONG_BINDER_CATEGORY),
            store.predictions('mixmhcpred3.0', 'hla_a_02_01', WEAK_BINDER_CATEGORY),
            store.raw_predictions('mixmhcpred3.0', 'hla_a_02_01', 9),
        }
        assert not set(targets.outputs) & delivered

    def test_the_length_is_a_path_segment(self, store, peptide_file, allele):
        # The whole point of the contract change: a 9mer shard must not be
        # findable under 10, or the anti-join against the register silently
        # spans every length.
        destination = DatastoreDestination(store=store)
        ninemers = destination.targets(peptide_file, allele).primary
        tenmers = destination.targets(
            PeptideFile(length=10, path=peptide_file.path, dataset='W'), allele,
        ).primary

        assert ninemers != tenmers
        assert ninemers.parent.name == '9'
        assert tenmers.parent.name == '10'

    def test_the_raw_shard_uses_the_contract_s_own_staging_path(
        self, store, peptide_file, allele,
    ):
        # Staging needs a raw shard per residue, where the delivered raw path
        # holds a whole allele and length. The contract names that place, so
        # this does not invent one.
        destination = DatastoreDestination(store=store)
        targets = destination.targets(peptide_file, allele)

        assert targets.raw == store.staging_raw('mixmhcpred3.0', 'hla_a_02_01', 9, 'W')
        # And is distinct from both binder shards rather than colliding.
        assert len(set(targets.outputs)) == 3

    def test_keep_raw_off_leaves_the_raw_shard_out(self, store, peptide_file, allele):
        destination = DatastoreDestination(store=store, keep_raw=False)
        targets = destination.targets(peptide_file, allele)

        assert targets.raw is None
        assert len(targets.outputs) == 2

    def test_the_binders_are_split_into_their_categories(
        self, store, peptide_file, allele, predictions,
    ):
        destination = DatastoreDestination(store=store)
        targets = destination.write(peptide_file, allele, predictions, predictions)

        strong = pl.read_parquet(targets.primary)
        weak = pl.read_parquet(targets.outputs[1])
        assert strong['peptide_sequence'].to_list() == ['WYYYYYYYY']
        assert weak['peptide_sequence'].to_list() == ['WAAAAAAAA']
        assert strong['category'].unique().to_list() == [STRONG_BINDER_CATEGORY]
        assert weak['category'].unique().to_list() == [WEAK_BINDER_CATEGORY]

    def test_the_raw_shard_keeps_every_score(
        self, store, peptide_file, allele, predictions,
    ):
        destination = DatastoreDestination(store=store)
        targets = destination.write(peptide_file, allele, predictions, predictions)

        raw = pl.read_parquet(targets.raw)
        assert raw.height == predictions.height
        # The non-binder is the one that only the raw shard has.
        assert 'WMMMMMMMM' in raw['peptide_sequence'].to_list()
        # bind_level is this package's rendering, not a datastore column: the
        # category segment already says which file a row is in.
        assert 'bind_level' not in raw.columns

    def test_every_shard_is_sorted_by_peptide(
        self, store, peptide_file, allele, predictions,
    ):
        # What makes the anti-join against the register a merge rather than a
        # hash build over hundreds of millions of rows.
        destination = DatastoreDestination(store=store)
        targets = destination.write(peptide_file, allele, predictions, predictions)

        for path in targets.outputs:
            frame = pl.read_parquet(path)
            if frame.height > 1:
                assert frame['peptide_sequence'].is_sorted()
        assert pl.read_parquet(targets.raw)['peptide_sequence'].is_sorted()

    def test_the_length_is_carried_as_a_column(
        self, store, peptide_file, allele, predictions,
    ):
        # So that the partitioning is recoverable from the data, and a
        # repartitioning never means re-predicting.
        destination = DatastoreDestination(store=store)
        targets = destination.write(peptide_file, allele, predictions, predictions)

        assert pl.read_parquet(targets.raw)['peptide_length'].unique().to_list() == [9]

    def test_an_empty_category_is_still_written(self, store, peptide_file, allele):
        # A shard with no strong binders is a real answer. If the file were
        # absent, a resumed run could not tell it from one never predicted.
        nothing_binds = pl.DataFrame({
            'allele_slug': ['hla_a_02_01'],
            'peptide_sequence': ['WMMMMMMMM'],
            'score_mix': [-0.4],
            'rank_mix': [40.0],
            'bind_level': [None],
        }, schema_overrides={'bind_level': pl.String})
        destination = DatastoreDestination(store=store)
        targets = destination.write(peptide_file, allele, nothing_binds, nothing_binds)

        assert targets.primary.exists()
        assert pl.read_parquet(targets.primary).height == 0
        assert destination.is_complete(targets) is True

    def test_incomplete_means_not_every_shard_is_there(
        self, store, peptide_file, allele, predictions,
    ):
        # A run interrupted between the strong and the weak binders must not
        # look finished, or the weak binders go missing for good.
        destination = DatastoreDestination(store=store)
        targets = destination.write(peptide_file, allele, predictions, predictions)
        assert destination.is_complete(targets) is True

        targets.outputs[1].unlink()
        assert destination.is_complete(targets) is False

    def test_the_datastore_slugger_is_used_not_this_package_s(self, store, peptide_file):
        # The two agree on ordinary alleles and disagree on expression
        # suffixes, where the datastore keeps the upper case letter. Writing
        # with the wrong one would land beside the right folder, not in it.
        from peptide_datastore import allele_slug

        null_allele = ResolvedAllele(
            number='HLA-A*24:02:01:02L', mixmhcpred_name='A2402', slug='hla_a_24_02_01_02l',
        )
        destination = DatastoreDestination(store=store)
        targets = destination.targets(peptide_file, null_allele)

        expected = allele_slug('HLA-A*24:02:01:02L')
        assert expected in str(targets.primary)
        assert targets.primary.parent.parent.name.startswith(expected)

    def test_a_contract_with_no_staging_path_is_refused(self, store, peptide_file):
        # Checked at construction, not at the first write: a run of this size
        # would otherwise predict for an hour before finding out it has nowhere
        # to put the results.
        class NoStaging:
            root = Path('/nowhere')

            def predictions(self, method, allele_slug, category):
                return Path('/nowhere')

        with pytest.raises(ConfigError, match='staging_predictions'):
            DatastoreDestination(store=NoStaging())

    def test_a_staging_path_without_a_length_segment_is_refused(self, store):
        # The earlier mistake, kept as a test: without a length segment one
        # shard would span every length.
        class NoLength:
            root = Path('/nowhere')

            def staging_predictions(self, method, allele_slug, category, first_residue):
                return Path('/nowhere')

        with pytest.raises(ConfigError, match='peptide_length'):
            DatastoreDestination(store=NoLength())


class TestAssembly:
    """
    Turning staged shards into the delivered per-allele files.

    The end-to-end tests in test_datastore_run cover the happy path. These
    cover the file naming, which is what a reader of the data depends on, and
    the refusal to assemble over a shard that was never staged - which is the
    one way this could produce a quietly short file.
    """

    def test_the_binder_file_is_named_for_the_allele_and_category(self, tmp_path):
        # Two underscores, because a slug already contains single ones:
        # `hla_a_01_01_sb` could be read as a slug in its own right.
        assert binder_file(tmp_path, 'mixmhcpred3.0', 'hla_a_01_01', 'sb') == (
            tmp_path / 'processed_data' / 'predictions' / 'mixmhcpred3.0'
            / 'hla_a_01_01__sb.parquet'
        )

    def test_the_raw_file_is_named_for_the_length(self, tmp_path):
        assert raw_file(tmp_path, 'mixmhcpred3.0', 'hla_a_01_01', 9) == (
            tmp_path / 'raw' / 'predictions' / 'mixmhcpred3.0'
            / 'hla_a_01_01' / '9mer.parquet'
        )

    def test_every_path_component_is_lower_case(self, tmp_path):
        # macOS is case-insensitive and Linux is not, so a datastore written on
        # one and read on the other would disagree about its own contents.
        paths = delivered_files(tmp_path, 'MixMHCpred3.0', 'HLA_A_01_01', (9,))
        for path in paths:
            relative = path.relative_to(tmp_path)
            assert str(relative) == str(relative).lower(), relative

    def test_a_complete_allele_is_two_binder_files_plus_one_raw_per_length(self, tmp_path):
        paths = delivered_files(tmp_path, 'mixmhcpred3.0', 'hla_a_01_01', (8, 9, 10, 11, 12))

        assert len(paths) == 2 + 5
        assert sum(1 for path in paths if path.name.endswith('mer.parquet')) == 5

    def test_keep_raw_off_expects_only_the_binder_files(self, tmp_path):
        paths = delivered_files(
            tmp_path, 'mixmhcpred3.0', 'hla_a_01_01', (8, 9), keep_raw=False,
        )

        assert [path.name for path in paths] == [
            'hla_a_01_01__sb.parquet', 'hla_a_01_01__wb.parquet',
        ]

    def test_the_staging_area_is_nested_exactly_once(self, store):
        # The bug this catches: the contract resolves staging itself, so
        # rooting a second Datastore at the staging directory nests it twice and
        # gives `tmp/m_shards/tmp/m_shards/...`. Both the destination that
        # writes shards and the assembly that reads them would agree on the
        # wrong path, so every other test here would still pass. Asserted
        # against the shape rather than against a helper for that reason.
        shard = store.staging_raw('mixmhcpred3.0', 'hla_a_02_01', 9, 'S')
        binder = store.staging_predictions('mixmhcpred3.0', 'hla_a_02_01', 'sb', 9, 'S')

        for path in (shard, binder):
            relative = path.relative_to(store.root)
            assert list(relative.parts).count('tmp') == 1, relative
            assert list(relative.parts).count('mixmhcpred3.0_shards') == 1, relative

    def test_a_shard_is_staged_under_the_datastore_not_a_second_root(
        self, store, peptide_file, allele,
    ):
        # The same bug, from the destination's side: it is given the datastore
        # itself, and the contract puts its shards under tmp/ without being
        # told to.
        destination = DatastoreDestination(store=store)
        targets = destination.targets(peptide_file, allele)

        for path in targets.outputs:
            relative = path.relative_to(store.root)
            assert relative.parts[0] == 'tmp', relative
            assert list(relative.parts).count('tmp') == 1, relative

    def test_the_staging_area_is_inside_the_datastore(self, tmp_path):
        # It has to be on the same filesystem as the files it is assembled
        # into: os.replace is only atomic within one, and a staging area on
        # another volume would quietly turn every write into a copy.
        staging = staging_root(tmp_path, 'mixmhcpred3.0')

        assert tmp_path in staging.parents
        assert 'tmp' in staging.parts

    def test_a_missing_staged_shard_is_refused_rather_than_skipped(self, datastore_root):
        # Assembling over a gap would write a delivered file short by one
        # residue, and a quietly short file is the one failure nothing
        # downstream could detect.
        from peptide_datastore import Datastore

        store = Datastore(datastore_root)

        with pytest.raises(FileNotFoundError, match='hla_a_02_01'):
            assemble_allele(
                store=store, method='mixmhcpred3.0',
                allele_slug='hla_a_02_01', lengths=(9,),
            )

    def test_clearing_staging_is_safe_when_there_is_none(self, tmp_path):
        # Called after a run that skipped every allele, so there may be nothing
        # to remove; that is not a failure.
        clear_staging(tmp_path, 'mixmhcpred3.0')

        assert not staging_root(tmp_path, 'mixmhcpred3.0').exists()
