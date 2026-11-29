"""
Configuration.

The job of this layer is to turn a mistake into an error in the first second of
a run rather than after the first long prediction, so most of these tests are
about what gets refused and how clearly.
"""

import json

import pytest

from mixmhcpred_multiprocessor.config import (
    PredictionConfig,
    PrepareConfig,
    normalise_config_keys,
    read_config_file,
)
from mixmhcpred_multiprocessor.errors import ConfigError


@pytest.fixture
def base(fake_install, predictor_python, peptide_set, tmp_path):
    return dict(
        input_folder=peptide_set,
        output_folder=tmp_path / 'predictions',
        mixmhcpred_path=fake_install,
        python_path=predictor_python,
        alleles=['HLA-A*02:01'],
    )


def test_a_config_resolves_its_install_and_workers(base):
    config = PredictionConfig.from_dict(base)

    assert config.install.version == '3.0'
    assert isinstance(config.workers, int) and config.workers >= 1
    assert config.chunk_size == 0
    assert config.alleles_per_process == 0
    assert config.qos is None


def test_singular_aliases_are_accepted(base):
    config = PredictionConfig.from_dict({
        **{key: value for key, value in base.items() if key != 'alleles'},
        'allele': 'HLA-A*02:01',
        'length': 9,
    })
    assert config.alleles == ('HLA-A*02:01',)
    assert config.lengths == (9,)


def test_an_alias_beside_its_own_field_is_refused(base):
    # Whichever won would be down to dictionary order, so neither does.
    with pytest.raises(ConfigError, match='give one or the other'):
        PredictionConfig.from_dict({**base, 'allele': 'HLA-B*07:02'})


def test_an_unknown_key_lists_the_valid_ones(base):
    with pytest.raises(ConfigError, match='Valid keys'):
        PredictionConfig.from_dict({**base, 'treshold': 2.0})


@pytest.mark.parametrize('lengths', [7, 15, [9, 15], '7'])
def test_a_length_mixmhcpred_cannot_score_is_refused(base, lengths):
    # MixMHCpred reports a length it cannot handle by printing and exiting 0,
    # after the chunks have been written. Catching it here is the point.
    with pytest.raises(ConfigError, match='8 to 14'):
        PredictionConfig.from_dict({**base, 'lengths': lengths})


def test_a_length_given_as_a_string_is_read_as_a_number(base):
    # Not character by character: '11' must not become the single length 1.
    assert PredictionConfig.from_dict({**base, 'lengths': '11'}).lengths == (11,)


def test_lengths_unset_means_every_length_found(base):
    assert PredictionConfig.from_dict(base).lengths is None


@pytest.mark.parametrize('settings, message', [
    ({'alleles': []}, 'At least one allele'),
    ({'chunk_size': -1}, 'cannot be negative'),
    ({'alleles_per_process': -1}, 'cannot be negative'),
    ({'workers': 0}, 'workers must be'),
    ({'input_folder': '/no/such/folder'}, 'No input folder'),
    ({'strong_binder_rank': 5.0, 'weak_binder_rank': 1.0}, 'strong binder rank'),
    ({'strong_binder_rank': 0}, 'above zero'),
    ({'qos': 'userInitiated'}, "workers='performance'"),
    ({'mode': 'immunopeptidome'}, 'Unknown mode'),
])
def test_unusable_settings_are_refused(base, settings, message):
    with pytest.raises(ConfigError, match=message):
        PredictionConfig.from_dict({**base, **settings})


def test_workers_accepts_a_kind_of_core(base):
    from mixmhcpred_multiprocessor.cores import core_counts

    config = PredictionConfig.from_dict({**base, 'workers': 'performance'})
    assert config.workers == core_counts()['performance']


def test_a_toml_config_file_is_read_with_sections(tmp_path, base):
    config_file = tmp_path / 'run.toml'
    config_file.write_text(
        f'alleles = ["HLA-A*02:01", "HLA-B*07:02"]\n'
        f'mixmhcpred_path = "{base["mixmhcpred_path"]}"\n'
        f'python_path = "{base["python_path"]}"\n'
        f'\n[predict]\n'
        f'input_folder = "{base["input_folder"]}"\n'
        f'output_folder = "{base["output_folder"]}"\n'
        f'workers = 2\n'
        f'\n[prepare]\n'
        f'input_path = "{config_file}"\n'
    )
    config = PredictionConfig.from_file(config_file, 'predict')

    assert config.alleles == ('HLA-A*02:01', 'HLA-B*07:02')
    assert config.workers == 2
    # The other command's table is dropped, which is what lets one file hold
    # settings for a whole pipeline.
    assert not hasattr(config, 'input_path')


def test_a_json_config_file_is_read(tmp_path, base):
    config_file = tmp_path / 'run.json'
    config_file.write_text(json.dumps({
        key: str(value) if not isinstance(value, list) else value
        for key, value in base.items()
    }))
    assert PredictionConfig.from_file(config_file).alleles == ('HLA-A*02:01',)


@pytest.mark.parametrize('name, message', [
    ('run.yaml', 'must be .toml or .json'),
    ('missing.toml', 'No config file'),
])
def test_an_unreadable_config_file_is_refused(tmp_path, name, message):
    path = tmp_path / name
    if name.endswith('.yaml'):
        path.write_text('alleles: [a]\n')
    with pytest.raises(ConfigError, match=message):
        read_config_file(path)


def test_normalising_rejects_keys_that_are_not_fields():
    with pytest.raises(ConfigError, match='Unknown config key'):
        normalise_config_keys({'nonsense': 1}, PredictionConfig)


def test_prepare_defaults_to_the_class_one_lengths(tmp_path):
    source = tmp_path / 'proteome.fasta'
    source.write_text('>one\nACDEFGHIKLMNPQRSTVWY\n')
    config = PrepareConfig.from_dict({
        'input_path': source, 'output_folder': tmp_path / 'peptides',
    })
    assert config.lengths == (8, 9, 10, 11, 12)
    # The dataset name travels through prediction onto the output files, so
    # defaulting it to the input's stem keeps it meaningful.
    assert config.dataset == 'proteome'


def test_prepare_refuses_a_missing_input(tmp_path):
    with pytest.raises(ConfigError, match='No input file'):
        PrepareConfig.from_dict({
            'input_path': tmp_path / 'nothing.fasta', 'output_folder': tmp_path,
        })


class TestChunkRoot:
    """
    Where the run's intermediate chunks and tables are written.

    MixMHCpred's tables carry two columns per allele, so at a hundred-odd
    alleles they are gigabytes per shard. $TMPDIR on macOS is the boot disk,
    which is rarely the disk a large run was planned around, and MixMHCpred's
    `main.py` exits 0 when it fails - so filling that disk shows up as bad data
    rather than as an error.
    """

    def test_it_defaults_to_the_output_folder(self, base):
        config = PredictionConfig.from_dict(base)

        assert config.chunk_root == config.output_folder

    def test_it_is_not_the_system_temp_folder(self, base, monkeypatch, tmp_path):
        # The regression this guards: `TemporaryDirectory` with no `dir=` lands
        # wherever $TMPDIR points, however big the job and whatever volume the
        # output was placed on.
        sentinel = tmp_path / 'system_temp'
        sentinel.mkdir()
        monkeypatch.setenv('TMPDIR', str(sentinel))

        config = PredictionConfig.from_dict(base)

        assert sentinel not in config.chunk_root.parents
        assert config.chunk_root != sentinel

    def test_an_explicit_working_root_is_honoured(self, base, tmp_path):
        elsewhere = tmp_path / 'scratch_volume'
        config = PredictionConfig.from_dict({**base, 'working_root': elsewhere})

        assert config.chunk_root == elsewhere

    def test_the_folder_is_made_if_it_is_missing(self, base, tmp_path):
        # Asked for before any output has been written, so it cannot rely on
        # the output folder already being there.
        elsewhere = tmp_path / 'not_yet' / 'scratch'
        config = PredictionConfig.from_dict({**base, 'working_root': elsewhere})

        assert config.chunk_root.is_dir()

    def test_a_user_path_is_expanded(self, base):
        config = PredictionConfig.from_dict({**base, 'working_root': '~/scratch'})

        assert '~' not in str(config.working_root)
