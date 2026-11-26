"""
The command line interface.

The CLI's only job is to build a config and hand it to the same function a
pipeline calls, so these tests are about the boundary: that an option reaches
the config, that a config file is merged under the options rather than over
them, and that a failure comes back as a message and a non-zero exit rather than
a traceback.
"""

import pytest
from click.testing import CliRunner

from mixmhcpred_multiprocessor.cli import cli


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def arguments(fake_install, predictor_python, peptide_set, tmp_path):
    return [
        '--input-folder', str(peptide_set),
        '--output-folder', str(tmp_path / 'predictions'),
        '--mixmhcpred', str(fake_install),
        '--python', predictor_python,
        '--allele', 'HLA-A*02:01',
    ]


def test_predict_writes_the_parquet_and_summarises(runner, arguments, tmp_path):
    result = runner.invoke(cli, ['predict', *arguments])

    assert result.exit_code == 0, result.output
    assert (tmp_path / 'predictions' / 'hla_a_02_01' / '9mers' / 'testset.parquet').is_file()
    assert 'MixMHCpred finished' in result.output
    # The derived thresholds are stated, because bind_level is this package's
    # own derivation rather than MixMHCpred's judgement.
    assert 'bind_level derived here' in result.output


def test_quiet_says_nothing(runner, arguments, tmp_path):
    result = runner.invoke(cli, ['predict', *arguments, '--quiet'])
    assert result.exit_code == 0
    assert result.output.strip() == ''
    assert (tmp_path / 'predictions' / 'hla_a_02_01' / '9mers' / 'testset.parquet').is_file()


def test_verbose_shows_the_settings_and_the_alleles(runner, arguments):
    result = runner.invoke(cli, ['predict', *arguments, '--verbose'])
    assert result.exit_code == 0, result.output
    assert 'Settings' in result.output
    assert 'hla_a_02_01' in result.output
    # Whether the motif was fitted or will be predicted, before the run starts.
    assert 'fitted' in result.output


def test_quiet_and_verbose_together_is_a_usage_error(runner, arguments):
    result = runner.invoke(cli, ['predict', *arguments, '--quiet', '--verbose'])
    assert result.exit_code != 0
    assert 'opposite things' in result.output


def test_a_failed_run_exits_non_zero_with_a_message(runner, arguments, monkeypatch):
    monkeypatch.setenv('FAKE_FAIL', 'silent')
    result = runner.invoke(cli, ['predict', *arguments])

    assert result.exit_code != 0
    assert 'predictions failed' in result.output
    # A message, not a traceback.
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_a_configuration_mistake_is_a_message_not_a_traceback(runner, arguments):
    result = runner.invoke(cli, ['predict', *arguments, '--length', '15'])
    assert result.exit_code != 0
    assert '8 to 14' in result.output


def test_options_beat_a_config_file(runner, arguments, fake_install, predictor_python,
                                   peptide_set, tmp_path):
    config_file = tmp_path / 'run.toml'
    config_file.write_text(
        f'input_folder = "{peptide_set}"\n'
        f'output_folder = "{tmp_path / "from_file"}"\n'
        f'mixmhcpred_path = "{fake_install}"\n'
        f'python_path = "{predictor_python}"\n'
        f'allele = "HLA-B*07:02"\n'
        f'workers = 1\n'
    )
    result = runner.invoke(cli, [
        'predict', '--config', str(config_file),
        '--allele', 'HLA-A*02:01', '--verbose',
    ])

    assert result.exit_code == 0, result.output
    # The option wins; the file's other settings still apply.
    assert (tmp_path / 'from_file' / 'hla_a_02_01' / '9mers' / 'testset.parquet').is_file()
    assert not (tmp_path / 'from_file' / 'hla_b_07_02').exists()


def test_workers_accepts_a_kind_of_core(runner, arguments):
    result = runner.invoke(cli, ['predict', *arguments, '--workers', 'performance'])
    assert result.exit_code == 0, result.output


def test_a_nonsense_worker_count_is_a_usage_error(runner, arguments):
    result = runner.invoke(cli, ['predict', *arguments, '--workers', 'fastest'])
    assert result.exit_code != 0
    assert 'workers must be' in result.output


def test_a_qos_that_asks_for_the_fast_cores_is_a_usage_error(runner, arguments):
    # click rejects it against the choices, which is the earliest possible
    # place and names the three that exist.
    result = runner.invoke(cli, ['predict', *arguments, '--qos', 'userInitiated'])
    assert result.exit_code != 0
    assert 'background' in result.output


def test_prepare_builds_a_peptide_set(runner, tmp_path):
    fasta = tmp_path / 'proteome.fasta'
    # A UniProt style header: the proteome preparer reads the accession out of
    # the second pipe-separated field, so that is the shape real input has.
    fasta.write_text(
        '>sp|P03485|M1_I34A1 Matrix protein 1\n'
        'ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n'
    )
    result = runner.invoke(cli, [
        'prepare', '--input-path', str(fasta),
        '--output-folder', str(tmp_path / 'peptides'),
        '--length', '9', '--length', '10',
    ])

    assert result.exit_code == 0, result.output
    assert (tmp_path / 'peptides' / '9mers' / 'proteome.parquet').is_file()
    assert (tmp_path / 'peptides' / '10mers' / 'proteome.parquet').is_file()


def test_alleles_lists_the_install(runner, fake_install):
    result = runner.invoke(cli, ['alleles', '--mixmhcpred', str(fake_install)])
    assert result.exit_code == 0, result.output
    assert 'hla_a_02_01' in result.output
    assert 'predicted' in result.output


def test_alleles_can_be_filtered(runner, fake_install):
    trained = runner.invoke(cli, [
        'alleles', '--mixmhcpred', str(fake_install), '--trained-only', '--search', 'A02',
    ])
    assert trained.exit_code == 0, trained.output
    assert 'hla_a_02_01' in trained.output
    # A0205 is in the fake install's predictable list, not its trained one.
    assert 'hla_a_02_05' not in trained.output
