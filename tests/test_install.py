"""
Resolving a MixMHCpred install.

MixMHCpred is a directory, not an executable: a bash wrapper, a Python program
and 111 MB of model. So resolution has to accept what people actually set - the
directory or the wrapper inside it - and has to say plainly when what it found
is not a complete install, because the alternative is a failure on the first
chunk of a long run.
"""

import pytest

from mixmhcpred_multiprocessor.errors import MixMHCpredNotFoundError
from mixmhcpred_multiprocessor.install import (
    MIXMHCPRED_ENVIRONMENT_VARIABLE,
    resolve_install,
)


def test_the_install_directory_resolves(fake_install, predictor_python):
    install = resolve_install(fake_install, predictor_python)

    assert install.root == fake_install
    assert install.main_script == fake_install / 'code' / 'main.py'
    assert install.lib_folder == fake_install / 'lib'
    assert install.version == '3.0'
    assert 'MixMHCpred 3.0' in install.label


def test_the_wrapper_script_resolves_to_its_directory(fake_install, predictor_python):
    # What goes on PATH, and so what people's notes and environment variables
    # tend to point at.
    install = resolve_install(fake_install / 'MixMHCpred', predictor_python)
    assert install.root == fake_install


def test_the_environment_variable_is_the_fallback(fake_install, predictor_python, monkeypatch):
    monkeypatch.setenv(MIXMHCPRED_ENVIRONMENT_VARIABLE, str(fake_install))
    assert resolve_install(None, predictor_python).root == fake_install


def test_a_missing_install_is_reported_with_what_to_set(monkeypatch, tmp_path):
    monkeypatch.delenv(MIXMHCPRED_ENVIRONMENT_VARIABLE, raising=False)
    monkeypatch.setenv('PATH', str(tmp_path))
    with pytest.raises(MixMHCpredNotFoundError, match=MIXMHCPRED_ENVIRONMENT_VARIABLE):
        resolve_install()


@pytest.mark.parametrize('remove', [
    'code/main.py',
    'lib/alleles_list.txt',
    'lib/MHC_I_sequences.txt',
])
def test_an_incomplete_install_is_reported_before_the_run(fake_install, predictor_python, remove):
    # Each of these is read on every prediction whatever alleles are asked for,
    # so an install missing one would fail at the first chunk instead of here.
    (fake_install / remove).unlink()
    with pytest.raises(MixMHCpredNotFoundError, match='not a complete MixMHCpred install'):
        resolve_install(fake_install, predictor_python)


def test_a_missing_lib_folder_is_reported(fake_install, predictor_python):
    for each in (fake_install / 'lib').iterdir():
        each.unlink()
    (fake_install / 'lib').rmdir()
    with pytest.raises(MixMHCpredNotFoundError, match='lib'):
        resolve_install(fake_install, predictor_python)


def test_an_install_without_the_wrapper_still_works(fake_install, predictor_python):
    # Nothing here runs the wrapper, so only the reported version is lost.
    (fake_install / 'MixMHCpred').unlink()
    assert resolve_install(fake_install, predictor_python).version == 'unknown'


def test_a_missing_interpreter_is_reported(fake_install, tmp_path):
    with pytest.raises(MixMHCpredNotFoundError, match='Python interpreter'):
        resolve_install(fake_install, tmp_path / 'no-such-python')


def test_the_command_is_an_argument_list_with_no_shell(fake_install, predictor_python, tmp_path):
    install = resolve_install(fake_install, predictor_python)
    command = install.command(tmp_path / 'chunk.txt', tmp_path / 'out.tsv', ['A0201', 'B0702'])

    assert command[0] == predictor_python
    assert command[1] == str(install.main_script)
    # Several alleles become one comma-separated -a value, as MixMHCpred takes
    # them.
    assert command[command.index('-a') + 1] == 'A0201,B0702'
    # Motifs off: otherwise -o becomes a directory of logo PNGs per chunk.
    assert command[command.index('-m') + 1] == '0'
    assert command[command.index('-l') + 1] == str(install.lib_folder)


def test_a_path_with_a_space_is_usable(tmp_path, predictor_python, fake_install):
    # MixMHCpred's own wrapper builds its python call as a string and runs it
    # through eval, so it refuses a path containing a space. main.py is invoked
    # directly here, with the arguments as a list, so the space is nothing.
    spaced = tmp_path / 'a folder with spaces'
    spaced.mkdir()
    moved = spaced / 'MixMHCpred3.0'
    fake_install.rename(moved)

    install = resolve_install(moved, predictor_python)
    assert ' ' in str(install.root)
    assert install.command(
        spaced / 'chunk.txt', spaced / 'out.tsv', ['A0201'],
    )[1] == str(moved / 'code' / 'main.py')
