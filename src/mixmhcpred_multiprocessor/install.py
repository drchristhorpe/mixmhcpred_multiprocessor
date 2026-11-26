"""
Finding a MixMHCpred installation, and deciding how to run it.

MixMHCpred3.0 is not a compiled binary: it is a bash wrapper around
`code/main.py`, which reads its model out of `lib/`. That shape matters here for
three reasons, and this module exists to confront all three in one place.

    The wrapper adds nothing we want. It parses flags, checks that exactly one
    of -a and -s was given, and then calls `python3 code/main.py`. It builds
    that call as a string and runs it through `eval`, with no quoting, so a path
    containing a space is unrunnable - the wrapper says as much and exits. We
    call main.py directly instead: same program, no shell, and arguments passed
    as a list.

    `python3` means whatever is on PATH. The wrapper's `python3` has to be an
    interpreter with numpy, pandas and scipy installed, which is a second
    environment to provision and keep in step. Running main.py ourselves lets
    the interpreter be the one already running this package - install the
    `predictor` extra and there is only ever one environment - while leaving it
    configurable for an install that wants its own.

    `lib/` is 111 MB of PWMs, per-rank tables and network weights, and main.py
    takes its location as an argument rather than finding it. So an install is a
    directory, not an executable, and that is what gets resolved and validated.

Resolution order is the usual one: an explicitly configured path, then
$MIXMHCPRED, then a `MixMHCpred` found on PATH. Either the install directory or
the wrapper script inside it is accepted at every step, because both are things
people reasonably set that variable to.
"""

import os
import re
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from mixmhcpred_multiprocessor.cores import qos_prefix
from mixmhcpred_multiprocessor.errors import MixMHCpredNotFoundError


# The environment variable checked when no path is configured. Named for the
# program rather than the package, since it is the program being located.
MIXMHCPRED_ENVIRONMENT_VARIABLE = 'MIXMHCPRED'

# The wrapper script's own name, both inside an install and on PATH.
WRAPPER_NAME = 'MixMHCpred'

# What an install has to contain to be one. The lib files are spot-checked
# rather than listed in full: these two are the ones main.py reads on every run,
# whatever alleles are asked for, so an install missing either would fail at the
# first prediction instead of here.
MAIN_SCRIPT = Path('code') / 'main.py'
LIB_FOLDER = Path('lib')
REQUIRED_LIB_FILES = (Path('alleles_list.txt'), Path('MHC_I_sequences.txt'))

# The version, as the wrapper prints it on its first --help line. Read out of
# the script's text rather than by running it, because running it means a bash
# subprocess to learn something that is a string constant in a file.
VERSION_IN_WRAPPER = re.compile(r'^MixMHCpred([0-9][0-9.]*)\s*$', re.MULTILINE)


@dataclass(frozen=True)
class MixMHCpredInstall:
    """
    A resolved MixMHCpred installation, and the interpreter that will run it.

    Attributes:
        root (Path): the install directory, holding `code/` and `lib/`.
        main_script (Path): `code/main.py`, the program actually run.
        lib_folder (Path): `lib/`, passed to main.py as its -l argument.
        python_path (Path): the interpreter to run main.py with. Defaults to
            the one running this package, which needs the `predictor` extra.
        version (str): the version the wrapper script reports, or 'unknown'.
    """
    root: Path
    main_script: Path
    lib_folder: Path
    python_path: Path
    version: str

    @property
    def label(self) -> str:
        """str: a one-line description, for --verbose and error messages."""
        return f"MixMHCpred {self.version} at {self.root}"

    def command(
        self,
        peptide_file: Path,
        output_file: Path,
        allele_names: list[str],
        qos: str | None = None,
    ) -> list[str]:
        """
        Build the argument list that scores one peptide file.

        Args:
            peptide_file (Path): a file of one peptide per line.
            output_file (Path): where MixMHCpred should write its table. It
                writes the file itself rather than to stdout, and refuses to
                run if a *directory* already sits at the path.
            allele_names (list[str]): alleles in MixMHCpred's own naming, e.g.
                ['A0201']. They become one comma-separated -a value, and one
                pair of columns each in the output.
            qos (str | None): a macOS quality of service clamp to run under,
                which confines the process to the efficiency cores. None runs
                at normal priority.

        Returns:
            list[str]: the command, ready for subprocess with no shell.
        """
        return qos_prefix(qos) + [
            str(self.python_path),
            str(self.main_script),
            '-a', ','.join(allele_names),
            '-i', str(peptide_file),
            '-o', str(output_file),
            # Motifs off: it would write logo PNGs and an HTML page per chunk,
            # and turn -o into a directory of files rather than the one table.
            '-m', '0',
            '-l', str(self.lib_folder),
        ]


def resolve_install(
    mixmhcpred_path: Path | str | None = None,
    python_path: Path | str | None = None,
) -> MixMHCpredInstall:
    """
    Find the MixMHCpred installation to run, and check it is complete.

    Args:
        mixmhcpred_path (Path | str | None): the install directory, or the
            `MixMHCpred` wrapper inside it. None searches $MIXMHCPRED and then
            PATH.
        python_path (Path | str | None): the interpreter to run MixMHCpred's
            `code/main.py` with. None uses the interpreter running this package,
            which needs numpy, pandas and scipy - the `predictor` extra.

    Returns:
        MixMHCpredInstall: the resolved install, validated.

    Raises:
        MixMHCpredNotFoundError: if nothing could be found, or what was found is
            not a complete MixMHCpred install, or the interpreter is unusable.
    """
    root = _locate_root(mixmhcpred_path)
    return _validate(root, _resolve_python(python_path))


def _locate_root(mixmhcpred_path: Path | str | None) -> Path:
    if mixmhcpred_path:
        return _as_root(Path(mixmhcpred_path).expanduser())

    from_environment = os.environ.get(MIXMHCPRED_ENVIRONMENT_VARIABLE)
    if from_environment:
        # Through the same resolution, so a stale environment variable is
        # reported as plainly as a mistyped option.
        return _as_root(Path(from_environment).expanduser())

    on_path = shutil.which(WRAPPER_NAME)
    if on_path:
        # `MixMHCpred` on PATH is usually a symlink into the install, so the
        # link is resolved before its parent is taken as the root.
        return _as_root(Path(on_path).resolve())

    raise MixMHCpredNotFoundError(
        "Could not find MixMHCpred. Set it with the --mixmhcpred option, the "
        f"mixmhcpred_path config key, the {MIXMHCPRED_ENVIRONMENT_VARIABLE} environment "
        f"variable, or put {WRAPPER_NAME} on PATH. It should name the install "
        f"directory, the one holding {MAIN_SCRIPT} and {LIB_FOLDER}/."
    )


def _as_root(candidate: Path) -> Path:
    # Both the install directory and the wrapper script inside it are accepted,
    # because the wrapper is what goes on PATH and so what people's notes and
    # environment variables tend to point at.
    if candidate.is_file():
        return candidate.parent
    return candidate


def _validate(root: Path, python_path: Path) -> MixMHCpredInstall:
    if not root.is_dir():
        raise MixMHCpredNotFoundError(f"No MixMHCpred install directory at {root}")

    main_script = root / MAIN_SCRIPT
    lib_folder = root / LIB_FOLDER
    missing = [
        str(required) for required in (MAIN_SCRIPT, LIB_FOLDER)
        if not (root / required).exists()
    ]
    missing += [
        str(LIB_FOLDER / required) for required in REQUIRED_LIB_FILES
        if lib_folder.is_dir() and not (lib_folder / required).is_file()
    ]
    if missing:
        raise MixMHCpredNotFoundError(
            f"{root} is not a complete MixMHCpred install: missing {', '.join(missing)}. "
            "It should be the directory the release unpacks to."
        )

    return MixMHCpredInstall(
        root=root,
        main_script=main_script,
        lib_folder=lib_folder,
        python_path=python_path,
        version=_read_version(root),
    )


def _resolve_python(python_path: Path | str | None) -> Path:
    if python_path is None:
        # The interpreter running this package. With the `predictor` extra
        # installed it already has numpy, pandas and scipy, so one environment
        # runs both the harness and the predictor.
        import sys
        return Path(sys.executable)

    candidate = Path(python_path).expanduser()
    if not candidate.is_file():
        # Allow a bare name, resolved on PATH, so --python python3.12 works.
        on_path = shutil.which(str(python_path))
        if not on_path:
            raise MixMHCpredNotFoundError(f"No Python interpreter at {candidate}")
        candidate = Path(on_path)
    if not os.access(candidate, os.X_OK):
        raise MixMHCpredNotFoundError(f"{candidate} is not executable")
    return candidate


@lru_cache(maxsize=8)
def _read_version(root: Path) -> str:
    # Cached on the install: it is a constant in a file that does not change
    # under a running process, and both the CLI and the allele lookup want it.
    wrapper = root / WRAPPER_NAME
    try:
        found = VERSION_IN_WRAPPER.search(wrapper.read_text(errors='replace'))
    except OSError:
        # An install without the wrapper still predicts perfectly well, since
        # nothing here runs it. Only the reported version is lost.
        return 'unknown'
    return found.group(1) if found else 'unknown'
