"""
Shared fixtures.

Most of the suite runs without MixMHCpred, against a fake install whose
`code/main.py` is a stand-in that writes the same shaped table. That is what
lets the failure paths be tested at all: a real MixMHCpred cannot be asked to
exit 0 without writing a file, or to return its peptides in the wrong order,
and those are exactly the behaviours the runner exists to catch.

The tests that need the real thing are marked `mixmhcpred` and skipped unless
$MIXMHCPRED points at an install.
"""

import os
import shutil
import sys
from pathlib import Path

import polars as pl
import pytest


FIXTURES = Path(__file__).parent / 'fixtures'

# The alleles the fake install claims to have fitted motifs for, and the ones it
# will predict. Deliberately a small slice of the real lists, including the
# shapes that matter: human class I, mouse, and a non-human name with no
# starred form.
TRAINED_ALLELES = ('A0201', 'A0101', 'B0702', 'C0701', 'H2-Kb', 'BoLA-102301')
PREDICTED_ALLELES = ('A0205', 'A3101', 'B1501', 'Mamu-B00801')

# The register fixture's shape. Small, but two of each so that a length or
# residue leaking between shards has somewhere to leak to - a one-shard register
# would pass a destination that ignored the shard key entirely.
REGISTER_LENGTHS = (9, 10)
REGISTER_RESIDUES = ('A', 'W')


@pytest.fixture
def fake_install(tmp_path):
    """
    A directory shaped like a MixMHCpred install, with a stand-in predictor.

    Returns:
        Path: the install root, ready for resolve_install().
    """
    root = tmp_path / 'MixMHCpred3.0'
    (root / 'code').mkdir(parents=True)
    (root / 'lib').mkdir()

    shutil.copy(FIXTURES / 'fake_main.py', root / 'code' / 'main.py')
    # The version is read out of the wrapper's text, not by running it.
    (root / 'MixMHCpred').write_text('#!/bin/bash\ncat <<END\nMixMHCpred3.0\nEND\n')

    (root / 'lib' / 'alleles_list.txt').write_text(
        'Allele\t8\t9\t10\t11\t12\t13\t14\n'
        + ''.join(f"{name}\t1\t1\t1\t1\t1\t1\t1\n" for name in TRAINED_ALLELES)
    )
    (root / 'lib' / 'MHC_I_sequences.txt').write_text(
        'Allele\tSequence\n'
        + ''.join(f"{name}\tSHSMRYFFTSV\n" for name in TRAINED_ALLELES + PREDICTED_ALLELES)
    )
    return root


@pytest.fixture
def predictor_python():
    """
    Returns:
        str: the interpreter the fake predictor is run with. The stand-in needs
            nothing but the standard library, so this is the one running the
            tests.
    """
    return sys.executable


@pytest.fixture
def peptide_set(tmp_path):
    """
    A peptide set in the layout the proteome source reads.

    Returns:
        Path: the input folder, holding 9mers and 10mers of one dataset.
    """
    folder = tmp_path / 'peptides'
    for length in (9, 10):
        (folder / f"{length}mers").mkdir(parents=True)
        peptides = [_peptide(index, length) for index in range(25)]
        pl.DataFrame({'peptide_sequence': peptides}).write_parquet(
            folder / f"{length}mers" / 'testset.parquet'
        )
    return folder


@pytest.fixture
def datastore_root(tmp_path):
    """
    A datastore holding a small peptide register, shaped like the real one.

    Two lengths by two residues rather than five by twenty, but written the way
    the preprocessor writes it: `peptide_sequence`, `peptide_length` and
    `first_residue` columns, sorted within the shard, and every peptide in a
    shard starting with that shard's residue. The sorting and the residue
    agreement are both things the source checks, so a fixture that got them
    wrong would hide the check rather than exercise it.

    Returns:
        Path: the datastore root, holding `processed_data/peptides`.
    """
    root = tmp_path / 'datastore'
    for length in REGISTER_LENGTHS:
        for residue in REGISTER_RESIDUES:
            peptides = sorted(_shard_peptide(residue, index, length) for index in range(30))
            frame = pl.DataFrame({
                'peptide_sequence': peptides,
                'peptide_length': [length] * len(peptides),
                'first_residue': [residue] * len(peptides),
            }, schema={
                'peptide_sequence': pl.String,
                'peptide_length': pl.Int32,
                'first_residue': pl.String,
            })
            shard = root / 'processed_data' / 'peptides' / str(length) / f"{residue.lower()}.parquet"
            shard.parent.mkdir(parents=True, exist_ok=True)
            frame.write_parquet(shard)
    return root


def _shard_peptide(residue: str, index: int, length: int) -> str:
    # A distinct peptide of an exact length that genuinely starts with the
    # shard's residue, since that is half the shard key.
    alphabet = 'ACDEFGHIKLMNPQRSTVWY'
    body = ''.join(alphabet[(index * 7 + offset) % len(alphabet)] for offset in range(length - 1))
    return f"{residue}{body}"


def _peptide(index: int, length: int) -> str:
    # Distinct, standard-residue peptides of an exact length, built so that the
    # order is obvious when a test has to check it was preserved.
    alphabet = 'ACDEFGHIKLMNPQRSTVWY'
    body = ''.join(alphabet[(index + offset) % len(alphabet)] for offset in range(length - 1))
    return f"{alphabet[index % len(alphabet)]}{body}"[:length]


@pytest.fixture
def real_install():
    """
    Returns:
        Path: the real MixMHCpred install from $MIXMHCPRED.

    Note:
        Skips the test if it is not set, so the suite stays runnable on a
        machine that has no MixMHCpred.
    """
    from_environment = os.environ.get('MIXMHCPRED')
    if not from_environment:
        pytest.skip('needs a real MixMHCpred install; set $MIXMHCPRED')
    return Path(from_environment)
