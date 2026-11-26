"""
Tests against a real MixMHCpred install, skipped unless $MIXMHCPRED is set.

The stand-in predictor proves the harness does what it says. Only the real thing
proves the harness and MixMHCpred agree about what the arguments mean and what
the output looks like - so these are the tests that would catch a new MixMHCpred
release changing its table, its argument handling or its allele naming.

The one that matters most is test_chunking_matches_an_unchunked_run: it scores
the same peptides once in a single process and again split across many, and
requires the two to be identical to the bit. Everything else in this package
rests on that.
"""

import polars as pl
import pytest

from mixmhcpred_multiprocessor.alleles import list_alleles, resolve_alleles
from mixmhcpred_multiprocessor.chunking import write_chunk_files
from mixmhcpred_multiprocessor.install import resolve_install
from mixmhcpred_multiprocessor.parsing import split_table_by_allele
from mixmhcpred_multiprocessor.predict import predict
from mixmhcpred_multiprocessor.runner import run_chunk


pytestmark = pytest.mark.mixmhcpred


# Peptides of each length MixMHCpred scores, so a changed length range shows up
# here rather than in a user's run. GILGFVFTL is influenza M1 58-66, the
# canonical HLA-A*02:01 epitope, and is expected to score as a strong binder.
PEPTIDES = {
    8: ['AQFNGNEK', 'GILGFVFT', 'MERIKELR'],
    9: ['GILGFVFTL', 'FMYSDFHFI', 'NMLSTVLGV', 'MERIKELRN'],
    10: ['FDYSTVDDNP', 'GILGFVFTLT', 'HHQAQRFRFS'],
    11: ['IQETKGDTVAP', 'PQAIANYEKPN', 'SRWKEQYKERV'],
    12: ['TTDLSIQPHSAD', 'ALPAAEGGSRDQ', 'RRLGSTSSNSSC'],
    13: ['VQPWLSPELLRQD', 'GGYTPSKYAVEGF', 'CEPMIGLVPILKG'],
    14: ['HRFRFLHETGGAMV', 'ESSGPYSDGTENSQ', 'AHTFEDLKNEIKNP'],
}


@pytest.fixture
def install(real_install):
    return resolve_install(real_install)


@pytest.fixture
def peptide_set(tmp_path):
    folder = tmp_path / 'peptides'
    for length, peptides in PEPTIDES.items():
        (folder / f"{length}mers").mkdir(parents=True)
        pl.DataFrame({'peptide_sequence': peptides}).write_parquet(
            folder / f"{length}mers" / 'testset.parquet'
        )
    return folder


def test_the_install_reports_a_version(install):
    assert install.version != 'unknown'


def test_the_allele_lists_hold_what_the_release_holds(install):
    listed = list_alleles(install.lib_folder)
    trained = [name for name, is_trained in listed if is_trained]

    # 143 fitted motifs in 3.0, against ~19,000 predictable from sequence. The
    # exact numbers will move with a release; the orders of magnitude should not.
    assert 100 < len(trained) < 1_000
    assert len(listed) > 10_000
    assert 'A0201' in trained


def test_hla_a_02_01_resolves_to_a_fitted_motif(install):
    allele = resolve_alleles(['HLA-A*02:01'], install.lib_folder)[0]
    assert allele.mixmhcpred_name == 'A0201'
    assert allele.slug == 'hla_a_02_01'
    assert allele.trained is True


@pytest.mark.parametrize('length', sorted(PEPTIDES))
def test_every_supported_length_is_scored(install, tmp_path, length):
    chunk = write_chunk_files(PEPTIDES[length], 100, tmp_path, name=f"set__{length}mers")[0]
    table = run_chunk(install, chunk, tmp_path / f"out{length}.tsv", ['A0201'])

    assert table.height == len(PEPTIDES[length])
    assert table['Peptide'].to_list() == PEPTIDES[length]
    assert table['%Rank_A0201'].min() >= 0.0


def test_chunking_matches_an_unchunked_run(install, tmp_path):
    # The invariant the whole package rests on. Scored once in one process, then
    # again split across many, and required to be identical to the bit.
    peptides = [
        peptide for length in sorted(PEPTIDES) for peptide in PEPTIDES[length]
    ] * 40
    panel = ['A0201', 'B0702']

    (tmp_path / 'whole').mkdir()
    whole = write_chunk_files(peptides, len(peptides), tmp_path / 'whole', name='set')
    assert len(whole) == 1
    reference = run_chunk(install, whole[0], tmp_path / 'whole.tsv', panel)

    (tmp_path / 'split').mkdir()
    pieces = write_chunk_files(peptides, 37, tmp_path / 'split', name='set')
    assert len(pieces) > 1
    tables = [
        run_chunk(install, piece, tmp_path / f"split{index}.tsv", panel)
        for index, piece in enumerate(pieces)
    ]

    for allele in panel:
        expected = split_table_by_allele(reference, panel)[allele]
        rejoined = pl.concat(
            [split_table_by_allele(table, panel)[allele] for table in tables], how='vertical',
        )
        assert rejoined.equals(expected), f"{allele} differed once chunked"


def test_a_batch_of_alleles_matches_one_at_a_time(install, tmp_path):
    peptides = PEPTIDES[9] * 20
    panel = ['A0201', 'A0101', 'B0702']
    chunk = write_chunk_files(peptides, 1000, tmp_path, name='set__9mers')[0]

    batched = split_table_by_allele(
        run_chunk(install, chunk, tmp_path / 'batched.tsv', panel), panel,
    )
    for allele in panel:
        alone = split_table_by_allele(
            run_chunk(install, chunk, tmp_path / f"{allele}.tsv", [allele]), [allele],
        )[allele]
        assert alone.equals(batched[allele]), f"{allele} changed when batched"


def test_an_unknown_allele_fails_before_a_process_is_started(install, peptide_set, tmp_path):
    from mixmhcpred_multiprocessor.errors import UnknownAlleleError

    with pytest.raises(UnknownAlleleError):
        predict(
            input_folder=peptide_set, output_folder=tmp_path / 'predictions',
            mixmhcpred_path=install.root, alleles=['HLA-A*99:99'],
        )


def test_the_canonical_influenza_epitope_is_a_strong_binder(install, peptide_set, tmp_path):
    # GILGFVFTL, influenza A M1 58-66, is the best characterised HLA-A*02:01
    # epitope there is. If a change to this package leaves it anything other
    # than a strong binder, the change is wrong.
    result = predict(
        input_folder=peptide_set, output_folder=tmp_path / 'predictions',
        mixmhcpred_path=install.root, alleles=['HLA-A*02:01'], lengths=[9],
    )
    assert result.succeeded, [run.error for run in result.failures]

    frame = pl.read_parquet(
        tmp_path / 'predictions' / 'hla_a_02_01' / '9mers' / 'testset.parquet'
    )
    epitope = frame.filter(pl.col('peptide_sequence') == 'GILGFVFTL')
    assert epitope.height == 1
    assert epitope['bind_level'][0] == 'SB'
    assert epitope['rank_mix'][0] < 0.5
    # And it should beat a peptide with none of A*02:01's anchor residues.
    decoy = frame.filter(pl.col('peptide_sequence') == 'MERIKELRN')
    assert epitope['rank_mix'][0] < decoy['rank_mix'][0]


def test_a_pan_allelic_allele_can_be_predicted(install, peptide_set, tmp_path):
    # An allele with no fitted motif, whose motif is predicted from the binding
    # site sequence. Slower and less certain, but it has to work, and it has to
    # be reported as what it is.
    candidates = [
        name for name, trained in list_alleles(install.lib_folder)
        if not trained and name.startswith('A02')
    ]
    if not candidates:
        pytest.skip('this install has no pan-allelic A02 allele to test')

    result = predict(
        input_folder=peptide_set, output_folder=tmp_path / 'predictions',
        mixmhcpred_path=install.root, alleles=[candidates[0]], lengths=[9],
    )
    assert result.succeeded, [run.error for run in result.failures]
    assert result.runs[0].trained is False
    assert result.runs[0].peptide_count == len(PEPTIDES[9])
