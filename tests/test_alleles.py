"""
Allele naming.

The slugs are the part worth guarding hardest: they name the output folders, and
they are what makes a MixMHCpred prediction sit beside a netMHCpan one for the
same allele. A change here silently splits one allele's results across two
folders rather than failing.
"""

import pytest

from mixmhcpred_multiprocessor.alleles import (
    build_allele_index,
    list_alleles,
    resolve_allele,
    resolve_alleles,
    slugify,
    to_allele_number,
    to_mixmhcpred_name,
)
from mixmhcpred_multiprocessor.errors import UnknownAlleleError


@pytest.mark.parametrize('text, expected', [
    ('HLA-A*02:01', 'hla_a_02_01'),
    ('HLA-A02:01', 'hla_a02_01'),
    ('H-2-Kb', 'h_2_kb'),
    ('BoLA-1:02301', 'bola_1_02301'),
    ('hla_a_02_01', 'hla_a_02_01'),
])
def test_slugify_matches_netmhcpan_multiprocessor(text, expected):
    # Character for character the rule the sibling package uses. These cases are
    # the contract between the two, not an implementation detail.
    assert slugify(text) == expected


@pytest.mark.parametrize('name, expected', [
    ('A0201', 'HLA-A*02:01'),
    ('A0101', 'HLA-A*01:01'),
    ('B5701', 'HLA-B*57:01'),
    ('C0701', 'HLA-C*07:01'),
    # Five digits: two of allele group and three of protein.
    ('E01100', 'HLA-E*01:100'),
    ('A02382', 'HLA-A*02:382'),
    # Mouse takes netMHCpan's spelling, so both packages slug it the same.
    ('H2-Kb', 'H-2-Kb'),
    ('H2-Db', 'H-2-Db'),
    # No unambiguous starred form, so it is left exactly as MixMHCpred has it.
    ('BoLA-102301', 'BoLA-102301'),
    ('Mamu-B00801', 'Mamu-B00801'),
])
def test_mixmhcpred_names_become_allele_numbers(name, expected):
    assert to_allele_number(name) == expected


@pytest.mark.parametrize('number, expected', [
    ('HLA-A*02:01', 'A0201'),
    ('HLA-A02:01', 'A0201'),
    ('A0201', 'A0201'),
    ('H-2-Kb', 'H2-Kb'),
])
def test_allele_numbers_become_mixmhcpred_names(number, expected):
    assert to_mixmhcpred_name(number) == expected


def test_mouse_round_trips_between_both_spellings():
    # The one allele family where MixMHCpred and netMHCpan disagree, so the one
    # worth checking in both directions.
    assert to_mixmhcpred_name(to_allele_number('H2-Kb')) == 'H2-Kb'
    assert to_allele_number(to_mixmhcpred_name('H-2-Kb')) == 'H-2-Kb'


def test_install_alleles_are_listed_trained_first(fake_install):
    listed = list_alleles(fake_install / 'lib')
    names = [name for name, _ in listed]
    trained = [name for name, is_trained in listed if is_trained]

    assert 'A0201' in trained
    # Present in both files, listed once, as trained.
    assert names.count('A0201') == 1
    assert ('A0205', False) in listed
    assert names.index('A0201') < names.index('A0205')


@pytest.mark.parametrize('supplied', ['HLA-A*02:01', 'A0201', 'hla_a_02_01', 'HLA-A02:01'])
def test_every_spelling_resolves_to_the_same_allele(fake_install, supplied):
    index = build_allele_index(fake_install / 'lib')
    allele = resolve_allele(supplied, index)

    assert allele.number == 'HLA-A*02:01'
    assert allele.mixmhcpred_name == 'A0201'
    assert allele.slug == 'hla_a_02_01'
    assert allele.trained is True


def test_a_pan_allelic_allele_says_so(fake_install):
    index = build_allele_index(fake_install / 'lib')
    allele = resolve_allele('HLA-A*31:01', index)

    assert allele.trained is False
    assert allele.basis == 'pan-allelic'


def test_duplicate_spellings_collapse_to_one_run(fake_install):
    # Three spellings of one allele must not become three runs writing the same
    # parquet three times.
    resolved = resolve_alleles(
        ['HLA-A*02:01', 'A0201', 'hla_a_02_01', 'HLA-B*07:02'],
        fake_install / 'lib',
    )
    assert [allele.slug for allele in resolved] == ['hla_a_02_01', 'hla_b_07_02']


def test_an_unknown_allele_is_rejected_with_suggestions(fake_install):
    index = build_allele_index(fake_install / 'lib')
    # Suggested as allele numbers, which is the form the user would type back,
    # rather than as the MixMHCpred names the index is built on.
    with pytest.raises(UnknownAlleleError, match=r'HLA-A\*02:01'):
        resolve_allele('HLA-A*02:11', index)


def test_an_empty_allele_is_rejected(fake_install):
    index = build_allele_index(fake_install / 'lib')
    with pytest.raises(UnknownAlleleError, match='empty'):
        resolve_allele('   ', index)


def test_no_alleles_is_rejected(fake_install):
    with pytest.raises(UnknownAlleleError, match='No alleles'):
        resolve_alleles([], fake_install / 'lib')


@pytest.mark.parametrize('supplied, slug', [
    ('HLA-A*02:01', 'hla_a_02_01'),
    ('A0201', 'hla_a_02_01'),
    ('hla_a_02_01', 'hla_a_02_01'),
    ('H-2-Kb', 'h_2_kb'),
])
def test_resolution_without_the_lists_covers_human_and_mouse(supplied, slug):
    allele = resolve_allele(supplied, None)
    assert allele.slug == slug
    # Without the lists there is no way to know a motif was fitted, so the
    # conservative answer is the one that prompts a check.
    assert allele.trained is False


def test_resolution_without_the_lists_refuses_what_it_cannot_read():
    with pytest.raises(UnknownAlleleError, match='allele lists'):
        resolve_allele('BoLA-102301', None)


def test_validation_can_be_turned_off(fake_install):
    # An allele the fake install has never heard of, accepted because nothing
    # was asked to check.
    resolved = resolve_alleles(['HLA-A*68:02'], fake_install / 'lib', validate=False)
    assert resolved[0].mixmhcpred_name == 'A6802'
