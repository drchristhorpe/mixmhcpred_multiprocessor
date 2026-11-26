"""
Choosing how many cores to use, and which kind.

The point these tests pin down is the asymmetry: `workers='performance'` is the
only way to aim at the fast cores, and it works by counting rather than by
pinning, because macOS has no affinity API. Every quality of service value the
platform offers is a ceiling, so there is nothing that asks for the performance
cores - and a config that tries to is better refused with an explanation than
accepted and ignored.
"""

import pytest

from mixmhcpred_multiprocessor.cores import (
    ALL_CORES,
    EFFICIENCY_CORES,
    PERFORMANCE_CORES,
    QOS_CLAMPS,
    core_counts,
    describe_cores,
    qos_prefix,
    resolve_qos,
    resolve_workers,
)
from mixmhcpred_multiprocessor.errors import ConfigError


def test_the_core_counts_are_consistent():
    counts = core_counts()
    assert counts[ALL_CORES] >= 1
    assert counts[PERFORMANCE_CORES] >= 1
    # On a machine with one kind of core every keyword is every core, which is
    # what makes the keywords safe to use in a config that also runs on Linux.
    if counts[PERFORMANCE_CORES] == counts[ALL_CORES]:
        assert counts[EFFICIENCY_CORES] == counts[ALL_CORES]
    else:
        assert counts[PERFORMANCE_CORES] + counts[EFFICIENCY_CORES] == counts[ALL_CORES]
        assert counts[PERFORMANCE_CORES] < counts[ALL_CORES]


@pytest.mark.parametrize('keyword', [ALL_CORES, PERFORMANCE_CORES, EFFICIENCY_CORES])
def test_each_keyword_resolves_to_a_count(keyword):
    assert resolve_workers(keyword) == core_counts()[keyword]


def test_performance_never_asks_for_more_than_all():
    assert resolve_workers(PERFORMANCE_CORES) <= resolve_workers(ALL_CORES)


@pytest.mark.parametrize('given, expected', [(4, 4), ('4', 4), ('PERFORMANCE', None)])
def test_numbers_are_accepted_in_either_form(given, expected):
    # A config file or an environment variable will often hand over a number as
    # text, and the keywords are not case sensitive.
    resolved = resolve_workers(given)
    assert resolved == (expected if expected is not None else core_counts()[PERFORMANCE_CORES])


@pytest.mark.parametrize('bad', [0, -1, 'fastest', 'p-cores', '', None])
def test_an_unusable_worker_count_is_rejected(bad):
    with pytest.raises(ConfigError, match='workers must be'):
        resolve_workers(bad)


@pytest.mark.parametrize('clamp', QOS_CLAMPS)
def test_each_clamp_is_accepted_and_becomes_a_command_prefix(clamp):
    assert resolve_qos(clamp) == clamp
    assert qos_prefix(clamp) == ['taskpolicy', '-c', clamp]


@pytest.mark.parametrize('unset', [None, '', 'none', 'default'])
def test_no_clamp_means_normal_priority(unset):
    assert resolve_qos(unset) is None
    assert qos_prefix(resolve_qos(unset)) == []


@pytest.mark.parametrize('upward', ['userInitiated', 'user-interactive', 'performance', 'high'])
def test_a_clamp_that_asks_for_the_fast_cores_is_refused_with_the_alternative(upward):
    # There is no such setting: taskpolicy -c takes utility, background and
    # maintenance, and all three are ceilings. Saying so, and naming the lever
    # that does work, is more use than silently running at normal priority.
    with pytest.raises(ConfigError, match="workers='performance'"):
        resolve_qos(upward)


def test_the_cores_are_described_for_a_summary_line():
    described = describe_cores()
    assert described.startswith(f"{core_counts()[ALL_CORES]} cores")
    if core_counts()[PERFORMANCE_CORES] != core_counts()[ALL_CORES]:
        assert 'performance' in described and 'efficiency' in described
