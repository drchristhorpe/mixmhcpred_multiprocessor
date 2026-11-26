"""
Deciding how many cores to use, and which kind.

Apple silicon has two or more kinds of core - on an M4, four Performance and six
Efficiency; on later parts the fastest cluster is wider - and they differ by
about a factor of three for this workload. So 'how many workers' is really two
questions, and the honest answer to the second one is shaped by what macOS
actually offers.

    There is no CPU affinity API. No sched_setaffinity, no equivalent, and
    thread_policy_set's THREAD_AFFINITY_POLICY is accepted and ignored on
    arm64. A process cannot be pinned to a core or to a cluster.

    Quality of service is a clamp, not a floor. `taskpolicy -c` takes utility,
    background or maintenance and nothing else: every one of them is a ceiling.
    So a run can be pushed down onto the efficiency cores, and cannot be
    pulled up onto the performance ones.

Which leaves exactly two levers, and they point in opposite directions:

    workers=PERFORMANCE   Run as many processes as there are cores in the
                          fastest cluster, at normal priority. Nothing pins
                          them, but with no more runnable threads than there
                          are performance cores the scheduler has no reason to
                          put any of them on an efficiency core, and measurably
                          does not. This is as close to 'performance cores
                          only' as the platform gets.

    qos='background'      Clamp the processes onto the efficiency cores, which
                          on an M4 costs about a factor of five per process.
                          For a long run that has to share the machine with
                          whoever is using it.

Measured on a 10-core M4 (4 performance, 6 efficiency), scoring 11.25M 9mers
against one allele:

    workers='all'                        10 processes   13.4 s   838,000 peptides/s
    workers='performance'                 4 processes   17.5 s   641,000 peptides/s
    workers='all', qos='background'      10 processes   54.1 s   208,000 peptides/s

Which is the whole argument for the defaults. The six efficiency cores add about
a third to the throughput, so taking them is right when the machine is yours;
'performance' gives up 23% of the speed to leave six of ten cores alone; and the
background clamp gives up three quarters of it to leave the machine usable. The
clamp confines the run whatever `workers` says - ten processes clamped to
background run no faster than six - so the two levers are alternatives, not a
pair to combine.
"""

import os
import shutil
import subprocess
from functools import lru_cache

from mixmhcpred_multiprocessor.errors import ConfigError


# The keywords `workers` accepts in place of a number.
ALL_CORES = 'all'
PERFORMANCE_CORES = 'performance'
EFFICIENCY_CORES = 'efficiency'
WORKER_KEYWORDS = (ALL_CORES, PERFORMANCE_CORES, EFFICIENCY_CORES)

# The QoS clamps `taskpolicy -c` accepts. Every one is a ceiling, so this list
# cannot be extended upwards however much one might want it to be.
QOS_CLAMPS = ('utility', 'background', 'maintenance')

# The tool that applies them. Part of a macOS install; absent everywhere else.
TASKPOLICY = 'taskpolicy'


def core_counts() -> dict[str, int]:
    """
    Count the cores available, by kind.

    Returns:
        dict[str, int]: 'all' is every core the process may use; 'performance'
            is the fastest cluster and 'efficiency' everything slower. On a
            machine with one kind of core, or where the kinds cannot be read,
            all three are the same number - which makes the keywords safe to
            use in a config that also runs on Linux.

    Note:
        The fastest cluster is read as perflevel0, which is how macOS orders
        them, so this does not need to know what any particular generation
        calls its cores.
    """
    return _core_counts_cached()


@lru_cache(maxsize=1)
def _core_counts_cached() -> dict[str, int]:
    # Cached: it is three sysctl reads of something that cannot change under a
    # running process, and the config asks for it on every construction.
    available = os.process_cpu_count() or os.cpu_count() or 1
    fastest = _sysctl_int('hw.perflevel0.physicalcpu')
    levels = _sysctl_int('hw.nperflevels')

    # One perflevel, or none readable, means there is nothing to choose between:
    # every keyword is every core, and asking for 'performance' is not an error.
    if not fastest or not levels or levels < 2:
        return {ALL_CORES: available, PERFORMANCE_CORES: available, EFFICIENCY_CORES: available}

    fastest = min(fastest, available)
    return {
        ALL_CORES: available,
        PERFORMANCE_CORES: max(1, fastest),
        EFFICIENCY_CORES: max(1, available - fastest),
    }


def _sysctl_int(name: str) -> int | None:
    sysctl = shutil.which('sysctl')
    if not sysctl:
        return None
    try:
        read = subprocess.run(
            [sysctl, '-n', name], capture_output=True, text=True, check=False, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        return int(read.stdout.strip())
    except ValueError:
        # The sysctl is absent on Intel Macs and on anything that is not a Mac.
        return None


def resolve_workers(workers: int | str) -> int:
    """
    Resolve a worker count, which may be a number or a kind of core.

    Args:
        workers (int | str): a number of concurrent processes, or one of
            'all', 'performance' or 'efficiency' to take it from the cores
            there are.

    Returns:
        int: how many concurrent MixMHCpred processes to run.

    Raises:
        ConfigError: if the value is neither a positive number nor a known
            keyword.

    Note:
        'performance' is the practical way to keep a run on the fast cores:
        nothing pins the processes there, but with no more of them than there
        are performance cores the scheduler has no reason to spill onto the
        slow ones. It is a strong tendency rather than a guarantee, which is
        why it resolves to a number here and is not tracked any further.
    """
    if isinstance(workers, str):
        keyword = workers.strip().lower()
        if keyword not in WORKER_KEYWORDS:
            # A string of digits is accepted, because a config file or an
            # environment variable will often hand one over as text.
            if keyword.isdigit():
                return resolve_workers(int(keyword))
            raise ConfigError(
                f"workers must be a whole number or one of {', '.join(WORKER_KEYWORDS)}, "
                f"got {workers!r}"
            )
        return core_counts()[keyword]

    try:
        count = int(workers)
    except (TypeError, ValueError) as bad_workers:
        raise ConfigError(
            f"workers must be a whole number or one of {', '.join(WORKER_KEYWORDS)}, "
            f"got {workers!r}"
        ) from bad_workers
    if count < 1:
        raise ConfigError(f"workers must be at least 1, got {count}")
    return count


def resolve_qos(qos: str | None) -> str | None:
    """
    Check a QoS clamp, if one was asked for.

    Args:
        qos (str | None): 'utility', 'background' or 'maintenance', or None to
            run at normal priority.

    Returns:
        str | None: the clamp, lowercased, or None.

    Raises:
        ConfigError: if the clamp is not one macOS accepts, or there is no
            taskpolicy to apply it with. Both are better known before a long
            run starts than after it has finished at full speed on a machine
            somebody else was trying to use.
    """
    if qos is None:
        return None
    clamp = str(qos).strip().lower()
    if clamp in {'', 'none', 'default'}:
        return None
    if clamp not in QOS_CLAMPS:
        raise ConfigError(
            f"qos must be one of {', '.join(QOS_CLAMPS)}, or unset, got {qos!r}. "
            "Every value macOS accepts is a ceiling, so there is no setting that asks "
            "for the performance cores; use workers='performance' for that."
        )
    if not shutil.which(TASKPOLICY):
        raise ConfigError(
            f"qos={clamp!r} needs {TASKPOLICY}, which is part of macOS and is not on PATH here. "
            "On other platforms, lower the priority of the whole run instead."
        )
    return clamp


def qos_prefix(qos: str | None) -> list[str]:
    """
    The argument list that applies a QoS clamp to a command.

    Args:
        qos (str | None): a clamp as resolve_qos returned it.

    Returns:
        list[str]: `['taskpolicy', '-c', clamp]` to put in front of the
            command, or an empty list for no clamp. The clamp is inherited by
            everything the command starts, which is what makes wrapping the
            interpreter enough.
    """
    if not qos:
        return []
    return [TASKPOLICY, '-c', qos]


def describe_cores() -> str:
    """
    Describe the cores available, for a summary line.

    Returns:
        str: e.g. '10 cores (4 performance, 6 efficiency)', or just the count
            where the kinds are indistinguishable.
    """
    counts = core_counts()
    if counts[PERFORMANCE_CORES] == counts[ALL_CORES]:
        return f"{counts[ALL_CORES]} cores"
    return (
        f"{counts[ALL_CORES]} cores ({counts[PERFORMANCE_CORES]} performance, "
        f"{counts[EFFICIENCY_CORES]} efficiency)"
    )
