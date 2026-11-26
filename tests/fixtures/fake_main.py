"""
A stand-in for MixMHCpred's own `code/main.py`.

It takes the same arguments and writes the same shaped table, so the runner and
the orchestrator can be tested without a 111 MB model - and, more to the point,
so the failure paths can be tested at all. A real MixMHCpred cannot be asked to
exit 0 without writing its output, or to return peptides in the wrong order, and
those are the two failures the runner exists to catch.

Behaviour is switched by environment variable, so a test changes it without
changing the install:

    FAKE_FAIL=silent      print nothing, write nothing, exit 0
    FAKE_FAIL=message     print main.py's own style of error, exit 0
    FAKE_FAIL=nonzero     exit 1 with output on stderr
    FAKE_FAIL=reorder     write the peptides in reverse order
    FAKE_FAIL=short       write one row fewer than it was given
    FAKE_FAIL=traceback   raise
    FAKE_WARN=<text>      print <text> and succeed
    FAKE_SLOW=<seconds>   sleep, then succeed
"""

import argparse
import os
import sys
import time


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--InputFilePath')
    parser.add_argument('-o', '--OutputFilePath')
    parser.add_argument('-a', '--Alleles')
    parser.add_argument('-l', '--lib_path')
    parser.add_argument('-m', '--output_motifs', default='0')
    parser.add_argument('-p', '--score_peptides', default='0')
    arguments = parser.parse_args()

    alleles = [name for name in (arguments.Alleles or '').split(',') if name]
    peptides = [
        line.strip() for line in open(arguments.InputFilePath)
        if line.strip() and not line.startswith('>')
    ]

    failure = os.environ.get('FAKE_FAIL', '')
    warning = os.environ.get('FAKE_WARN', '')
    slow = os.environ.get('FAKE_SLOW', '')

    if slow:
        time.sleep(float(slow))
    if warning:
        print(warning)

    # main.py reports every input problem by printing and calling exit() with no
    # argument, which is status 0. That is the whole reason the runner cannot
    # trust the return code, so the stand-in reproduces it exactly.
    if failure == 'silent':
        return 0
    if failure == 'message':
        print('\n    ERROR: something was wrong with the input.\n')
        return 0
    if failure == 'nonzero':
        print('it went wrong', file=sys.stderr)
        return 1
    if failure == 'traceback':
        raise RuntimeError('fake predictor blew up')

    if failure == 'reorder':
        peptides = list(reversed(peptides))
    if failure == 'short':
        peptides = peptides[:-1]

    _write(arguments.OutputFilePath, arguments.InputFilePath, alleles, peptides)
    print('\n    %s is created\n' % arguments.OutputFilePath)
    print('\nDONE\n')
    return 0


def _write(output_path: str, input_path: str, alleles: list[str], peptides: list[str]) -> None:
    # The same eleven line banner, so the parser's comment handling is exercised.
    banner = [
        '####################',
        '# Output from MixMHCpred (v3.0)',
        f"# Alleles: {', '.join(alleles)}",
        '# Closest Allele (distance score): '
        + ' -- '.join(f"{name} (0.0)" for name in alleles),
        f"# Input file: {input_path}",
        '# MixMHCpred is freely available for academic users.',
        '# Private companies should contact the Ludwig Institute for commercial licenses.',
        '# ',
        '# To cite MixMHCpred3.0, please refer to:',
        '# Tadros et al., BioRxiv (2024).',
        '####################',
    ]
    header = ['Peptide', 'Score_bestAllele', 'BestAllele', '%Rank_bestAllele']
    for name in alleles:
        header += [f"Score_{name}", f"%Rank_{name}"]

    rows = []
    for position, peptide in enumerate(peptides):
        scored = [(name, *_score(peptide, name, position)) for name in alleles]
        best = min(scored, key=lambda each: each[2])
        row = [peptide, f"{best[1]:.6f}", best[0], f"{best[2]:.6f}"]
        for _, score, rank in scored:
            row += [f"{score:.6f}", f"{rank:.6f}"]
        rows.append('\t'.join(row))

    with open(output_path, 'w') as output:
        output.write('\n'.join(banner) + '\n')
        output.write('\t'.join(header) + '\n')
        output.write('\n'.join(rows) + '\n')


def _score(peptide: str, allele: str, position: int) -> tuple[float, float]:
    # Deterministic and a function of the peptide, not the position, so that a
    # chunked run and an unchunked one have to agree. The rank is spread across
    # the range so that both binder thresholds are crossed by some rows.
    seed = sum(ord(residue) for residue in peptide) + sum(ord(each) for each in allele)
    rank = (seed % 10_000) / 100.0
    return (1.0 - rank / 25.0, max(rank, 0.001))


if __name__ == '__main__':
    sys.exit(main())
