# Notes

Working notes from the first full-register run, 2026-11-29. The README says how
to use the thing; this says what happened when it was used, what the numbers
actually came out at, and which of the decisions were forced rather than chosen.
Kept because the measurements are expensive to retake and the traps are the sort
that produce wrong answers rather than errors.

## The run

MixMHCpred 3.0 over the whole peptide register for the 32 alleles in
`inputs/alleles.csv`.

| | |
| --- | --- |
| Peptides in the register | 96,948,238 |
| Alleles | 32 |
| Scores written | 3,102,343,616 |
| Wall clock | 50.3 min (44.4 prediction, ~6 assembly) |
| Throughput | 1,028,366 scores/s |
| Failures | 0 |
| Strong binders | 23,224,884 |
| Weak binders | 64,481,939 |
| Binder rate | 2.83% |
| Raw on disk | 41 GB, 160 files |
| Binders on disk | 1.0 GB, 64 files |

Machine: the M-series laptop, 10 MixMHCpred workers, output to the external
NVMe over Thunderbolt 3.

### Verification

Every raw file's row count equals the register's peptide count for that length,
across all 160 files, and 96,948,238 × 32 = 3,102,343,616 exactly. That is the
check worth repeating for the next predictor: it establishes that all 100 shards
were read and every peptide scored exactly once, and no test inside either repo
can establish it, because the same code writes and reads the shards there. A
second implementation reading the register is the only thing that can.

Spot checks against known A\*02:01 epitopes: GILGFVFTL 0.0345, NLVPMVATV
0.0490, SLYNTVATL 0.0047, KLVALGINAV 0.0800 — all strong binders. These also
confirm the register's pathogen proteomes are genuinely populated, since none of
those sequences is human.

## Measurements worth keeping

**Per-length binder rate.** 8mer 1.48%, **9mer 6.95%**, 10mer 2.73%, 11mer
2.05%, 12mer 1.03%. The 9mer rate is a peak, not a point on a line —
interpolating 8→10 gives about 2.1%, so it is 3.3× what the neighbours predict
and 4.7× the 12mer rate. Anything sized from a 9mer sample will be wrong by that
factor; the aggregate 2.83% is the number to size from.

**Per-length throughput spread is 1.12×** across 8–12mers. This is why there is
no longest-first scheduling here, unlike `netmhcpan_multiprocessor` where the
cost ratio across lengths is nearer 10×. Measured across all five lengths, not
inferred from 9mers.

**Storage cost at zstd-9 is 13.46 bytes/row.** Raw is about 40× the binder
volume by rows (41× by bytes) at the 2.83% binder rate. The 54 GB estimate made
before the run came from 17.5 bytes/row and was pessimistic by 24%.

## Why it is built this way

**Prediction is sharded, delivery is flat, and the two are separate phases.**
A prediction is held in memory between assembly and write. One shard of one
allele is 47M rows; the whole register × 32 alleles is 3.1B rows at once. So
prediction has to go shard by shard. But a shard is not a useful thing to read,
and the delivered layout asked for is one file per allele. Staging then assembly
resolves that without compromising either end — see
`destinations/assembly.py`, which also writes down what the flat shape costs.

**The sort is free in one direction.** Every peptide in the `A` shard starts
with `A`, so concatenating shards in residue order is already sorted by peptide
sequence. Raw assembly therefore streams with no sort at all. Across lengths it
is not sorted, so the binder files are sorted explicitly — affordable precisely
because they are the binders, a few million rows per allele rather than a
hundred million.

**Empty category files are written deliberately.** Resume has to be able to tell
"this allele has no weak binders" from "this allele was never predicted". An
absent file cannot say which.

**`--keep-staging` is rarely worth it.** It does not make register growth
cheaper: new peptides land across all 20 residues, so the sharded layout rewrites
every shard too and the bytes are identical either way. What staging buys is
parallelism during the run and resumability after a failure. It matters only
under `--no-keep-raw`, because the raw files are otherwise the record of what has
been scored.

## Traps

**The raw files are the record of what has been scored.** A peptide absent from
a binder file is either unscored or a scored non-binder, and nothing in the
binder files distinguishes those. Incremental runs anti-join against raw.

**Never root a `Datastore` at the staging directory.** The contract's
`staging_*` paths resolve from the datastore root themselves, so a second store
rooted at staging nests `tmp/{method}_shards` twice. This happened here. It
produces no error, and all 268 tests passed with the bug present, because the
destination and the assembler both used the same wrong helper. Two shape-based
tests now assert `tmp` appears exactly once relative to the root. The general
lesson: a test where the same helper writes and reads can only prove
self-consistency.

**`pathlib.Path` has a `.root` attribute.** Duck-typing a store on `hasattr(x,
'root')` silently accepts a plain path. `_as_store` tests by type instead.

**The fake predictor's ranks are clumped, not spread.** `_score` seeds from
`sum(ord(residue))`, which for the fixture's rotating-alphabet peptides gives
ranks in roughly 8.4–10.7. Its own comment used to claim otherwise. Tests that
need both binder categories populated must derive their thresholds from the raw
output rather than use realistic ones, or they pass on empty files.

**MixMHCpred's `main.py` exits 0 on failure.** Return codes cannot be trusted;
the output has to be checked.

**A reciprocal does not share digits with the number it came from.** An early
binder rate taken from a single 9mer shard — the worst case of the worst length —
propagated as "roughly fourteen times the volume" to five places, and no grep for
the original figure would have found any of them. Stating the rate next to the
multiple makes the derivation auditable.

## Where things live

Runs go to `/Volumes/datastore_scratch/new_datastore` via `local_config.json`,
which is gitignored because the datastore root is a property of the machine. The
internal volume has under 10 GiB free and cannot hold a full run (41 GB raw,
~84 GB peak including staging). `proteome_preprocessor/local_config.json`
deliberately still points at the internal copy, so the two can diverge; the
external one is what these predictions were verified against.

`peptide_datastore` owns every datastore path, the shard key and the allele
slugs. Nothing here builds a datastore path by joining strings. Its API was
renamed three times during this work, so verify current signatures rather than
trusting any names quoted in these notes.
