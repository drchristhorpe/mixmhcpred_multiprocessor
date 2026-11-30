# Notes

Working notes from the full-register runs of 2026-11-29: 32 alleles in the
morning, then the remaining 138. The README says how to use the thing; this says
what happened when it was used, what the numbers actually came out at, and which
of the decisions were forced rather than chosen. Kept because the measurements
are expensive to retake and the traps are the sort that produce wrong answers
rather than errors.

The two runs are kept separate below rather than merged, because the difference
between them is itself the most useful measurement here: almost everything that
scales badly in this package scales with the allele count, and one run cannot
show that.

## The first run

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

## The second run

The remaining 138 alleles of `inputs/all_current_alleles.csv` (170 in total: 44
A, 94 B, 32 C), which completes the register for every allele currently in use.

| | |
| --- | --- |
| Alleles predicted | 138 |
| Scores written | 9,691,236,024 |
| Wall clock | 400.2 min (377 prediction, 23 assembly) |
| Throughput | 403,586 scores/s |
| Failures | 0 |
| Shards | 71, plus 29 resumed from before a deliberate stop |
| Strong binders | 85,701,032 |
| Weak binders | 229,872,497 |
| Binder rate | 2.36% |

Delivered state after both runs: 1,190 files — 850 raw (215 GB) and 340 binder
(4.8 GB) — for 170 alleles over 96,948,238 peptides.

52 of the 170 alleles have no fitted motif in MixMHCpred's
`lib/alleles_list.txt`, so their scores are pan-allele extrapolations. They
predict without complaint, which is the point of 3.0, but they are weaker
evidence and **nothing in the delivered parquet records which they are**. A
consumer joining on `allele_slug` cannot currently tell. `resolve_alleles(...)
.trained` is where the distinction lives.

### Verification

The same check as the first run, extended: all 850 raw files match the
register's row count for their length, and the raw total is 16,481,200,460 =
96,948,238 × 170 exactly. Staging cleared to 0 B and no orphaned chunk directory
was left behind.

The two runs' binder rates are the independent check that the 138 new alleles
behave sanely, and they are consistent:

| | alleles | SB | WB | SB+WB |
| --- | --- | --- | --- | --- |
| first run | 32 | 0.749% | 2.079% | **2.827%** |
| second run | 138 | 0.641% | 1.718% | **2.359%** |

Both sit where rank thresholds predict — SB near 0.5%, WB near 2% — so neither
set is drifting. The 138 run slightly lower is consistent with a third of it
being pan-allele extrapolation, whose score distributions are flatter.

Note that the run's own summary line printed **2.11%**, not 2.36%. Both are
right: the printed figure divides by the 9.69e9 scores computed that evening,
while 2.36% divides by the full 13.38e9 the 138 alleles cover, including the 29
shards staged before the stop. A binder rate here is only meaningful next to its
denominator.

## Measurements worth keeping

**Throughput falls 2.5× between 32 and 138 alleles: 1,028,366 scores/s against
403,586.** Not per peptide — per *score*, the unit that was supposed to be
invariant. This is the headline number from having two runs, and it is the one to
check first if a future run is slower than expected.

The cause is that **process startup scales with the allele count**: MixMHCpred
loads a model per allele, measured at 0.81 s each, so a worker costs ~112 s
before scoring anything at 138 alleles against ~0.3 s at one. Scoring itself is
~10 µs per score. Both sides scale with the allele count, so the break-even
cancels to a number of **peptides** alone — about 78,000 per chunk — whatever the
allele count. That is why `MINIMUM_AUTOMATIC_PEPTIDES` exists and why
`CHUNKS_PER_WORKER` is a ceiling rather than a target.

**Chunk sizing, measured on three real register shards at 138 alleles** (~1M
peptides each, all counted toward the run):

| chunks | s/peptide |
| --- | --- |
| 40 | 5.80e-4 |
| 20 | 4.18e-4 |
| 10 | **3.56e-4** |

Monotonic, 1.63× end to end. The full run then came in at 3.22e-4 s/peptide,
slightly better than the calibration. Note what the 1.63× is *not*: eliminating
three of four startup waves should have been nearer 4×, and was not, because
fewer chunks also balance worse — at ten chunks on ten workers the slowest core
gates the shard and there is no tail left to overlap. The remaining startup wave
is irreducible without batching alleles across processes, which is a different
design.

**Assembly runs at about 6 alleles/min** and is I/O-bound on the external NVMe,
not CPU-bound — audibly so, since the fans drop when prediction ends. 23 min for
138 alleles. It is single-pass and does not parallelise, so it is a fixed tax
proportional to the allele count, not to the peptide count.

**Stopping a run is cheap.** Resume reads the disk rather than remembered state,
so a deliberate SIGKILL mid-run cost only the in-flight shard: 2,070 staged files
survived, and the restart skipped 29 of 100 shards outright. This is what makes
it reasonable to interrupt a multi-hour run to test a sizing change.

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
the output has to be checked. The second run's `EXIT=0` was therefore worth
nothing on its own, and the row-count verification is what established it
succeeded. This also bit in the other direction during the work: a hand-run
MixMHCpred invocation that died with `ModuleNotFoundError: No module named
'numpy'` reported success, the real cause being the project venv missing from
`PATH`.

**`tempfile.TemporaryDirectory` with no `dir=` lands on the boot disk.** It
respects `$TMPDIR`, which on macOS is `/var/folders/...`, so a run writing
hundreds of gigabytes to an external volume was churning gigabytes per shard on
the system disk — 313 MB/shard at 32 alleles, 2.0 GB at 138, because the churn
scales with the allele count too. Combined with `main.py` exiting 0, filling the
boot disk would have surfaced as bad data rather than as an error. Chunks now go
inside `config.chunk_root`, which is `working_root` or the output folder. Two
further consequences worth knowing: `TemporaryDirectory` does **not** clean up on
SIGKILL, so a killed run leaves an identifiable `mixmhcpred_chunks_*` orphan
behind; and the fix held across a 6.7 h run writing 215 GB, with `/` free space
unchanged at 39 GiB.

**A floor measured in scores vanishes exactly where it is needed.** The chunk
planner's `MINIMUM_AUTOMATIC_SCORES = 50_000` was meant to stop chunks so small
that startup dominates. Divided by 138 alleles it permits chunks of 362
peptides, so it stopped binding at precisely the allele counts where startup had
become the whole cost — 80% of the first attempt at the second run. It now bounds
chunk *size* only; the piece *count* is bounded in peptides. The general shape of
this error: a floor expressed in the derived quantity loosens as the multiplier
grows, which is backwards whenever the fixed cost grows with the same multiplier.

**Startups run in parallel, one per worker, so splitting work up to `workers`
pieces is free.** Getting this backwards produced two wrong fixes to the planner
before the right one. It is also why a peptide set too small to fill one chunk
per worker should simply run in fewer processes.

**A reciprocal does not share digits with the number it came from.** An early
binder rate taken from a single 9mer shard — the worst case of the worst length —
propagated as "roughly fourteen times the volume" to five places, and no grep for
the original figure would have found any of them. Stating the rate next to the
multiple makes the derivation auditable.

## Where things live

Runs go to `/Volumes/datastore_scratch/new_datastore` via `local_config.json`,
which is gitignored because the datastore root is a property of the machine. The
internal volume has under 10 GiB free and cannot hold a full run — 215 GB raw at
170 alleles, with staging peaking at a further 175 GB before it is cleared.
`proteome_preprocessor/local_config.json`
deliberately still points at the internal copy, so the two can diverge; the
external one is what these predictions were verified against.

`peptide_datastore` owns every datastore path, the shard key and the allele
slugs. Nothing here builds a datastore path by joining strings. Its API was
renamed three times during this work, so verify current signatures rather than
trusting any names quoted in these notes.
