# mixmhcpred_multiprocessor

Run MixMHCpred over peptide parquet sets in parallel, from a CLI or a pipeline.

Two steps, each a command and a function:

```
prepare   a FASTA in, one peptide parquet per length out
predict   peptide parquet in, one prediction parquet per length per allele out
```

Deliberately the same shape, the same layout and the same allele slugs as
[netmhcpan_multiprocessor](https://github.com/TheRAFLab/netmhcpan_multiprocessor),
so one pipeline can run both predictors over the same peptide set and put their
outputs side by side.

On a 10-core M4: the whole reviewed human proteome, 8–12mers, **56.1M peptides
against HLA-A\*02:01 in 65 seconds**.

---

## Installing

MixMHCpred itself is not bundled — it is licensed separately and the model is
111 MB. Get it from [GfellerLab/MixMHCpred](https://github.com/GfellerLab/MixMHCpred)
(free for academic use; commercial use needs a licence from the Ludwig
Institute) and unpack it anywhere:

```bash
mkdir -p ~/science/tools/mixmhcpred-3.0
curl -sL https://api.github.com/repos/GfellerLab/MixMHCpred/tarball/v3.0 \
  | tar -xz -C ~/science/tools/mixmhcpred-3.0 --strip-components=1
export MIXMHCPRED=~/science/tools/mixmhcpred-3.0
```

You do **not** need to run its `install_packages` script, and you do not need
MAFFT unless you plan to align novel MHC sequences, which this package does not
do. Then:

```bash
uv sync --extra predictor --extra proteome
```

- `predictor` installs numpy, pandas and scipy — MixMHCpred3.0 is a Python
  program, so its dependencies have to be importable by the interpreter that
  runs it. With this extra, one environment runs both the harness and the
  predictor and there is no second venv to keep in step.
- `proteome` installs polars-bio and shared_helpers, needed only by `prepare`.
  An install that only predicts does not pay for them.

`MIXMHCPRED` should name the **install directory** — the one holding `code/` and
`lib/` — or the `MixMHCpred` wrapper inside it. Both are accepted, as is
`--mixmhcpred`, and a `MixMHCpred` on `PATH` is the last fallback.

Check what was found:

```bash
mixmhcpred-mp alleles --trained-only --search A02
```

---

## Quickstart

The influenza example, end to end:

```bash
# A proteome. Influenza A/Puerto Rico/8/1934 H1N1, 13 proteins, 5,298 residues.
curl -s "https://rest.uniprot.org/uniprotkb/stream?query=proteome:UP000009255&format=fasta" \
  -o influenza_a_pr8_h1n1.fasta

# Every 8-12mer, as one parquet per length.
mixmhcpred-mp prepare \
  --input-path influenza_a_pr8_h1n1.fasta \
  --output-folder peptides/influenza_pr8

# Predict.
mixmhcpred-mp predict \
  --input-folder peptides/influenza_pr8 \
  --output-folder predictions \
  --allele 'HLA-A*02:01'
```

25,905 peptides, 0.5 s. The 9mers come out with 82 strong and 235 weak binders,
and GILGFVFTL — influenza M1 58–66, the best-characterised HLA-A\*02:01 epitope
there is — lands at %Rank 0.035, fifth of 5,194.

The same thing as a function, which is exactly what the CLI calls:

```python
from mixmhcpred_multiprocessor import predict, prepare

prepare(input_path='influenza_a_pr8_h1n1.fasta', output_folder='peptides/influenza_pr8')

result = predict(
    input_folder='peptides/influenza_pr8',
    output_folder='predictions',
    alleles=['HLA-A*02:01'],
)
print(result.peptide_count, 'predictions in', f"{result.elapsed_seconds:.1f}s")
result.frame().write_parquet('run_log.parquet')   # the summary as data
```

Note: `prepare` reads UniProt-style FASTA headers (`>sp|P03485|M1_I34A1 ...`),
taking the accession from the second pipe-separated field. That comes from
shared_helpers, not from here.

---

## Output

```
peptides/<dataset>/<N>mers/<dataset>.parquet
predictions/<allele_slug>/<N>mers/<dataset>.parquet
```

| column | type | |
|---|---|---|
| `allele_slug` | str | `hla_a_02_01` — also the folder name |
| `peptide_sequence` | str | |
| `score_mix` | f64 | MixMHCpred's score: a length-normalised log PWM score, shifted and scaled per allele |
| `rank_mix` | f64 | percentile rank — **the only meaningful cross-allele comparison** |
| `bind_level` | str | `SB`, `WB`, or null. Derived here; see below |

The prediction parquet is in the **same row order** as the peptide parquet it
came from, so the two join positionally as well as on `peptide_sequence`:

```python
import polars as pl
peptides = pl.read_parquet('peptides/influenza_pr8/9mers/influenza_a_pr8_h1n1.parquet')
scores = pl.read_parquet('predictions/hla_a_02_01/9mers/influenza_a_pr8_h1n1.parquet')
both = pl.concat([peptides, scores.drop('peptide_sequence')], how='horizontal')
# -> peptide_sequence, id, start, end, allele_slug, score_mix, rank_mix, bind_level
```

That is load-bearing enough that the runner verifies it per chunk: MixMHCpred
sorts peptides by length internally and sorts them back, and a reordered result
would be entirely self-consistent — the peptide column is its own output — while
silently mismatching the input.

### Two things that are not carried through

**The best-allele columns.** MixMHCpred's table has `Score_bestAllele`,
`BestAllele` and `%Rank_bestAllele`. Within one allele's file they restate that
allele; across files they would describe whichever allele happened to share a
process, which is a chunking decision, not a fact about the peptide. A best
allele over a panel is a `group_by` over the written parquet, and that way it
means the panel:

```python
pl.scan_parquet('predictions/*/9mers/influenza_a_pr8_h1n1.parquet') \
  .group_by('peptide_sequence').agg(pl.all().sort_by('rank_mix').first())
```

**`bind_level` is ours, not MixMHCpred's.** MixMHCpred reports a score and a
rank and does not classify binders. Since the whole point is output that sits
beside netmhcpan_multiprocessor's, `bind_level` is derived from the rank using
netMHCpan's own default thresholds — SB at %Rank ≤ 0.5, WB at ≤ 2.0 — which also
agree with MixMHCpred's papers where they overlap, since those use a 2% rank as
the ligand cutoff. Change them with `--strong-binder-rank` / `--weak-binder-rank`;
every run states what it used.

### Alongside netMHCpan

The slugs are identical by design, so:

```python
mix = pl.read_parquet('predictions/hla_a_02_01/9mers/flu.parquet')
net = pl.read_parquet('netmhcpan/hla_a_02_01/9mers/flu.parquet')
pl.concat([net, mix.drop('allele_slug', 'peptide_sequence')], how='horizontal')
# score_el, rank_el, bind_level, ... , score_mix, rank_mix
```

The `_mix` suffix exists so nothing collides on that join, and so nobody reads a
MixMHCpred score as an eluted-ligand likelihood. `bind_level` does collide —
rename one.

---

## The shared datastore

The folder layout above is this package's own. The other way to run it is
against the **shared peptide datastore**: one deduplicated register of every
peptide in every proteome, protein and variant tier, which the predictors score
and write back into.

```bash
uv sync --extra predictor --extra datastore

mixmhcpred-mp datastore-status                    # what is done, what is not
mixmhcpred-mp datastore --dry-run                 # what a run would cover
mixmhcpred-mp datastore -v                        # run it
mixmhcpred-mp datastore --length 9 --residue S    # one shard
```

```python
from mixmhcpred_multiprocessor import predict_datastore, datastore_status

status = datastore_status('/Volumes/datastore_scratch/new_datastore',
                          'inputs/alleles.csv')
print(status.present, 'of', status.expected, 'shards')

result = predict_datastore(
    '/Volumes/datastore_scratch/new_datastore',
    'inputs/alleles.csv',          # or a list of alleles
    lengths=(8, 9, 10, 11, 12),
    on_shard=lambda shard: print(shard.length, shard.residue, shard.score_count),
)
print(f"{result.score_count:,} scores at {result.scores_per_second:,.0f}/s")
```

The datastore root comes from `config.json`, overridden key by key by
`local_config.json`, which is gitignored because a datastore root is a property
of the machine. That is the same two-file convention `proteome_preprocessor`
uses, so both sides of the datastore are configured the same way.

### Where it writes

```
processed_data/peptides/{length}/{residue}.parquet                   # in, 100 shards

processed_data/predictions/{method}/{allele_slug}__sb.parquet        # out
processed_data/predictions/{method}/{allele_slug}__wb.parquet
raw/predictions/{method}/{allele_slug}/{length}mer.parquet           # out, every score
```

**One file per allele**, not one per shard: the binders for an allele in one
file covering all five lengths and all twenty first residues, and the full score
distribution split only by length, because it is about forty times the size.
Two underscores before `sb`/`wb` because a slug already contains single ones —
`hla_a_01_01_sb` could be read as a slug in its own right.

| | columns |
|---|---|
| raw | `peptide_sequence, peptide_length, allele_slug, score_mix, rank_mix` |
| binders | the same, plus `category` (`sb`/`wb`) |

`peptide_length` is carried even where it is also in the path, so a file is
self-describing once read out and concatenated with others.

Three things worth knowing, each a silent wrong answer rather than an error:

- **The raw file is sorted by `peptide_sequence`; the binder files by
  `(peptide_length, peptide_sequence)`.** The first sort is free — every peptide
  in the `A` shard sorts before every peptide in the `W` shard, so concatenating
  shards in residue order is already sorted. Across lengths it is not, so the
  binder files are sorted explicitly.
- **Allele slugs come from `peptide_datastore`, not from this package.** The two
  agree on every ordinary allele and disagree on expression suffixes — the
  datastore keeps the upper-case letter of `HLA-A*24:02:01:02L`. Using the wrong
  slugger names a null or low-expression allele's file *beside* the right one.
- **`method` is how the datastore names a predictor and version** —
  `mixmhcpred3.0`, matching `netmhcpan4.1`. Changing it writes somewhere else
  rather than overwriting.

#### This is not `peptide_datastore`'s layout

The shared contract's `predictions()` describes a *sharded* path, and these
files are deliberately not that. Two consequences, both real costs rather than
oversights:

- "Which peptides have no score for this allele" is no longer a shard-local
  anti-join against one register shard. It is a scan of one file per allele —
  about 7.5M binder rows, or 19M raw rows per length. Cheap at this size, but
  not the O(shard) the contract was shaped for.
- Adding peptides to the register later means rewriting an allele's whole file
  rather than the one shard the new peptides fall in. Note that this costs no
  extra *bytes*: new peptides from a new proteome or variant tier land across
  all twenty residues, so the sharded layout would rewrite every shard anyway.
  What it costs is **parallelism** — a hundred shards can be written at once and
  one file cannot — and **resumability**, since a failure part-way through one
  7.5M-row file loses more than a failure in one shard.

The register is still read through the contract, and so are the allele slugs.

**The raw files are the record of what has been scored**, which is what makes
re-predicting a delta possible at all. The binder files cannot answer it: a
peptide absent from `hla_a_01_01__sb.parquet` is either unscored or a scored
non-binder, and nothing distinguishes the two. The raw files hold every score
per allele per length, so an anti-join against them is exact. With
`--no-keep-raw` that record does not exist, and the only way to know what has
been scored is to have kept the staging shards.

### Two phases, and why

Prediction and delivery do not want the same unit.

**Prediction goes a shard at a time**, into a staging area under the datastore's
`tmp/`. A prediction is held in memory between being assembled and being
written, so one call covering the whole register for 32 alleles would be asked
to hold three billion rows; one shard for 32 alleles is about 47 million, under
two gigabytes. The loop is what makes the run possible, not merely tidy.

**Assembly** then concatenates those shards into the per-allele files above and
removes the staging area — not before, because an assembly interrupted halfway
has to be resumable from the shards rather than by re-predicting. Nothing is
assembled if any shard failed: a delivered file short by one residue is the one
failure nothing downstream could detect.

Peak disk during a run is therefore about twice the output, ~84 GB for the full
register.

`--keep-staging` keeps the shards afterwards. It is **off by default and rarely
worth it**: the raw files already record every score, so a later delta can be
worked out from delivered output, and 42 GB is a great deal of disk to avoid
under an hour of recompute. It earns its keep in one case — `--no-keep-raw`,
where nothing else records what has been scored.

Resume works at two levels, and both ask the filesystem rather than remembering:
an allele whose delivered files are all present is skipped without starting
MixMHCpred, and within an allele a shard already staged is not predicted again.

Use `--overwrite` after a threshold or predictor change: staleness here is file
existence, so it sees data and not code and will not notice that
`--strong-binder-rank` moved.

### What a whole run costs

Measured, not extrapolated — and measured against a register that will change,
so here is what it was measured against:

| input | value at measurement |
|---|---|
| register | 96,948,238 unique peptides, 8–12mers |
| | 399 proteomes and 3 variant tiers (curated, AF ≥ 1%, AF 0.1–1%) |
| alleles | 32, from `inputs/alleles.csv` |
| total | 96,948,238 × 32 = **3,102,343,616 scores** |
| machine | M4, 10 cores (4 performance, 6 efficiency) |
| thresholds | SB rank ≤ 0.5, WB ≤ 2.0 |

Two lower-frequency variant tiers were costed and deliberately not built; they
would add roughly 285M peptides and so about quadruple everything below. If the
register has grown, the row counts are stale and the rates probably are not —
the per-score and per-peptide figures should survive, since they do not depend
on how many peptides there are.

| | |
|---|---|
| wall clock | **50.3 min**, of which 44.4 min prediction and ~6 min assembly |
| throughput | 1,028,366 scores/s overall; 1,165,156 during prediction |
| raw, every score | **41 GB** (13.5 bytes/row, zstd-9), 160 files |
| binders | **1.0 GB**, 64 files |
| peak disk | ~84 GB, because staging is about the size of raw again |
| binder rate | **2.83%** at rank ≤ 2 (SB 0.75%, WB 2.08%) |

`--no-keep-raw` writes only the binders, for a fortieth of the volume — but read
the note above about the raw files being the record of what has been scored.

#### Binder rate is strongly length-dependent

| len | scores | SB | WB | total |
|---:|---:|---:|---:|---:|
| 8 | 591,368,256 | 0.31% | 1.18% | 1.48% |
| 9 | 608,521,024 | 2.06% | 4.89% | **6.95%** |
| 10 | 622,175,104 | 0.71% | 2.02% | 2.73% |
| 11 | 634,463,136 | 0.49% | 1.56% | 2.05% |
| 12 | 645,816,096 | 0.20% | 0.82% | 1.03% |
| all | 3,102,343,616 | 0.75% | 2.08% | 2.83% |

9mers are **4.7×** the rate of 12mers. They are a peak rather than a point on a
line, so interpolating a 9mer rate from 8mers and 10mers gives ~2.1% against the
measured 6.95% — worth knowing if you are sizing anything from one length.

#### Cost per peptide really is flat in length

| len | scores/s | µs/score |
|---:|---:|---:|
| 8 | 1,179,669 | 0.848 |
| 9 | 1,079,129 | 0.927 |
| 10 | 1,168,623 | 0.856 |
| 11 | 1,206,662 | 0.829 |
| 12 | 1,197,730 | 0.835 |

A **1.12× spread** across 8–12mers, against netMHCpan's ~10× from 9mer to 11mer.
This is the measurement the "no longest-first scheduling" decision rests on, and
it is now taken across all five lengths rather than inferred from 9mers.

---

## Performance, and why the defaults are what they are

MixMHCpred's cost profile is nothing like netMHCpan's, and the defaults differ
accordingly. Measured on a 10-core M4:

- **~0.3 s of startup per process** — interpreter, numpy, pandas, and reading
  PWMs and per-rank tables for seven lengths out of a 111 MB library.
- **~4 µs per peptide per allele** — about 250,000 peptides/s on one
  performance core.
- **Length barely matters.** An 11mer costs about what a 9mer does, where in
  netMHCpan it costs ten times as much. So there is no need to schedule the long
  lengths first.

One startup is therefore worth about 75,000 peptides, which drives both
defaults:

**`--chunk-size 0` (auto).** netMHCpan's 5,000-peptide chunks would spend 94% of
every process starting up. Chunks are sized from the work there is — aiming for
four per worker, floored so a chunk never holds fewer than 50,000 *scores* —
which on 11.25M 9mers over 10 workers picks 281,264. Sweeping by hand:

| chunk size | chunks | seconds |
|---|---|---|
| 100,000 | 113 | 18.3 |
| **281,264 (auto)** | **40** | **13.9** |
| 500,000 | 23 | 13.8 |
| 1,125,056 | 10 | 13.7 |
| 2,812,638 | 4 | 17.8 |

Too small and startup dominates; too few and workers idle. Auto lands within
1.5% of the best.

**`--alleles-per-process 0` (all of them).** Scoring is per allele, so a batch
saves only the startup — but the startup is the whole overhead. An 8-allele
panel over 11.25M 9mers (90M scores):

| alleles/process | seconds |
|---|---|
| 1 | 112.9 |
| 2 | 76.8 |
| **8 (all, default)** | **59.0** |

### Scaling

11.25M 9mers, one allele:

| workers | seconds | peptides/s | speedup |
|---|---|---|---|
| 1 | 53.0 | 212,000 | 1.00× |
| 2 | 29.3 | 384,000 | 1.81× |
| 4 | 18.8 | 599,000 | 2.82× |
| 10 | 13.7 | 821,000 | 3.87× |

It flattens after four because this M4 has four performance cores and six
efficiency cores, and the latter run at roughly a third of the speed. A part
with more performance cores will go further.

### Choosing which cores

**macOS has no CPU affinity API.** There is no `sched_setaffinity`, and
`thread_policy_set(THREAD_AFFINITY_POLICY)` is accepted and ignored on arm64.
Nothing can be pinned to a core or a cluster. The only scheduler lever is
`taskpolicy -c`, which takes `utility`, `background` or `maintenance` — and
every one of them is a *ceiling*. There is no setting that asks for the fast
cores.

So there are two levers, pointing opposite ways:

```bash
mixmhcpred-mp predict ... --workers performance   # keep to the fast cluster
mixmhcpred-mp predict ... --qos background        # keep off it
```

| | workers | seconds | peptides/s |
|---|---|---|---|
| `--workers all` (default) | 10 | 13.4 | 838,000 |
| `--workers performance` | 4 | 17.5 | 641,000 |
| `--qos background` | 10 | 54.1 | 208,000 |

`--workers performance` reads `hw.perflevel0.physicalcpu` — always the fastest
cluster, so it picks up a future part's wider or faster cores without changes —
and runs exactly that many processes at normal priority. Nothing pins them, but
with no more runnable threads than there are performance cores the scheduler has
no reason to spill onto the slow ones, and measurably does not: 77% of the
throughput on 40% of the cores. It is a strong tendency, not a guarantee.

`--qos background` is the inverse: confined to the efficiency cores, about a
quarter of the speed, for a long run that has to share a machine someone is
using. The clamp wins whatever `--workers` says, so the two are alternatives
rather than a pair to combine.

On a machine with one kind of core — any Intel Mac, any Linux box — all three
keywords resolve to every core, so a config using them stays portable.

---

## Alleles

Three spellings of one allele, all accepted, mixed freely:

```
allele number      HLA-A*02:01     what a human writes, and what is reported
MixMHCpred name    A0201           what -a takes, and what names its output columns
allele slug        hla_a_02_01     folder names, and the allele_slug column
```

The slug is always built from the **number**, never from the MixMHCpred name,
which is what keeps `hla_a_02_01` the folder here as well as in
netmhcpan_multiprocessor. Mouse adopts netMHCpan's spelling for the same reason:
`H2-Kb` is reported as `H-2-Kb` and slugs to `h_2_kb`.

**Trained or pan-allelic.** 143 alleles in 3.0 have a fitted motif; the other
~19,000 it accepts have their motif predicted from the binding site sequence,
which is slower and less certain. Both are valid to ask for, and which you got
is reported — in `--verbose`, in `alleles`, and as the `trained` column of
`result.frame()` — rather than left to be discovered later.

Everything is resolved against the install's own lists before a process starts,
so a typo fails in the first second with suggestions, not forty minutes in:

```
MixMHCpred cannot predict the allele 'HLA-A*02:11'.
Did you mean: HLA-A*01:01, HLA-A*02:01, HLA-A*02:05?
```

---

## Settings

Every setting is a CLI option, a config key, and a keyword argument, and they
compose: `--config` under explicit options, keyword arguments over a config
object.

```bash
mixmhcpred-mp predict --config run.toml --allele 'HLA-B*07:02'
```

```toml
# run.toml — one file can hold both commands
mixmhcpred_path = "~/science/tools/mixmhcpred-3.0"
alleles = ["HLA-A*02:01", "HLA-B*07:02"]

[prepare]
input_path = "influenza_a_pr8_h1n1.fasta"
output_folder = "peptides/influenza_pr8"
lengths = [8, 9, 10, 11, 12]

[predict]
input_folder = "peptides/influenza_pr8"
output_folder = "predictions"
workers = "performance"
```

| key | default | |
|---|---|---|
| `input_folder` | — | the peptide set |
| `output_folder` | — | `<output>/<allele_slug>/<N>mers/<dataset>.parquet` |
| `alleles` | — | numbers, MixMHCpred names and/or slugs |
| `lengths` | every length found | 8–14; anything else is refused up front |
| `mixmhcpred_path` | `$MIXMHCPRED`, then `PATH` | the install directory |
| `python_path` | this interpreter | runs MixMHCpred's `code/main.py` |
| `chunk_size` | `0` (auto) | peptides per process |
| `alleles_per_process` | `0` (all) | alleles scored per process |
| `workers` | `all` | a number, or `all` / `performance` / `efficiency` |
| `qos` | unset | `utility` / `background` / `maintenance` |
| `strong_binder_rank` | `0.5` | %Rank for `SB` |
| `weak_binder_rank` | `2.0` | %Rank for `WB` |
| `raw_output_folder` | unset | also keep MixMHCpred's own table |
| `validate_alleles` | `true` | check against the install's lists |
| `overwrite` | `true` | `false` skips runs whose parquet exists |
| `strict` | `false` | `true` stops on the first failure |

Singular aliases (`allele`, `length`, `mixmhcpred`, `python`, `input`) are
accepted; giving both an alias and its own key is an error rather than a
coin toss.

---

## Failures, and resuming

`predict` does not raise for a failed run unless `strict=True`, so one bad
allele does not lose a long run's other results. Each `RunResult` carries its
own `error`, and `--no-overwrite` skips anything already written — so the fix
for a partial run is to run it again:

```bash
mixmhcpred-mp predict ... --no-overwrite
```

Batching happens *after* skipping, so a resumed run fills its processes with the
alleles still missing rather than carrying the gaps.

A failed run deletes its own output path. A stale parquet there would make the
documented positional join silently wrong, and `--no-overwrite` would skip it as
though it held real results.

### Why the return code is not enough

MixMHCpred's `code/main.py` reports every input problem by printing a message and
calling `exit()` with no argument — **status 0, and no output file written**. An
unknown allele, a peptide of the wrong length, a residue outside the twenty, an
empty input: all a clean exit. So the runner's contract is the output file
instead: it must exist, hold one row per peptide, and hold them in the order they
were given. Each of those is a separate check with its own message.

This package also calls `code/main.py` directly rather than going through the
`MixMHCpred` bash wrapper. The wrapper adds flag parsing and then builds its
`python3` call as a string and runs it through `eval`, unquoted — which is why it
refuses a path containing a space, and why its `python3` has to be a second
provisioned environment. Calling the program directly removes both problems.

---

## Tests

```bash
uv run pytest                                           # 175 tests, no MixMHCpred needed
MIXMHCPRED=~/science/tools/mixmhcpred-3.0 uv run pytest  # 190, including the real thing
```

Most of the suite runs against a stand-in predictor that writes the same shaped
table, which is what lets the failure paths be tested at all — a real MixMHCpred
cannot be asked to exit 0 without writing a file, or to return its peptides in
the wrong order.

The tests marked `mixmhcpred` are the ones that would catch a new release
changing its table, arguments or allele naming. The one that matters most scores
the same peptides once in a single process and again split across many, and
requires the two to be identical to the bit — verified here across 11 chunks and
4 alleles against an unchunked reference run, with `max|Δscore| = 0`.

---

## Adding a kind of peptide set, or a place to put predictions

`modes/` is the input half and `destinations/` the output half. Between them,
`predict` reads no files and builds no paths of its own.

A **mode** is a kind of collection (a proteome, an immunopeptidome, a display
screen) and a **source** is a concrete handler for one. Today there are two
pairs, `proteome -> proteome` and `datastore -> datastore`. Add a source object
and one registry entry; the predictor changes not at all.

A **destination** is a place to keep predictions. There are two — a folder tree
and the shared datastore — and they differ in more than the path: in how many
files one prediction becomes, in what "already done" means, and in how a file
gets written. A third is one object implementing three methods.

Neither registry is plugin machinery. There are two of each, and the cost of the
abstraction should stay proportional to that.

---

## Citing

If you publish predictions made with this, cite MixMHCpred, not this harness:

> Tadros et al., *Predicting MHC-I ligands across alleles and species: How far
> can we go?*, bioRxiv (2024). doi:10.1101/2024.05.08.593183

MixMHCpred is free for academic use. Commercial use requires a separate licence
from the Ludwig Institute for Cancer Research.
