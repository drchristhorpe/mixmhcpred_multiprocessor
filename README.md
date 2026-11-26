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

## Adding a kind of peptide set

`modes/` is the only part a new input touches. A mode is a kind of collection
(a proteome, an immunopeptidome, a display screen); a source is a concrete
handler for one. Today there is one pair, `proteome -> proteome`. Add a source
object and one registry entry; the predictor changes not at all.

---

## Citing

If you publish predictions made with this, cite MixMHCpred, not this harness:

> Tadros et al., *Predicting MHC-I ligands across alleles and species: How far
> can we go?*, bioRxiv (2024). doi:10.1101/2024.05.08.593183

MixMHCpred is free for academic use. Commercial use requires a separate licence
from the Ludwig Institute for Cancer Research.
