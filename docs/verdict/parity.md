# Verdict: parity with zte

Parity means Rust gives the number the frozen Python system `zte` gave, on the same input. Verdict checks it against
fixtures that `zte`'s own functions wrote. This page says what is compared, what is not, and how to run the same
check on embeddings from the Drive run archive.

Start with [Verdict](README.md) for what a metric with basis is.

- [How the check is built](#how-the-check-is-built)
- [What is compared](#what-is-compared)
- [Tolerances](#tolerances)
- [What is not reproduced](#what-is-not-reproduced)
- [Run it on the fixtures](#run-it-on-the-fixtures)
- [Run it on a Drive export](#run-it-on-a-drive-export)

## How the check is built

```mermaid
flowchart LR
  zte["Python zte<br/>its own functions"] --> gen["tools/verdict-parity/<br/>generate.py"]
  gen --> fx["fixtures: case-*.npz<br/>and expected.json"]
  fx --> test["the-verdict<br/>tests/parity"]
  fx --> cli["the verdict parity"]
```

`generate.py` (`tools/verdict-parity/generate.py`) builds small seeded cases, calls `zte`'s functions on them and
writes every output beside the function, its arguments and the `zte` git commit. It re-implements no metric: each
expected number is a number `zte` returned. It runs inside the `zte` environment and never in CI, like
`tools/baseline`.

The fixtures are committed (`crates/the-verdict/tests/fixtures/parity/`): two `.npz` cases and `expected.json`.

| Case   | Holds                                                                                                            |
| ------ | ---------------------------------------------------------------------------------------------------------------- |
| `main` | 6 subjects, 2 tasks, 40 texts, 196 readings; planted exact duplicates and twin texts; one query with no positive |
| `ties` | 3 subjects, 14 texts, integer-rounded embeddings: many exact ties and many excluded queries                      |

## What is compared

The test reads `expected.json` key by key. A key it does not compare fails the run, so a number cannot be added to
the fixture and forgotten. A missing fixture fails too, since a parity test that can pass by skipping proves nothing.

The command prints the counts:

```sh
cargo test -p the-verdict --test parity -- --nocapture
```

| Section                                                            | Numbers compared | Mismatches |
| ------------------------------------------------------------------ | ---------------- | ---------- |
| `first_hit_under_ties`, 17 hand-made tie cases                     | 114              | 0          |
| `_binom_tail_p` over a grid, and `chance_rank_percentile`          | 916              | 0          |
| `length_oracle` at tolerance 0, 1, 2 and `signature_oracle`        | 268              | 0          |
| `_bootstrap_ci`, 6 vectors, seeds 0 and 7                          | 36               | 0          |
| `cross_subject_holdout_retrieval` and `stratified_retrieval`       | 1,233            | 0          |
| `_rescore_cell`: text gallery and bands, full and subset galleries | 3,480            | 0          |

Every holdout of each case is compared, not only one. The same test passes on one thread
(`RAYON_NUM_THREADS=1`).

## Tolerances

| Number                      | Tolerance                             | Why                                                           |
| --------------------------- | ------------------------------------- | ------------------------------------------------------------- |
| every deterministic number  | 1e-9 relative (1e-15 absolute near 0) | the same arithmetic; only rounding order differs              |
| `top{k}_p` from Rust's rate | 1e-12 absolute                        | Python's `1 - lower sum` keeps about 1e-16 absolute precision |
| bootstrap bounds            | 1e-12 relative                        | numpy's generator is ported; the mean is compared exactly      |

Two notes:

- The bootstrap matches numpy's, not just in distribution. Python draws with PCG64. For parity the crate ports
  numpy's `default_rng` (`SeedSequence`, `PCG64`, `Generator.integers`) and its pairwise sum
  (`crates/the-verdict/src/stats/numpy.rs`, `numpy_bootstrap_ci`), so the same seed gives the same resamples. The
  real metrics use the counter-based generator ([Statistics](statistics.md#the-bootstrap)), which cannot be split
  over threads in numpy's way, so the exact port is for parity only. A test checks that the comparison has teeth: the
  same vectors at level 0.90 against the level 0.95 reference fail all 6 compared bounds.
- `lgamma` is ported from CPython's algorithm, including its fused multiply-add. The reference build contracts
  `a * b + c`. Plain arithmetic was one unit in the last place off at some inputs.

## What is not reproduced

Verdict leaves out three Python conventions on purpose:

- **Zero-scoring of excluded queries.** Python once scored a query with no positive as 0. Verdict excludes and
  counts it ([Galleries](galleries.md#excluded-never-zero)).
- **A floor on another basis.** One old Python table compared an encoder's cell with a text-level oracle. Verdict
  ranks every floor on the score's own gallery. The oracle parity runs on a text gallery where every text is a
  query, the one basis on which those two oracles mean something.
- **f32 similarities.** `stratified_retrieval` computes similarities in f32. Rust uses f64 throughout. On the
  fixtures no rank, tie or exclusion differs. On real data, f32 noise may flip a near-tie in `zte` that Rust will not.

Any Python number measured under the mis-fitted length projection is [stale](../glossary.md#stale)
and is not a target for parity.

## Run it on the fixtures

The `the verdict parity` command finds the reference case by the archive's file name and compares the metrics of
every holdout:

```sh
cargo run -p the-cli -- verdict parity \
  --npz crates/the-verdict/tests/fixtures/parity/case-main.npz \
  --expected crates/the-verdict/tests/fixtures/parity/expected.json
```

It compares top-1, top-5, top-10, MRR, rank percentile, chance top-1, the number of queries and exclusions. It does
this on cross-reader galleries, on the three length bands, and, when the archive has a text table, on text galleries
and their bands. All at 1e-9 relative. It prints the differences and exits with status 1 if there is any. On both
shipped cases it finds none. It cannot pass by comparing nothing: an empty reference, a skipped block, a malformed
entry or a NaN fails it (`crates/the-cli/src/verdict/parity/tests.rs`).

To rewrite the fixtures (only when `zte` or the cases change), run the generator inside the `zte` environment (`$ZTE` is the folder of the `zte` repository):

```sh
cd "$ZTE" && uv run python <workspace>/tools/verdict-parity/generate.py
```

Two runs write identical bytes. The commit of `zte` is recorded in `expected.json`.

## Run it on a Drive export

Real parity needs a checkpoint from the Drive run archive and the ZuCo files it was trained on. No script fetches
them. Put both under the workspace's `res/` (here `res/tmp/parity-real`), then run four steps.

1. Embed the readings with `zte`'s own model code. `export.py` writes the `zte-extract` columns plus `content_id`,
   `n_words` and `word_pieces`. Lower `--batch-size` if the device runs out of memory.

   ```sh
   cd "$ZTE" && uv run python <workspace>/tools/verdict-parity/export.py --ckpt <run>/checkpoints/best.pt \
     --root <zuco1 .mat folder> --cache-dir <cache> --out <run>.npz --device mps --batch-size 8
   ```

2. Score the archive with `zte`'s own functions, and dump the float32 scores its length-banded retrieval ranks.
   `--dims 384` writes a second archive with only the first 384 columns, which is what a factored run scores.

   ```sh
   cd "$ZTE" && uv run python <workspace>/tools/verdict-parity/reference.py --npz <run>.npz \
     --dump-scores <run>.scores.npz
   ```

3. Compare in Rust. With `--scores`, both sides rank the same scores, so every number must agree to 1e-9.

   ```sh
   cargo run --release -p the-cli -- verdict parity --npz <run>.npz --expected <run>.expected.json \
     --scores <run>.scores.npz
   ```

4. Without `--scores`, Rust scores in float64 and `zte`'s banded retrieval in float32. A near-tie can then fall on
   either side of the 1e-6 tie band. `--float32-tolerant` lists those numbers apart, with their largest and median
   relative difference. They measure float32 rounding, not the instrument.

### The gate run

Run `benchmark_eegnet_clip_trval_loZAB_s42` (archive `2026-10-20`, `best.pt`), ZuCo 1.0 SR and NR: 8,400 readings,
768 dimensions, 12 held-out subjects. `zte` commit `ce76397`.

| Archive | Compared | With `--scores` | Without, float32 differences | Largest relative | Median relative |
| --- | --- | --- | --- | --- | --- |
| all 768 columns | 480 | 0 differ | 55 | 8.87e-3 | 7.86e-7 |
| first 384 columns | 480 | 0 differ | 61 | 5.04e-4 | 1.13e-6 |

Every float64 number (cross-subject retrieval, chance, counts, bootstrap, length and piece floors) agrees without
`--scores` too. The run's own `metrics.json` is not comparable number for number: it scored after a whitening fitted on
the train split and a length projection, which an exported archive does not hold.
