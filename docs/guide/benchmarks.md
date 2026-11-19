# Benchmarks

Running the benchmark suites, from the binary or from Cargo. The rest of the commands are in [Usage](usage.md).

There are two ways to run the benchmarks. Both print the same tables. How to read a table is in
[Performance](../design/performance.md).

From the binary, in the store it is given:

```sh
the bench                                # the crate table, then every suite: measured, saved, compared
the bench --suite store                  # one suite; --suite may be repeated
the bench --suite store blake3 publish   # only benchmarks whose name contains "blake3" or "publish"
the bench --quick                        # every benchmark once on tiny inputs; nothing saved
the bench --no-save                      # measure and print; save nothing
the --json bench --suite view            # one JSON document: { "runs": [...], "crates": [...] }
```

From Cargo, one bench target per suite:

```sh
cargo bench -p the-bench                    # every suite
cargo bench -p the-bench --bench store      # one suite, by its name: every suite has a bench target
cargo bench -p the-bench -- blake3          # only benchmarks whose name contains "blake3"
cargo bench -p the-bench -- --no-save       # measure and print; save nothing
cargo bench -p the-bench -- --json          # the report as JSON
cargo bench -p the-bench -- --help          # every option
cargo test  -p the-bench --benches          # a smoke run: each benchmark once, nothing saved

cargo bench -p the-bench --bench corpus -- --corpus zuco1   # build a real dataset in a child process
```

## The suites

Every suite is one name in `ALL` (`crates/the-bench/src/suites/mod.rs`). Each suite's own file lists its benchmarks and
says what each rate counts, for example `crates/the-bench/src/suites/store/mod.rs`.

| Suite     | What it measures                                                                                            |
| --------- | ----------------------------------------------------------------------------------------------------------- |
| `store`   | hashing, keys, publishing, verifying, the file writers and readers, upkeep                                  |
| `formats` | the readers of source formats: MAT v5, MAT v7.3, HDF5 datasets, sample conversion                           |
| `ir`      | THE-IR: writing, opening and reading a recording, the dataset index, the text table                         |
| `ingest`  | the engine on a whole made-up dataset: a first build, a rerun that does nothing, a verify                   |
| `data`    | each dataset adapter on a made-up file, one stage at a time: parse, lowering, digest                        |
| `view`    | the views: epochs under every policy, the NaN scan, masks, splits; built, then found again                  |
| `verdict` | scoring and floors at ZuCo scale: the blocked cosine, the tie kernel, the bootstrap, a floor from the store |
| `corpus`  | a real dataset built from its source folder, in a child process; only with `--corpus <id>`                  |
| `compute` | what a device can do and what warm-up costs                                                                 |
| `nn`      | the models, a stage at a time, and their cost                                                               |
| `feed`    | whether the device ever waits for a batch                                                                   |
| `train`   | a training step composed of parts against one written directly, GradCache, slots, resume                    |
| `weights` | the cost of every weight format, written and read                                                           |
| `runs`    | the journal, segments, the reader and retention                                                             |
| `text`    | tokenising, the BERT forward pass on a tiny fixture, and building targets                                   |

Some suites are not in a plain `the bench`:

| Suite     | Why                                                         | Run it with                                                |
| --------- | ----------------------------------------------------------- | ---------------------------------------------------------- |
| `formats` | it reads files made by test writers, which `the` leaves out | `cargo bench -p the-bench --bench formats`                 |
| `data`    | the same                                                    | `cargo bench -p the-bench --bench data`                    |
| `feed`    | the same                                                    | `cargo bench -p the-bench --bench feed`                    |
| `train`   | the same                                                    | `cargo bench -p the-bench --bench train`                   |
| `runs`    | the same                                                    | `cargo bench -p the-bench --bench runs`                    |
| `corpus`  | it builds a real dataset in child processes                 | `cargo bench -p the-bench --bench corpus -- --corpus <id>` |

`cargo run -p the-cli --features fixtures -- bench` builds a `the` that has the first five too. The other suites
(`store`, `ir`, `ingest`, `view`, `verdict`, `compute`, `nn`, `weights` and `text`) are plain: `the bench` runs them.

## The device and the models

- `THE_DEVICE` picks the device of a full run of the `compute`, `nn` and `weights` suites (`auto` without it). A quick
  run is always on Flex. The `text` suite always runs on Flex.
- The device's [tuning folder](../glossary.md#tuning-folder) is where every host keeps it: in the store's compute
  [local area](../glossary.md#local-area), `<store>/local/compute`. A run with no store keeps it beside its scratch
  folders under `res/`.
- The table's machine line names the accelerator after the cores when the suite ran on one: its backend and device.
  A quick run, and a suite that opens no device, names none. A report from another device on the same host never
  compares with this one.
- `first-step/cold` is the cost of a shape the process has not run yet, not of an empty tuning folder: the runtime
  fixes its tuning folder once per process. Point `THE_STORE` at a new, empty store to start with no tuning state.
- The `compute` suite prints `[exec] masks = "device"` under its table when the device mask source is faster on this
  machine. It is the line to set in a recipe's `[exec]` ([The feed](../compute/feed.md)).
- The `nn` suite times the real blocks of the encoder: `stage/temporal-attention` and `stage/temporal-feed-forward` run
  the two halves of each layer (`RotaryBlock::attention_half`, `RotaryBlock::feed_forward_half`) with the tile's
  dropout in train mode.
- Without `--corpus`, the `nn` suite's window and word lengths come from a synthetic histogram, and the note under its
  table says so, with its quantiles.
- `cargo bench -p the-bench --bench nn -- --corpus <id>` in a full run reads a built dataset's own lengths instead: the
  default recipe's epochs of that dataset, framed and folded, 64 readings spread over its units, each window cut to
  the encoder's `max_tokens * 4` samples (the note says how many were cut). It reads the store the run uses
  (`THE_STORE`, else the workspace's `res/store`) and fails when the dataset is not built there. A quick run ignores
  `--corpus` and says so.
- A host that names Burn's tensor types reaches them as `the::compute::burn`, never through a dependency of its own.

Before its tables, `the bench` prints one row per crate: its phase, whether it is built, and what it holds. So the
crate table never waits for a suite.

A debug build (`cargo run -p the-cli -- bench`) measures a debug build:

- It warns before it starts, and its report says `profile: debug`.
- Its timings are far slower than a release build's. A debug report is compared only with other debug reports.
- To measure, build in release: `cargo run --release -p the-cli -- bench`. For a smoke run, add `--quick`.

## The Python baseline

To compare with the Python `zte`, measure it on the same machine:

```sh
uv run --project ../zte python tools/baseline/profile_python.py --probe all --mat <results*.mat>
# writes res/baseline/python-all-<system>-<arch>.json unless --out says otherwise
```

The `zte` repository is found by `--zte-root`, else `THE_ZTE_ROOT`, else `../zte`.
