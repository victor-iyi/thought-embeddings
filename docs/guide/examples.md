# Examples

Every runnable example in the workspace: 41 Rust programs under `crates/*/examples` and 21 Python scripts under
`bindings/python/examples`. Each file starts with a comment that says what it does and how to run it. The lines below
are short forms of those comments.

- [Which one to read first](#which-one-to-read-first)
- [How to read the tables](#how-to-read-the-tables)
- [Rust](#rust)
- [Python](#python)

## Which one to read first

```mermaid
flowchart LR
  q{"You want to"}
  q -->|"see the whole system"| p["the: pipeline"]
  q -->|"understand the store"| st["the-store: walkthrough"]
  q -->|"add a dataset"| c["the-ingest: csv_dataset"]
  q -->|"go from a dataset to training samples"| v["the-view: fold_to_samples"]
  q -->|"feed a model batches"| tb["the-view: train_batches"]
  q -->|"score embeddings"| vg["the-verdict: reading_gallery"]
  q -->|"understand ZuCo's parse"| w["the-data: zuco_walkthrough"]
  q -->|"read a file format"| f["the-adapter: mat_tree, hdf5_walk"]
  q -->|"use Python"| py["read_ir.py"]
  q -->|"train a run"| tr["the-train: scratch_run"]
  q -->|"try the commands"| dw["the: demo_workspace"]
  q -->|"see the dashboard"| ds["the-dash: serve_synthetic"]
```

## How to read the tables

**Every example runs with no arguments, except one, and ends by itself.** `ir_matches_l2` needs a dataset you have
built. All the others make their own small input, or read a small file that is committed to the repository. So they
need no dataset and no download:

```sh
cargo run -p <crate> --example <name>
```

**Check** says whether `scripts/check.sh` runs the example after the tests.

An example that can also read real data says so under its table. Real data lives in `res/data/<id>`
(`the ingest fetch --dataset <id>` downloads it), and a built dataset lives in the store
(`the ingest build --dataset <id>`). Use `--release` for real data.

Scratch files go to a temporary folder under the workspace's `res/tmp` and are removed when the example ends.

## Rust

Run these from anywhere inside the workspace.

### Start here

| Example    | Crate | What it shows                                                    | Check |
| ---------- | ----- | ---------------------------------------------------------------- | ----- |
| `pipeline` | `the` | a made-up dataset through all eleven stages, from files to views | yes   |

```sh
cargo run -p the --example pipeline
```

The stages are: store, source, adapter, build, verify, rebuild, open, read, epochs, masks, splits. Each prints what
it made and how long it took.

### The store

| Example        | Crate       | What it shows                                                           | Check |
| -------------- | ----------- | ----------------------------------------------------------------------- | ----- |
| `walkthrough`  | `the-store` | produce once, hit, hash while writing, survive corruption, pin, collect | yes   |
| `resume`       | `the-store` | a job cut off half way: the rerun makes only the missing units          | yes   |
| `early_cutoff` | `the-store` | work that reads one group of files is not redone when another changes   | yes   |

```sh
cargo run -p the-store --example walkthrough
cargo run -p the-store --example resume
cargo run -p the-store --example early_cutoff
```

### THE-IR

| Example          | Crate    | What it shows                                                        | Check |
| ---------------- | -------- | -------------------------------------------------------------------- | ----- |
| `lower_and_read` | `the-ir` | two subjects read one sentence; a join on a text id finds the pair   | yes   |
| `adopt_part`     | `the-ir` | a recording takes a whole file of samples without writing them again | yes   |
| `stream_span`    | `the-ir` | one long span written block by block, never held in memory whole     | yes   |

```sh
cargo run -p the-ir --example lower_and_read
cargo run -p the-ir --example adopt_part
cargo run -p the-ir --example stream_span
```

### Adding a dataset

| Example        | Crate        | What it shows                                                             | Check |
| -------------- | ------------ | ------------------------------------------------------------------------- | ----- |
| `csv_dataset`  | `the-ingest` | the smallest complete adapter, built twice; the second build does nothing | yes   |
| `resume_build` | `the-ingest` | a build cancelled while it runs; the next build does only the rest        | yes   |

```sh
cargo run -p the-ingest --example csv_dataset
cargo run -p the-ingest --example resume_build
```

`pipeline`, above, has an adapter with a native parse and a parity check
(`crates/the/examples/pipeline/dataset.rs`).

### Views

What a view is, and what each one stores: [Views](../views/README.md).

| Example           | Crate      | What it shows                                                           | Check |
| ----------------- | ---------- | ----------------------------------------------------------------------- | ----- |
| `fold_to_samples` | `the-view` | epochs, masks, a split, and the join from a fold to its samples         | yes   |
| `train_batches`   | `the-view` | a frame in one fold, a fitted z-score and alignment, packed batches     | yes   |
| `epochs`          | `the`      | every epoch view a dataset allows: built, timed, checked against THE-IR | yes   |
| `masks`           | `the`      | per recording: units fixated, units with samples, where samples are NaN | yes   |
| `splits`          | `the`      | every within-dataset split: folds, units per role, exclusions           | yes   |
| `sentence_eeg`    | `the`      | one sentence: its text, its signal, each word's fixation samples        | yes   |

```sh
cargo run -p the-view --example fold_to_samples
cargo run -p the-view --example train_batches
cargo run -p the --example epochs
cargo run -p the --example masks
cargo run -p the --example splits
cargo run -p the --example sentence_eeg
```

With no arguments the four `the` examples build a small made-up dataset in a scratch store. To use a dataset you
built, add `--dataset`:

```sh
cargo run --release -p the --example epochs -- --dataset zuco2
cargo run --release -p the --example masks -- --dataset zuco2 --feature TRT
cargo run --release -p the --example splits -- --dataset zuco2
cargo run --release -p the --example sentence_eeg -- --dataset zuco2 --recording 3 --sentence 7
```

More flags: `masks` takes `--task NAME` and `--keep`. `epochs`, `masks` and `sentence_eeg` take `--stream NAME`;
without it they use the dataset's neural stream. `--help` lists them all.

### Verdict

What a score carries, and what a floor is: [Verdict](../verdict/README.md).

| Example           | Crate         | What it shows                                                                              | Check |
| ----------------- | ------------- | ------------------------------------------------------------------------------------------ | ----- |
| `trial_gallery`   | `the-verdict` | a KaraOne-shaped trial dataset: a held-out subject scored; length floors sit at chance     | yes   |
| `reading_gallery` | `the-verdict` | a leave-one-subject-out reading gallery with floors kept in the store: the rerun finds all | yes   |

```sh
cargo run -p the-verdict --example trial_gallery
cargo run -p the-verdict --example reading_gallery
```

Both build a made-up dataset in a throwaway store, take no arguments and assert what they print. `reading_gallery` ranks
its floors twice. The second pass finds every floor in the store. The summary it prints carries the basis of every fold. `the verdict floors` does the same on a dataset
you built ([Floors](../verdict/floors.md#what-the-floors-score-on-zuco)).

### ZuCo

| Example            | Crate      | What it shows                                                      | Check |
| ------------------ | ---------- | ------------------------------------------------------------------ | ----- |
| `zuco_walkthrough` | `the-data` | a tiny made-up ZuCo file: written, built, read back, checked       | yes   |
| `zuco1_l2`         | `the-data` | one file parsed into L2: report, tables, value tree, digest        | yes   |
| `zuco_parity`      | `the-data` | one file's parity check, pattern by pattern; exits 1 on a mismatch | yes   |
| `ir_matches_l2`    | `the-data` | every THE-IR sample of a built dataset equals the value L2 holds   | no    |

```sh
cargo run -p the-data --example zuco_walkthrough                      # ZuCo 1.0's format
cargo run -p the-data --example zuco_walkthrough -- --dataset zuco2   # ZuCo 2.0's format
cargo run -p the-data --example zuco1_l2
cargo run -p the-data --example zuco_parity
```

On real data:

```sh
cargo run --release -p the-data --example zuco1_l2 -- --file "res/data/zuco1/Matlab files/resultsZAB_NR.mat"
cargo run --release -p the-data --example zuco1_l2 -- --l2 <artifact dir>...
cargo run --release -p the-data --example zuco_parity -- --dataset zuco2 --file resultsYAC_NR.mat
cargo run --release -p the-data --example ir_matches_l2 -- zuco2
```

- `scripts/check.sh` runs `zuco_walkthrough` for both formats.
- `zuco1_l2` and `zuco_parity` read a committed file of a few kilobytes when given no arguments
  (`bindings/python/tests/fixtures/zuco`).
- `zuco1_l2 --l2` skips the parse. It only digests L2 folders that already exist, and times each.
- `ir_matches_l2` needs `the ingest build --dataset <id>` first. It keeps each recording's verdict in the store, so
  a second run reads no sample, and an interrupted run carries on where it stopped. The same check runs on made-up
  data as the last step of `zuco_walkthrough`.

### File formats

| Example      | Crate         | What it shows                                                      | Check |
| ------------ | ------------- | ------------------------------------------------------------------ | ----- |
| `mat_tree`   | `the-adapter` | the tree of a MAT v5 file: classes, dims, storage, fields          | yes   |
| `mat_stream` | `the-adapter` | a MAT v5 file streamed, and its speed against plain inflate        | yes   |
| `mat73_read` | `the-adapter` | a MAT v7.3 file read in order and out of order: bytes read, time   | yes   |
| `hdf5_walk`  | `the-adapter` | the HDF5 inside a v7.3 file: superblock, groups, datasets, filters | yes   |

```sh
cargo run -p the-adapter --example mat_tree
cargo run -p the-adapter --example mat_stream
cargo run -p the-adapter --example mat73_read
cargo run -p the-adapter --example hdf5_walk
```

With no arguments each one builds a small file in memory. `scripts/check.sh` runs `mat_stream` with
`--synthetic 2`. On a real file:

```sh
cargo run --release -p the-adapter --example mat_tree -- <file.mat> --element 2 --depth 2
cargo run --release -p the-adapter --example mat_stream -- <file.mat> [--inflate-only]
cargo run --release -p the-adapter --example mat_stream -- --synthetic 50
cargo run --release -p the-adapter --example mat73_read -- <file.mat> --variable sentenceData
cargo run --release -p the-adapter --example hdf5_walk -- <file> --members 20 --depth 6
```

### Compute, models and text

How a device is picked, what the encoder costs, how weights are written, and how a text encoder is used. None needs
a dataset or a download.

| Example             | Crate         | What it shows                                                                                         | Check |
| ------------------- | ------------- | ----------------------------------------------------------------------------------------------------- | ----- |
| `devices`           | `the-compute` | the devices this build can use, which one `auto` picks, and which precisions each accepts or refuses  | yes   |
| `cost`              | `the-nn`      | the default encoder's parameters by module and its multiply-adds over a length histogram, from closed forms alone | yes |
| `encoder_shapes`    | `the-nn`      | the shape after every stage of the encoder for one synthetic tile on Flex                             | yes   |
| `weight_formats`    | `the-nn`      | one module's weights written in every container, read back, with size and whether the weights digest survived | yes |
| `tiny_text_targets` | `the-text`    | text targets for a synthetic dataset's sentences with the tiny test encoder, as a host does: registry entry, files added to a scratch store, then the provider | yes |
| `inspect`           | `the-formats` | a weight file of any container inspected without a tensor library; with no path it writes a small safetensors file and inspects that | yes |

```sh
cargo run -p the-compute --example devices
cargo run -p the-nn --example cost
cargo run -p the-nn --example encoder_shapes
cargo run -p the-nn --example weight_formats
cargo run -p the-text --example tiny_text_targets
cargo run -p the-formats --example inspect [-- PATH]
```

### The trainer

Training, runs and the dashboard. Each one makes a scratch store under the workspace's `res/tmp` and removes it when it
ends. [Training](../training/README.md), [Runs](../runs/README.md) and [The dashboard](../dashboard/README.md) explain them.

| Example          | Crate        | What it shows                                                                                                  | Check |
| ---------------- | ------------ | -------------------------------------------------------------------------------------------------------------- | ----- |
| `scratch_run`    | `the-train`  | one scratch recipe trained on synthetic data, its held-out report with basis and floors, then both calls again as store hits | yes |
| `swap_a_part`    | `the-train`  | one recipe change at a time: which run key and which input keys move, and which stay                           | yes   |
| `pause_resume`   | `the-train`  | a run paused at its third update and resumed; it ends on the same weights and selection as an uninterrupted run | yes  |
| `bandit`         | `the-train`  | a two-armed bandit with an epsilon-greedy policy through the same lifecycle (states, evaluations, the record), then its events read back | yes |
| `read_events`    | `the-runs`   | a synthetic run whose first attempt crashes: where each line came from and which lines were done again         | yes   |
| `serve_synthetic` | `the-dash`   | synthetic runs of every state served on the dashboard; with no argument it asks itself one question and leaves | yes   |

```sh
cargo run -p the-train --features testing --example scratch_run
cargo run -p the-train --features testing --example swap_a_part
cargo run -p the-train --features testing --example pause_resume
cargo run -p the-train --features testing --example bandit
cargo run -p the-runs --example read_events
cargo run -p the-dash --example serve_synthetic
```

`serve_synthetic` also takes `--serve` (stay up on port 7878; `--port N`, or `THE_DASH_BIND`), `--crash-after SECONDS`
(the live run crashes once and its next attempt resumes it) and `--snapshot FILE` (write the finished plan `berger`
as one offline HTML file and leave).

### The demo workspace

| Example          | Crate | What it shows                                                                                                      | Check |
| ---------------- | ----- | ------------------------------------------------------------------------------------------------------------------ | ----- |
| `demo_workspace` | `the` | writes the [demo workspace](../glossary.md#demo-workspace) (catalogue, two recipes, the tiny text encoder's registry and files, the synthetic datasets `demo` and `demo-trials`) and prints the commands to try in it | yes |

```sh
cargo run -p the --example demo_workspace -- res/demo
```

With no argument it writes into a temporary folder, prints the same and removes it. It warns when the shell exports
`THE_STORE`. [First run](first-run.md) uses the workspace it writes.

### Tools and timing

These are not lessons. One times a stage, one makes a test file, one shows a progress bar. `scripts/check.sh` runs
`zuco_fixture` with an output folder and compares the files it writes.

| Example           | Crate      | What it does                                                      | Check |
| ----------------- | ---------- | ----------------------------------------------------------------- | ----- |
| `open_throughput` | `the-ir`   | times each stage of opening a recording, at four sizes            | no    |
| `zuco_fixture`    | `the-data` | builds the two committed test files and checks them byte for byte | yes   |
| `progress`        | `the`      | the console, a progress bar and an optional JSON log              | no    |

```sh
cargo run --release -p the-ir --example open_throughput -- [events ...]
cargo run -p the-data --example zuco_fixture [-- <out dir>]
cargo run -p the --example progress [-- -v res/logs/progress.jsonl]
```

For timings that are saved and compared from run to run, use the benchmarks instead:
[Performance](../design/performance.md).

## Python

Run these from `bindings/python` after `uv sync`:

```sh
uv run python examples/<script>
```

Every script runs with no arguments, in a temporary store, and takes `--help`.
`bindings/python/tests/test_examples.py` runs them all that way. The page beside the scripts has the commands for
real data: [`bindings/python/examples/README.md`](../../bindings/python/examples/README.md).

| Script               | What it shows                                                              | Optional arguments          |
| -------------------- | -------------------------------------------------------------------------- | --------------------------- |
| `store_basics.py`    | put bytes, `created` then `hit` for one recipe, read, verify, pin, count   | `--root DIR`                |
| `remote_tier.py`     | two stores share a remote tier: the second fetches, it does not recompute  | `--root DIR`                |
| `pins_and_errors.py` | pin an artifact by name; the `StoreError` each refused call raises         | `--root DIR`                |
| `crate_status.py`    | the version, and where every crate stands                                  | none                        |
| `train_batches.py`   | a frame in one fold, a z-score and an alignment, batches as NumPy views    | none                        |
| `verdict_scorecard.py` | an `.npz` of embeddings scored: interval, chance, basis and floors, LOSO | `--noise X --resamples N`   |
| `devices.py` | which devices this build can open, how a device is named, what a refused name says | `--device NAME` |
| `encoder_cost.py` | a recipe's parameters module by module and a batch's multiply-adds, from closed forms | none |
| `weight_formats.py` | the weight containers as data, a safetensors file inspected and read back as arrays | none |
| `train_scratch.py` | a recipe outside the catalogue trained on one fold, its held-out score printed with its basis | `--held-out S` |
| `swap_a_part.py` | one recipe field swapped (`loss.band`): a second run with its own key, both scored | none |
| `watch_a_run.py` | a run started without waiting, its loss followed as it trains, then paused, resumed and stopped | `--lines N` |
| `read_a_run.py` | a finished run read back: listing, events by kind, a curve, validation and held-out cards, lineage | none |
| `log_to_tensorboard.py` | a run's events written as a TensorBoard event file, CSV and JSON from the store | `--out DIR` |
| `dashboard_snapshot.py` | the dashboard served from Python and stopped, and a plan's snapshot as one offline HTML file | `--serve`, `--out FILE` |
| `text_targets.py` | text targets of a demo dataset: built once, found after, a text embedded by hand | none |
| `ingest_corpus.py`   | build ZuCo 1.0 once (a rerun hits), read its L2 EEG without copying        | `--corpus DIR --root DIR`   |
| `read_ir.py`         | any dataset as THE-IR: card, capabilities, streams, epochs, texts          | `--dataset ID --source DIR` |
| `sentence_eeg.py`    | one sentence: its text, its signal, each word's fixation samples           | `--real --dataset ID`       |
| `probe_mat.py`       | one MAT v5 file's header, variables and field paths; v7.3 is refused       | `<file.mat> --paths N`      |
| `verify_parity.py`   | the parity check per file, and the verdict, as `the ingest verify` does it | `--real --dataset ID`       |

The last five read a small committed ZuCo-shaped dataset unless a flag points them at real data.
