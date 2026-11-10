# Examples

Every runnable example in the workspace: 21 Rust programs under `crates/*/examples` and 9 Python scripts under
`bindings/python/examples`, listed from those folders. Each file's top comment (Rust) or docstring (Python) says what
it does, how to run it and what it prints; the purposes below are short forms of those.

"Data" says what an example reads:

| Value       | Means                                                                                                               |
| ----------- | ------------------------------------------------------------------------------------------------------------------- |
| none        | writes its own synthetic input into a temporary folder under `res/tmp`, removed on exit                             |
| fixture     | reads the committed fixture `bindings/python/tests/fixtures/zuco` (two synthetic ZuCo 1.0 files, 6,565 and 5,725 B) |
| optional    | runs on synthetic or fixture input by default; a flag or argument points it at real data                            |
| real        | needs real data in `$THE_DATA/<id>`, else `res/data/<id>` (`the ingest fetch --dataset <id>`), or a built store     |
| scratch dir | a benchmark that needs a directory to write into, given as an argument                                              |

`scripts/check.sh` runs every example marked "check" after `cargo test` (`scripts/check.sh:46-83`), and
`bindings/python/tests/test_examples.py` runs every Python script with no arguments.

- [Rust](#rust)
- [Python](#python)
- [Which one to read first](#which-one-to-read-first)

## Rust

Run from the repository root. Use `--release` for real data: a results file inflates hundreds of MB.

| Crate         | Example            | Purpose                                                                                                                                                                                                       | Data                | check                               | Command                                                                                                         |
| ------------- | ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- | ----------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `the-store`   | `walkthrough`      | the store's life cycle: produce once, hit, stream an array with its hash, survive corruption, pin, collect garbage; asserts each step                                                                         | none                | yes                                 | `cargo run -p the-store --example walkthrough`                                                                  |
| `the-store`   | `fingerprint`      | times `Store::fingerprint` over a directory twice: hash, then cache hit                                                                                                                                       | scratch dir         | no                                  | `cargo run --release -p the-store --example fingerprint -- <store root> <directory>`                            |
| `the-store`   | `npy_throughput`   | streaming an `f32` array through `NpyWriter` (write and hash in one pass) against hashing the file again                                                                                                      | scratch dir         | no                                  | `cargo run --release -p the-store --example npy_throughput -- <scratch dir> [MiB]`                              |
| `the-store`   | `publish_latency`  | `get_or_create` end to end for artifacts shaped like the store's real ones; median and range per shape                                                                                                        | scratch dir         | no                                  | `cargo run --release -p the-store --example publish_latency -- <scratch dir> [repetitions]`                     |
| `the-ir`      | `lower_and_read`   | lower two subjects reading one sentence, index the dataset, read the cross-subject positive back                                                                                                              | none                | yes                                 | `cargo run -p the-ir --example lower_and_read`                                                                  |
| `the-adapter` | `mat_tree`         | the tree of a MAT v5 file (classes, dims, storage, fields), streamed one struct element at a time                                                                                                             | optional            | yes                                 | `cargo run -p the-adapter --example mat_tree [-- <file.mat> --element N --depth N]`                             |
| `the-adapter` | `mat_stream`       | MAT read throughput: parse vs `--inflate-only`, the zlib ceiling                                                                                                                                              | optional            | yes (`--synthetic 2`)               | `cargo run --release -p the-adapter --example mat_stream -- --synthetic 50` or `-- <file.mat> [--inflate-only]` |
| `the-adapter` | `mat73_read`       | open a MAT v7.3 file, read one variable twice, and what `open_with(in_order)` costs in bytes read                                                                                                             | optional            | yes                                 | `cargo run -p the-adapter --example mat73_read [-- <file.mat> --variable NAME]`                                 |
| `the-adapter` | `hdf5_walk`        | the HDF5 under a v7.3 file: superblock, object headers, groups, datasets, layouts, filters, `#refs#`                                                                                                          | optional            | yes                                 | `cargo run -p the-adapter --example hdf5_walk [-- <file> --members N --depth N]`                                |
| `the-ingest`  | `csv_dataset`      | adding a dataset: the smallest complete adapter, built twice (the second build does nothing)                                                                                                                  | none                | yes                                 | `cargo run -p the-ingest --example csv_dataset`                                                                 |
| `the-data`    | `zuco_walkthrough` | a synthetic ZuCo file in the corpus's own format through the engine; every event with its extents' rows, every omission                                                                                       | none                | yes (both)                          | `cargo run -p the-data --example zuco_walkthrough [-- --dataset zuco1\|zuco2]`                                  |
| `the-data`    | `zuco1_l2`         | parse one ZuCo 1.0 file into L2: report, every table with shape and columns, the value tree, the digest, timed                                                                                                | fixture or real     | yes                                 | `cargo run --release -p the-data --example zuco1_l2 [-- --file <path> \| --pinned <unit> \| --l2 <dir>...]`     |
| `the-data`    | `zuco_parity`      | one file's parity check: parse, digest, compare with `tools/parity`'s reference pattern by pattern; exits 1 on failure                                                                                        | fixture or real     | yes                                 | `cargo run --release -p the-data --example zuco_parity [-- --dataset zuco2 --file resultsYAC_NR.mat]`           |
| `the-data`    | `zuco_fixture`     | writes the two committed fixture files byte for byte, with their sizes and BLAKE3                                                                                                                             | none                | yes (`cmp`)                         | `cargo run -p the-data --example zuco_fixture -- <out dir>`                                                     |
| `the-data`    | `ir_matches_l2`    | phase 1's gate: every THE-IR sample of the pinned build equals its L2 value bit for bit (ZuCo 2.0: rounded to single)                                                                                         | real (pinned build) | no                                  | `cargo run --release -p the-data --example ir_matches_l2 [zuco1\|zuco2]`                                        |
| `the`         | `pipeline`         | the whole pipeline through the facade in 8 timed stages: store, source, adapter, build, verify, rebuild, open, read                                                                                           | none                | yes                                 | `cargo run -p the --example pipeline`                                                                           |
| `the`         | `sentence_eeg`     | one sentence of a pinned dataset, logged: its text, its EEG (table, statistics, sparkline), each word's fixation samples                                                                                      | real (pinned build) | no                                  | `cargo run --release -p the --example sentence_eeg [-- --dataset zuco2 --recording 3 --sentence 7]`             |
| `the`         | `epochs`           | every epoch view a pinned dataset allows (each anchor kind, the fixation policies, an onset window): counts, cold and warm times, and every extent epoch checked to be THE-IR's own memory                    | real (pinned build) | no                                  | `cargo run --release -p the --example epochs [-- --dataset zuco2]`                                              |
| `the`         | `masks`            | a pinned dataset's masks per recording, kept apart: units, fixated, with samples, extents lying in another event's samples (excluded or `--keep`), unchecked ones, NaN; `--feature` counts units with a value | real (pinned build) | no                                  | `cargo run --release -p the --example masks [-- --dataset zuco2 --feature TRT]`                                 |
| `the`         | `splits`           | every within-dataset protocol's split of a pinned dataset (`loso`, `loso-stimulus`, `transfer-task`, `enrollment`): folds, units per role, exclusions, near-duplicates, transfer overlap, times               | real (pinned build) | no                                  | `cargo run --release -p the --example splits [-- --dataset zuco2]`                                              |
| `the`         | `progress`         | telemetry as a host installs it: console, progress bar, optional JSON log                                                                                                                                     | none                | no (it only sleeps to show the bar) | `cargo run -p the --example progress [-- -v res/logs/progress.jsonl]`                                           |

`ir_matches_l2` has no `--help`; its only argument is the dataset id.

## Python

Run from `bindings/python` after `uv sync`. Every script takes `--help`, and works in a temporary store unless given
`--root DIR`. The README beside them has the real-data commands
([`bindings/python/examples/README.md`](../bindings/python/examples/README.md)).

| Script               | Purpose                                                                                                                       | Data               | Command                                                             |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------- | ------------------ | ------------------------------------------------------------------- |
| `store_basics.py`    | put bytes, `created` then `hit` for one recipe, read, verify, list, status                                                    | none               | `uv run python examples/store_basics.py`                            |
| `remote_tier.py`     | two stores sharing a remote tier: the second fetches instead of recomputing                                                   | none               | `uv run python examples/remote_tier.py`                             |
| `pins_and_errors.py` | pins against garbage collection; the `StoreError` each refusal raises                                                         | none               | `uv run python examples/pins_and_errors.py`                         |
| `crate_status.py`    | the version and where every crate stands, as `the bench` prints it                                                            | none               | `uv run python examples/crate_status.py`                            |
| `ingest_corpus.py`   | build ZuCo 1.0 once (a rerun hits), read its L2 EEG as memory maps                                                            | optional (fixture) | `uv run python examples/ingest_corpus.py [--corpus DIR --root DIR]` |
| `read_ir.py`         | any dataset as THE-IR: card, capabilities, streams, epochs, texts; never names ZuCo                                           | optional (fixture) | `uv run python examples/read_ir.py [--dataset ID --source DIR]`     |
| `sentence_eeg.py`    | one sentence, logged: its text, its EEG (table, statistics, sparkline), each word's fixation samples; never names ZuCo        | optional (fixture) | `uv run python examples/sentence_eeg.py [--real --dataset ID ...]`  |
| `probe_mat.py`       | one MAT v5 file's header, variables, and every path pattern's classes, dims and counts; a v7.3 file is recognised and refused | optional (fixture) | `uv run python examples/probe_mat.py [<file.mat> --paths N]`        |
| `verify_parity.py`   | `the ingest verify` per unit: each file's agreement with the scipy reader, and the verdict                                    | optional (fixture) | `uv run python examples/verify_parity.py [--real --dataset ID]`     |

## Which one to read first

```mermaid
flowchart LR
  q{"You want to"}
  q -->|"see the whole system"| p["the: pipeline"]
  q -->|"add a dataset"| c["the-ingest: csv_dataset"]
  q -->|"understand ZuCo's parse"| w["the-data: zuco_walkthrough, then zuco1_l2"]
  q -->|"read a file format"| f["the-adapter: mat_tree, hdf5_walk"]
  q -->|"use Python"| py["read_ir.py, then ingest_corpus.py"]
  q -->|"see a sentence and its EEG"| s["the: sentence_eeg, or sentence_eeg.py"]
```

Excerpts of what the self-contained ones print, as run for this page (debug build, `cargo run -q`); `...` marks
lines left out:

```text
$ cargo run -q -p the --example pipeline
[1] store        1.40 ms  0 artifacts, 0 pins in a new store
[2] source       1.37 ms  2 subjects, 176 bytes of .tsv, one reference digest each
[3] adapter      0.10 ms  pipeline-demo discovers S01.tsv (104 B), S02.tsv (72 B)
...

$ cargo run -q -p the-data --example zuco_walkthrough -- --dataset zuco2
zuco2: wrote resultsYAC_NR.mat (12272 bytes)
...
L2 (Double samples): 2 sentences (1 with EEG), 2 words, 21 values; fixation EEG by kind {"other": 1, "own": 1, "slice": 1}
...
  left out: 1296 IR stream values rounded to nearest single from the double samples of L2 (...)

$ cargo run -q -p the-data --example zuco_parity
...
source: 6565 bytes, blake3 278d69314f5926f3
...
pass: 15 of 15 patterns match; our digest JSON is the reference byte for byte
```

Timings vary by machine and run.
