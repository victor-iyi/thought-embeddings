# Views: the same bytes, synthetic datasets and examples

Why a view gives the same files on one thread as on many, the made-up datasets that tests and examples build, and the
examples to run. Read [Views](README.md) first for what a view is and how the views join.

- [The same on one thread as on many](#the-same-on-one-thread-as-on-many)
- [Synthetic datasets](#synthetic-datasets)
- [Examples to run](#examples-to-run)

## The same on one thread as on many

Every view is built on all cores. The bytes it writes do not depend on how many cores there are. One thread and
sixteen threads give the same files, and so the same keys and the same hits.

A test checks this for each view. Each builds the view in a fresh store on a pool of one thread, builds it again on
a larger pool, and compares the content hash of every `view.*` artifact:

| View       | Test                                                                                                               |
| ---------- | ------------------------------------------------------------------------------------------------------------------ |
| epochs     | `crates/the-view/tests/epochs.rs`, `epochs_are_the_same_bytes_on_one_thread_as_on_every_core`                      |
| NaN runs   | `crates/the-view/tests/nan.rs`, `the_runs_are_the_same_bytes_on_one_thread_as_on_every_core`                       |
| masks      | `crates/the-view/tests/masks.rs`, `masks_are_the_same_bytes_on_one_thread_as_on_every_core`                        |
| splits     | `crates/the-view/tests/splits.rs`, `a_split_is_the_same_on_one_thread_as_on_every_core`                            |
| frames     | `crates/the-view/tests/frames.rs`, `fits_resampling_and_batches_are_the_same_bytes_on_one_thread_as_on_every_core` |
| band power | `crates/the-view/tests/band.rs`, `band_power_is_the_same_bytes_on_one_thread_as_on_every_core`                     |

Seeded choices do not depend on the machine either. A split draws its validators and its stimuli from a small
seeded generator that gives the same numbers on every platform (`crates/the-view/src/splits/seeded.rs`, `Seeded`).

## Synthetic datasets

The module `the_view::testing` builds small made-up datasets straight into a store
(`crates/the-view/src/testing/mod.rs`). They name no real dataset. Tests, doctests and examples run on them, so
none of those need any data. The module is compiled only with the crate's `testing` feature.

| Builder                                                               | What it makes                                                                                 |
| --------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `trials`                                                              | cued trials with class labels, continuous 64-channel EEG at 1 kHz, no gaze, three subjects    |
| `trial_cohort`                                                        | `trials` with five subjects: enough for a split                                               |
| `reading`                                                             | two subjects reading three sentences; EEG and gaze at 500 Hz; words fixated 0 to 3 times      |
| `readers`                                                             | six subjects in two tasks, with shared and near-duplicate stimuli: what splits are tested on  |
| `partial_readers`, `shifted_readers`, `odd_readers`, `sparse_readers` | `readers` with one thing changed each                                                         |
| `blocks`                                                              | trials nested in block trials, with NaN samples and one trial with two extents                |
| `dropouts`                                                            | three subjects in two tasks, with NaN in the second and third recordings                      |
| `cohort`                                                              | a reading dataset of any size (`CohortSize`): you choose subjects, sentences, words, channels |

Each builder takes a store and an id, builds the recordings and the index, pins the dataset as that id, and returns
the index key:

```rust,ignore
let root = the_view::testing::tempdir()?;                // a scratch folder under the workspace's res/tmp
let store = the_store::Store::open(root.path())?;
the_view::testing::reading(&store, "reading")?;

let view = the_view::View::open(&store, "reading")?;
```

Two details make the fixtures good test data:

- `tempdir` makes its folder under the workspace's `res/tmp` and removes it when dropped. Nothing is written
  outside `res/`.
- Every sample is a different number for every (recording, row, channel) (`sample` in the same file). So a view
  that reads the wrong row or the wrong channel is caught.

`trials` is shaped unlike a reading dataset: trials, class labels, no gaze, 1 kHz. The epochs, masks and splits tests
run on it, or on `trial_cohort`, as well as on the reading datasets.

## Examples to run

Every example below runs with no arguments on a synthetic dataset and needs no data. It builds the dataset into a
scratch store under `res/tmp` and removes it on exit.

| Command                                           | Shows                                                                |
| ------------------------------------------------- | -------------------------------------------------------------------- |
| `cargo run -p the-view --example fold_to_samples` | the whole join: epochs, masks, a split, and a fold's samples         |
| `cargo run -p the-view --example train_batches`   | a frame in one fold, a z-score and an alignment, packed batches      |
| `cargo run -p the --example epochs`               | every epochs view a dataset allows, timed and checked against THE-IR |
| `cargo run -p the --example masks`                | per recording: units fixated, units with samples, NaN counts         |
| `cargo run -p the --example splits`               | every protocol's split, with its folds, exclusions and skipped folds |
| `cargo run -p the --example sentence_eeg`         | one sentence: its text, its samples, each word's fixations           |
| `cargo run -p the --example pipeline`             | a made-up dataset from source files to epochs, masks and splits      |

The four examples `epochs`, `masks`, `splits` and `sentence_eeg` also run on a real dataset. Build it first, then
name it:

```sh
cargo run -p the-cli -- ingest build --dataset zuco1
cargo run --release -p the --example epochs -- --dataset zuco1
```

With `--dataset` they open the workspace's own store, as the `the` binary does
(`crates/the/examples/common/mod.rs`, `Common`).

| Example        | Its own flags                                                                |
| -------------- | ---------------------------------------------------------------------------- |
| `epochs`       | `--stream NAME`, `--no-check`                                                |
| `masks`        | `--stream NAME`, `--task NAME` (repeatable), `--feature NAME`, `--keep`      |
| `splits`       | `--seed N`                                                                   |
| `sentence_eeg` | `--recording N`, `--sentence N`, `--stream NAME`, `--channels N`, `--rows N` |

All four also take `-v`, `-q` and `--help`. `--stream` defaults to the dataset's one neural stream.

The `pipeline` example takes no arguments. Its stages 9 to 11 are the views: one epoch per sentence, the masks over
them, and leave-one-subject-out folds (`crates/the/examples/pipeline/main.rs`, `views`).

Run an example twice against a real dataset to see the hits. The first run builds each view. The second run finds
it: the outcome it logs changes from created to hit.

