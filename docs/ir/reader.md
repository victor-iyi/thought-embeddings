# THE-IR: a complete reader

A whole program that reads a [recording](../glossary.md#recording), what opening one costs, the same read from
Python, and the examples to run. Read [THE-IR: writing and reading](api.md) first for the calls this page uses.

- [A complete reader](#a-complete-reader)
- [What an open costs](#what-an-open-costs)
- [From Python](#from-python)
- [Examples to run](#examples-to-run)

## A complete reader

This program opens the pinned `zuco1` dataset, opens its first recording and reads the EEG of one sentence. Build
the dataset first with `cargo run -p the-cli -- ingest build --dataset zuco1`.

```rust,no_run
use the::ir::layout::{event, extent};
use the::ir::{Dataset, EventKind};

fn main() -> Result<(), Box<dyn std::error::Error>> {
  // The store the `the` binary uses: `THE_STORE`, else `res/store` in the workspace.
  let store = the::open_store()?;

  // The pin `dataset.zuco1` names the index. `None` means the dataset was never built here.
  let Some((key, dataset)) = Dataset::pinned(&store, "zuco1")? else {
    return Err("zuco1 is not built: run `the ingest build --dataset zuco1`".into());
  };

  let index = dataset.index();

  println!(
    "{key}: {} recordings, {} subjects, texts {:?}",
    index.recordings.len(),
    index.subjects.len(),
    index.texts
  );

  // Opening a recording maps its tables and checks them. No sample is copied.
  let recording = dataset.recording(&store, &index.recordings[0])?;
  let eeg = recording.stream_index("eeg").ok_or("no eeg stream")?;
  let channels = recording.streams()[eeg].meta.montage.channels.len();
  let events = recording.events()?;

  // The first extent on the EEG stream that belongs to a sentence event.
  let sentence = recording
    .extents()?
    .iter()
    .find(|row| extent::stream(row) == eeg && event::kind(&events[extent::event(row)]) == Some(EventKind::Sentence))
    .ok_or("no sentence on the eeg stream")?;

  // A slice of the memory-mapped part file: rows x channels, row after row.
  let samples = recording.extent_samples(sentence)?;

  println!(
    "{}: first sentence is {} rows x {channels} channels",
    recording.meta().id.subject,
    samples.len() / channels
  );

  Ok(())
}
```

It prints the index artifact's key, the dataset's counts, and the size of the first sentence of the first
recording. The numbers depend on the dataset you built, so none are quoted here.

The stream is named `eeg` here because ZuCo calls it that. Code that must work on any dataset asks the view for the
name instead: `View::stream(StreamKind::Neural)` ([Views](../views/README.md)).

## What an open costs

`Recording::open` and `Dataset::open` map files and check rows. They read no sample. The check is one pass over the
tables.

A small table is checked on the calling thread. A large one is checked on every core:

| What                       | Goes parallel from | Constant                                          |
| -------------------------- | ------------------ | ------------------------------------------------- |
| event rows and extent rows | 4,096 rows         | `PARALLEL_ROWS` in `crates/the-ir/src/tables.rs`  |
| text units                 | 512 units          | `PARALLEL_TEXTS` in `crates/the-ir/src/tables.rs` |

The error is the same for any number of threads: the lowest failing row wins.

One rule follows from this. `Recording::open`, `Dataset::open` and `TextTable::read` use the thread pool. Call
them from a pool worker only while you hold no lock. A worker that waits for the check may be handed other work of
the same pool. If that work needs your lock, it waits for ever.

To see the time of each stage of an open on your machine, at several sizes:

```sh
cargo run --release -p the-ir --example open_throughput
```

## From Python

The Python package reads the same files with NumPy ([Python](../guide/python.md)):

```python
import the

dataset = the.ir.dataset(the.Store(), 'zuco1')   # None if it was never built
recording = dataset.recording(0)

for event, samples in recording.epochs('fixation', 'eeg'):
    print(event, samples.shape)                  # (rows, channels)
```

`Recording.epochs` yields each event's samples as a read-only view of the memory map
(`bindings/python/python/thought_embeddings/ir/recording.py`). An event stored in several extents is joined end to
end, which is a copy.

These per-recording epochs are not the views of [Views](../views/README.md). Python reads those through
`thought_embeddings.view` ([Frames, fits and batches](../views/frames.md#python)).

## Examples to run

All four need no data. Each writes into a temporary folder under the workspace's `res/tmp` and removes it on exit.

| Command                                                   | Shows                                                     |
| --------------------------------------------------------- | --------------------------------------------------------- |
| `cargo run -p the-ir --example lower_and_read`            | two subjects, one sentence, the index, and the join by id |
| `cargo run -p the-ir --example adopt_part`                | taking a file of samples whole as a part                  |
| `cargo run -p the-ir --example stream_span`               | writing one long span in pieces                           |
| `cargo run --release -p the-ir --example open_throughput` | the time of each stage of `Recording::open`               |

`lower_and_read` prints five numbered steps: the dataset, each subject's recording (created, then found again),
the capabilities, a requirement the dataset does not meet, and the same sentence id for both subjects.

Tests and doctests use small ready-made recordings from `the_ir::testing` (`crates/the-ir/src/testing.rs`). The
module is compiled only with the crate's `testing` feature.
