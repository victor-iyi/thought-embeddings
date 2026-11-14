# THE-IR: writing and reading

This page shows the code that writes a [recording](../glossary.md#recording) and the code that reads one back. Read
[THE-IR](README.md) first for the ideas. The file layouts are in [THE-IR: the files](files.md).

- [Writing a recording](#writing-a-recording)
- [Building the dataset index](#building-the-dataset-index)
- [Reading](#reading)
- [A complete reader](#a-complete-reader)
- [What an open costs](#what-an-open-costs)
- [From Python](#from-python)
- [Examples to run](#examples-to-run)

## Writing a recording

A `RecordingWriter` writes one recording into a folder (`crates/the-ir/src/recording/writer/mod.rs`). An adapter
calls it from inside a store producer, so the folder is the store's [staging](../glossary.md#staging) folder.

The writer checks every rule as each thing is added. A call that would break a rule returns an error, at that
call.

| Step | Call                                                           | What it does                                                  |
| ---- | -------------------------------------------------------------- | ------------------------------------------------------------- |
| 1    | `RecordingWriter::create(dir, id, form, provenance, features)` | starts a recording; `features` names the feature columns      |
| 2    | `add_stream(name, kind, rate_hz, rate_source, montage)`        | adds a stream and returns its `StreamId`                      |
| 3    | `append_span(stream, samples, start_ns)`                       | writes one span from a slice of samples; returns its `SpanId` |
| 3    | `begin_span(stream, start_ns)`, then `write`, `finish`         | writes one long span piece by piece                           |
| 3    | `adopt_part(stream, source, entry)`, then `add_span`           | takes a file of samples whole, then lays spans over it        |
| 4    | `text(level, text)`                                            | registers a text and returns its `ContentId`                  |
| 5    | `add_event(event)`                                             | adds an event and returns its `EventId` (its row)             |
| 6    | `add_extent(event, stream, span, onset, duration)`             | places the event on rows of a span                            |
| 7    | `set_feature(event, feature, value)`                           | sets one feature value; unset values stay NaN                 |
| 8    | `finish()`                                                     | writes the tables and `recording.json`                        |

Samples go to disk as they are added. The event, extent, feature and text tables are held in memory until
`finish`.

The smallest recording, one sentence over 100 rows of two channels:

```rust,ignore
use the_ir::{
  Channel, ChannelKind, Event, EventKind, Level, Montage, Provenance, RecordingId, RecordingWriter, SignalForm,
  StreamKind, Unit,
};

let id = RecordingId::new("demo", "S01", "reading");
let provenance = Provenance::new("the_data::demo", 1, "S01.mat");
let mut writer = RecordingWriter::create(dir, id, SignalForm::Continuous, provenance, vec![])?;

let channels = ["Cz", "Pz"].map(|name| Channel::new(name, ChannelKind::Eeg, Unit::Microvolt)).into();
let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "declared", Montage::new("two", channels))?;

// Two channels, so 200 values are 100 rows. `None`: the source does not say when the span began.
let span = writer.append_span(eeg, &[0.0; 2 * 100], None)?;

let text = writer.text(Level::Sentence, "The cat sat.")?;
let sentence = writer.add_event(Event { text: Some(text), ..Event::new(EventKind::Sentence) })?;
writer.add_extent(sentence, eeg, span, 0, 100)?;

let (meta, entries) = writer.finish()?;
```

The crate docs in `crates/the-ir/src/lib.rs` open with a fuller version of this block. It is compiled and run as a
test, and it reads the recording back.

Things to know:

- **Start small, then set fields.** `RecordingId::new`, `Provenance::new`, `Montage::new`, `Channel::new` and
  `Event::new` fill in the common case. Set any other field with struct update syntax, as `Event { .. }` does above.
- **Parents first.** An event's parent must already be added. Its texts must already be registered with `text`.
- **A long span never has to be in memory.** `begin_span` returns a `SpanWriter`
  (`crates/the-ir/src/recording/writer/written.rs`). Each `write` sends a piece straight to disk. `finish` records
  the span. If a span is begun and never finished, `RecordingWriter::finish` refuses the whole recording.
- **A known start time is never negative.** `start_ns` is `Some(nanoseconds)` or `None`.
- **`finish` returns the file entries.** There is one [file entry](../glossary.md#file-entry) for every file the
  writer hashed as it wrote it: the written parts, every table, and `recording.json` itself. A producer hands the
  entries to the store, so the store does not read the files again to hash them. An adopted part has an entry only
  when the caller supplied one.

## Building the dataset index

A `DatasetBuilder` folds recordings into a dataset index (`crates/the-ir/src/dataset/builder.rs`).

| Call                                    | What it does                                                         |
| --------------------------------------- | -------------------------------------------------------------------- |
| `DatasetBuilder::new(card)`             | starts an index for the dataset the card describes                   |
| `add(key, &recording)`                  | reads one opened recording and adds it under its store key           |
| `DatasetBuilder::scan(key, &recording)` | does the slow half of `add` alone; it needs no builder               |
| `add_scan(scan)`                        | does the quick half: folds one scan into the builder                 |
| `finish(dir, verified, verification)`   | writes `dataset.json` and the merged texts; returns the file entries |

`scan` takes no builder, so many recordings can be scanned at once, one per core. The index depends only on the
order the scans are added in.

The [capabilities](README.md#capabilities) are found during the scans and settled in `finish`.

After a parity check, the same dataset is written again with a new `verified` flag by `Dataset::restate`
(`crates/the-ir/src/dataset/reader.rs`). It opens no recording.

The ingest engine does all of this for a real dataset: [The ingest engine](../ingest/README.md).

## Reading

Nothing is copied on the way in. Every table is memory-mapped, the texts included. The accessors return slices of
the mapped files.

```mermaid
sequenceDiagram
  participant U as Caller
  participant D as Dataset
  participant S as Store
  participant R as Recording
  participant M as "Npy (mmap)"
  U->>D: Dataset::pinned(store, "zuco1")
  D->>S: which key does the pin dataset.zuco1 name?
  S-->>D: the index artifact
  D->>D: read dataset.json, check the IR version
  D->>M: map the two text files, check every text
  U->>D: recording(store, entry)
  D->>S: get(entry.key)
  S-->>D: the recording's folder
  D->>R: Recording::open(folder)
  R->>R: read recording.json, check the version and the names
  R->>M: map every part, spans, events, event_texts, extents, features, texts
  R->>R: check every rule once
  U->>R: extent_samples(row)
  R->>M: slice the rows of the part
  M-->>U: an f32 slice, borrowed from the map
```

`Recording::open` checks every rule once (`crates/the-ir/src/recording/reader/mod.rs`). After that, an accessor can
trust what it reads. The rules are listed in [THE-IR: rules and versions](invariants.md).

What an opened `Recording` gives:

| Call                              | Returns                                                        |
| --------------------------------- | -------------------------------------------------------------- |
| `meta()`                          | the contents of `recording.json`                               |
| `streams()`, `stream_index(name)` | the streams in index order; a stream's index by name           |
| `events()`                        | the events table, as rows of 6 `i64`                           |
| `event_texts()`                   | the event texts table, as rows of 2 `u64`                      |
| `extents()`                       | the extents table, as rows of 5 `i64`                          |
| `features()`                      | the feature values, or `None` when the recording declares none |
| `texts()`                         | the recording's text table                                     |
| `spans(stream)`                   | one stream's spans table                                       |
| `part(stream, part)`              | every sample of one part file                                  |
| `span_samples(stream, span)`      | the samples of one span                                        |
| `extent_samples(&row)`            | the samples one extent row covers                              |
| `neural_events()`                 | per event, whether it has samples in a neural stream           |

Two helpers decode rows, so code does not index by bare numbers (`crates/the-ir/src/layout/mod.rs`, modules `event`
and `extent`): `event::kind(&row)` and `event::parent(&row)`, and `extent::event(&row)`, `extent::stream(&row)` and
`extent::span(&row)`.

### Which samples an extent reads

Take an extent with onset `o` and duration `d`, in a span that starts at row `s` of its part. The stream has `c`
channels. The extent reads these values of the part file:

```text
(s + o) * c  ..  (s + o + d) * c
```

That is rows `s + o` to `s + o + d`, with every channel of each row
(`crates/the-ir/src/recording/reader/samples.rs`, `extent_samples`).

Before it reads, `extent_samples` checks that the extent fits in its span: `o` is not negative, `d` is at least 1,
and `o + d` is at most the span's rows (`crates/the-ir/src/recording/rules.rs`, `fits_in`). Without that check an
extent could run into the next span of the same part.

### Reading less

Two calls read one JSON file and map nothing. Use them for a listing or a status report.

| Call                       | Reads                                       |
| -------------------------- | ------------------------------------------- |
| `DatasetIndex::read(dir)`  | `dataset.json` alone: no text, no recording |
| `RecordingMeta::read(dir)` | `recording.json` alone: no table            |

`Dataset::open(dir)` opens a dataset from its folder when you already have it. `Dataset::pinned(store, id)` finds
it by name and returns `None` when the dataset was never built.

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
