# THE-IR: the files

This page lists every file of a [recording](../glossary.md#recording) and of a dataset, column by column. Read
[THE-IR](README.md) first for the ideas. The names and columns below are defined in `crates/the-ir/src/layout/mod.rs`.

- [The files of a recording](#the-files-of-a-recording)
- [How the tables point at each other](#how-the-tables-point-at-each-other)
- [The columns](#the-columns)
- [The codes](#the-codes)
- [`recording.json`](#recordingjson)
- [The files of a dataset](#the-files-of-a-dataset)

## The files of a recording

A recording is one folder. It holds JSON and NPY files and nothing else.

| File                          | Shape, dtype             | What it holds                                                  |
| ----------------------------- | ------------------------ | -------------------------------------------------------------- |
| `recording.json`              | JSON                     | who and what, the streams, the feature names, the counts       |
| `streams/<name>/part-<k>.npy` | `(rows, channels)` f32   | the stream's samples; a stream has one or more parts           |
| `streams/<name>/spans.npy`    | `(spans, 4)` i64         | the stream's spans                                             |
| `events.npy`                  | `(events, 6)` i64        | one row per event                                              |
| `event_texts.npy`             | `(events, 2)` u64        | the texts each event names, row for row with `events.npy`      |
| `extents.npy`                 | `(extents, 5)` i64       | where events lie in the streams                                |
| `features.npy`                | `(events, features)` f32 | one column per feature; the file is absent when there are none |
| `text/units.npy`              | `(units, 4)` u64         | the text units, in id order                                    |
| `text/bytes.npy`              | `(bytes,)` u8            | the UTF-8 bytes of every text, end to end                      |

Three things hold for every NPY file:

- It is little-endian and in C order (row-major).
- Samples are [time-major](../glossary.md#time-major): one row is one moment, one column is one channel.
- Its data starts at byte 4,096 (`crates/the-store/src/npy/mod.rs`, the module docs). So
  `numpy.load(path, mmap_mode='r')` opens it with no other tool.

A `<name>` is the stream's name, such as `eeg`. It is made of `a` to `z`, `0` to `9` and `_` only, because it names
a folder (`crates/the-ir/src/recording/rules.rs`, `is_safe_name`).

### Why a stream can have several parts

An adapter can take a source file of samples whole, as one part, and not write those samples a second time
(`crates/the-ir/src/recording/writer/samples.rs`, `adopt_part`). The file is cloned copy-on-write where the
filesystem can do that, and copied elsewhere. Samples the adapter had to put together itself go into another part.

Spans then say which rows of a part belong to the recording. Rows that no span covers are never read.

## How the tables point at each other

The figure in [THE-IR](README.md#a-recording) shows one recording with every arrow drawn. In words:

1. An **extent** row names an event (a row of `events.npy`), a stream (its index in `recording.json`) and a span (a
   row of that stream's `spans.npy`).
2. The **span** row names a part file and the span's first row in it.
3. The extent reads rows `start + onset .. start + onset + duration` of that part, over all channels. `start` comes
   from the span. `onset` and `duration` come from the extent.
4. Row `e` of `event_texts.npy` belongs to event `e`. It holds [content ids](../glossary.md#content-id).
5. An id is looked up in `text/units.npy`, which gives a start and a length in `text/bytes.npy`.

An event can have more than one extent in a stream. That happens when its samples are stored in two places. The
extents are then read end to end, in table order.

## The columns

Each table has a module of column names, so code indexes a row by name: `row[extent::ONSET]`.

**`streams/<name>/spans.npy`** (module `span`). Spans are sorted by part and start. They never overlap.

| Column | Name       | Meaning                                                                   |
| ------ | ---------- | ------------------------------------------------------------------------- |
| 0      | `part`     | the part file that holds the span                                         |
| 1      | `start`    | the span's first row in that part                                         |
| 2      | `rows`     | how many rows; never 0                                                    |
| 3      | `start_ns` | the first sample's time, in nanoseconds from the recording's start, or -1 |

**`events.npy`** (module `event`). A parent is always an earlier row than its children.

| Column | Name         | Meaning                                                              |
| ------ | ------------ | -------------------------------------------------------------------- |
| 0      | `kind`       | the event kind's code                                                |
| 1      | `parent`     | the row of the enclosing event, or -1                                |
| 2      | `word_index` | the word's position in its sentence, from 0, or -1                   |
| 3      | `ordinal`    | the order among events of the same kind and parent, from 0           |
| 4      | `timing`     | the timing code: how the source knows when the event happened        |
| 5      | `role`       | the role code: the event's part among stimuli shown at the same time |

**`event_texts.npy`** (module `event_text`).

| Column | Name   | Meaning                                                                             |
| ------ | ------ | ----------------------------------------------------------------------------------- |
| 0      | `text` | the text the event presents: a sentence, or a label for a trial; 0 when it has none |
| 1      | `word` | the word, for word-level events; 0 when it has none                                 |

**`extents.npy`** (module `extent`).

| Column | Name       | Meaning                                              |
| ------ | ---------- | ---------------------------------------------------- |
| 0      | `event`    | a row of `events.npy`                                |
| 1      | `stream`   | the stream's index, in the order of `recording.json` |
| 2      | `span`     | a row of that stream's `spans.npy`                   |
| 3      | `onset`    | the first row, counted from the span's start         |
| 4      | `duration` | how many rows; never 0, never past the span's end    |

**`text/units.npy`** (module `unit`). Rows are in strictly rising id order.

| Column | Name    | Meaning                                |
| ------ | ------- | -------------------------------------- |
| 0      | `id`    | the content id                         |
| 1      | `level` | the level's code                       |
| 2      | `start` | the first byte in `text/bytes.npy`     |
| 3      | `len`   | the length of the UTF-8 text, in bytes |

**`features.npy`** has one column per feature, in the order `recording.json` lists them. A feature belongs to one
event kind. Rows of other kinds hold NaN, and so does an event the source gave no value for.

### Two values that mean "nothing"

| Constant  | Value | Used in                 | Means                                                    |
| --------- | ----- | ----------------------- | -------------------------------------------------------- |
| `NONE`    | -1    | the i64 tables          | no parent, no word index, or a span's unknown start time |
| `NO_TEXT` | 0     | `event_texts.npy` (u64) | no text; a content id is never 0                         |

## The codes

Three columns of `events.npy` and one of `text/units.npy` hold codes. A code is the variant's place in the enum's
`ALL` list (`crates/the-ir/src/coded.rs`, `coded`). The same enums are written by name in JSON.

Every one of them converts both ways: `code` and `from_code`, `name` and `from_name`. `from_code` and `from_name`
return `None` for a value no variant has. Names are matched exactly.

**Event kind**, column `kind` (`crates/the-ir/src/layout/codes.rs`, `EventKind`):

| Code | Name         | What it is                                                          |
| ---- | ------------ | ------------------------------------------------------------------- |
| 0    | `sentence`   | a sentence on screen or in the ear, from its first word to its last |
| 1    | `word`       | one word of a text that was shown, looked at or not                 |
| 2    | `fixation`   | one eye fixation on a word during natural reading                   |
| 3    | `word_onset` | the start of a word in an RSVP stream or in speech                  |
| 4    | `trial`      | one cued trial, with its label as the text                          |

**Timing**, column `timing` (`Timing` in the same file). It says how the source knows when an event happened.

| Code | Name               | The time comes from                                             |
| ---- | ------------------ | --------------------------------------------------------------- |
| 0    | `unknown`          | nowhere: the source does not say, or the event has no extent    |
| 1    | `eye_tracker`      | an eye tracker in sync with the neural recording                |
| 2    | `trigger`          | a hardware trigger sent with the stimulus                       |
| 3    | `photodiode`       | a photodiode or audio channel that recorded the stimulus itself |
| 4    | `forced_alignment` | forced alignment of a transcript to the audio                   |
| 5    | `manual`           | a mark made by hand                                             |
| 6    | `derived`          | another event plus a stated offset                              |
| 7    | `interpolated`     | an even spread over a span, by assumption; the weakest kind     |

**Role**, column `role` (`Role` in the same file). It matters when two stimuli run at once, such as two talkers.

| Code | Name         | Meaning                                      |
| ---- | ------------ | -------------------------------------------- |
| 0    | `sole`       | the only stimulus                            |
| 1    | `attended`   | the one the subject was asked to follow      |
| 2    | `unattended` | one shown at the same time, to be ignored    |
| 3    | `mixture`    | the mix of every stimulus, as heard          |
| 4    | `distractor` | babble or noise with no language of interest |

**Level**, column `level` of `text/units.npy`: the table is in [THE-IR](README.md#levels-and-ids).

Two more enums are stored by name only, in `recording.json`:

- **Stream kind** (`StreamKind`): `neural`, `gaze`, `audio`, `auxiliary`. Only `neural` streams count towards the
  `neural.*` capabilities and towards a dataset's subjects.
- **Signal form** (`SignalForm`): `continuous`, `segmented` or `epoched`. The table is in
  [THE-IR](README.md#how-the-signal-was-released).

## `recording.json`

The file is a `RecordingMeta` (`crates/the-ir/src/recording/meta.rs`). It can be read alone, without opening any
table, with `RecordingMeta::read`.

| Field        | What it holds                                                        |
| ------------ | -------------------------------------------------------------------- |
| `ir_version` | the IR version the recording was written with                        |
| `id`         | dataset, subject, session, task, run, and whether it is an aggregate |
| `form`       | the signal form                                                      |
| `streams`    | one entry per stream, in index order (below)                         |
| `features`   | one entry per feature column: name, event kind, unit, description    |
| `counts`     | events per kind, the number of extents, texts per level              |
| `provenance` | the adapter and its version, the source, the omissions and the notes |

One stream's entry (`StreamMeta` in the same file):

| Field         | What it holds                                                    |
| ------------- | ---------------------------------------------------------------- |
| `name`        | the stream's name and folder                                     |
| `kind`        | the stream kind                                                  |
| `rate_hz`     | samples per second                                               |
| `rate_source` | where the rate comes from: a header, a paper, a measurement      |
| `montage`     | the channels, one per sample column                              |
| `parts`       | the row count of each part file, in part order                   |
| `rows`        | the rows that spans cover; this can be fewer than the parts hold |
| `spans`       | the number of spans                                              |

A [montage](../glossary.md#montage) (`crates/the-ir/src/montage/mod.rs`, `Montage`) has a name, an optional reference
and a list of channels. When positions are known it also states their frame (`head_metres`, `head_unit_sphere` or
`mni_metres`), where they come from, and how sure that is (`digitised`, `template` or `inferred`).

One channel (`Channel` in the same file):

| Field         | What it holds                                                    |
| ------------- | ---------------------------------------------------------------- |
| `name`        | the channel's name, such as `Cz`                                 |
| `kind`        | what it measures, such as `eeg`, `meg_grad`, `gaze_x` or `pupil` |
| `unit`        | the unit of its samples, such as `microvolt` or `pixel`          |
| `position`    | x, y, z in the montage's frame, when known                       |
| `orientation` | a direction, for sensors that have one                           |
| `status`      | `good`, `bad`, `interpolated` or `unknown`                       |

The counts in `recording.json` are checked against the tables every time the recording is opened. So a summary
read from this file alone is true ([THE-IR: rules and versions](invariants.md)).

## The files of a dataset

A dataset artifact is also one folder.

| File             | What it holds                                               |
| ---------------- | ----------------------------------------------------------- |
| `dataset.json`   | the index: a `DatasetIndex` ([THE-IR](README.md#a-dataset)) |
| `text/units.npy` | every text unit of every recording, merged, in id order     |
| `text/bytes.npy` | their UTF-8 bytes                                           |

The two text files have the same layout as a recording's.

The `card` inside the index (`crates/the-ir/src/card.rs`, `DatasetCard`) states the dataset's id, name and version,
its modality and paradigm, its languages, its citation and licence, and where and how to get it. It also lists, in
order, the processing the source applied before release, so that no later step applies it a second time.

To look at a real file, build a dataset and open one of its recordings:

```sh
cargo run -p the-cli -- ingest build --dataset zuco1
```

```python
import numpy as np

events = np.load('events.npy', mmap_mode='r')   # (events, 6) int64
```

The Python package opens the same files by name: [Python](../guide/python.md).
