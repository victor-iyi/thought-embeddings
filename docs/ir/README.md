# THE-IR

THE-IR is the one layout every dataset is turned into. It lives in the crate `the-ir` (`crates/the-ir`).

Each dataset has an [adapter](../glossary.md#adapter). The adapter [lowers](../glossary.md#lowering) the dataset into
THE-IR once. After that, nothing reads the source format again. Views, training and decoding read only THE-IR.

THE-IR is plain NPY and JSON. NumPy, Polars or any other language can open the files without this crate
(`crates/the-ir/src/layout/mod.rs`, the module docs).

This page gives the ideas. Four more pages give the details:

| Page                                        | What it covers                                                     |
| ------------------------------------------- | ------------------------------------------------------------------ |
| [THE-IR: the files](files.md)               | every file of a recording and a dataset, its columns and its codes |
| [THE-IR: writing and reading](api.md)       | the code that writes a recording and reads one back                |
| [THE-IR: a complete reader](reader.md)      | a whole reader, what an open costs, the same in Python, examples   |
| [THE-IR: rules and versions](invariants.md) | the rules every artifact keeps, the IR version, and the errors     |

On this page:

- [A recording](#a-recording)
- [A dataset](#a-dataset)
- [Capabilities](#capabilities)
- [Levels and ids](#levels-and-ids)

## A recording

A [recording](../glossary.md#recording) is one subject doing one task: one session and one run of it
(`crates/the-ir/src/recording/meta.rs`, `RecordingId`). It is one [artifact](../glossary.md#artifact) in the store, of
kind `ir.recording` (`crates/the-ingest/src/engine/mod.rs`, `RECORDING_KIND`).

A recording holds five things:

| Thing                             | What it is                                                                            |
| --------------------------------- | ------------------------------------------------------------------------------------- |
| [stream](../glossary.md#stream)   | one sampled signal, such as `eeg` or `gaze`: rows of f32, one column per channel      |
| [span](../glossary.md#span)       | a run of a stream's rows that was recorded without a gap                              |
| [event](../glossary.md#event)     | one thing that happened: a sentence, a word, a fixation, a word onset or a trial      |
| [extent](../glossary.md#extent)   | where one event lies in one stream: a span, a first row and a row count               |
| [feature](../glossary.md#feature) | a number the source gives for an event, such as a reading time; NaN where it has none |

A stream keeps its samples in one or more [part](../glossary.md#part) files. Each stream also carries its
[montage](../glossary.md#montage): the list of its channels, with each channel's unit and, where known, its position.

![One recording, labelled. At the top, the first of its three sentence trees: the sentence "the cat sat" (event 0),
the words "the", "cat" and "sat" under it (events 1, 2 and 4), and fixation events under them: 3 under "cat", 6 and 5
under "sat". Blue brackets under the tree mark the sample rows each extent covers in span 0: rows 0 to 650 for the
sentence, and 250 to 290, 450 to 490 and 510 to 560 for the fixations. Below, the eeg stream's one part file of 2,180
rows is cut into four spans; a fixation of the next sentence, at onset 250 of span 1, starts at part row 900. On the
right, three small tables lead from the sentence's content id to the bytes of its
text.](../img/ir-recording.svg)

The figure shows one recording of the synthetic reading dataset that the view tests build
(`crates/the-view/src/testing/fixtures/reading.rs`, `reading`), subject R01. The recording holds 24 events in three
sentence trees. The figure draws the first tree.

How to read it:

- **Events form a tree.** A fixation names its word as its parent. A word names its sentence. The number inside a
  box is the event's row in `events.npy`.
- **An extent places an event on rows.** Each blue label is `span · onset · duration`. The onset counts from the
  start of the span, not from the start of the part file.
- **A span starts somewhere in a part.** The rows an extent reads are `start + onset .. start + onset + duration`,
  where `start` is the span's first row in its part. Span 0 starts at row 0, so there the onset is also the part row.
  Span 1 starts at row 650. The fixation drawn in span 1 has onset 250, so it reads part rows 900 to 940.
- **An event names its text by an id.** The sentence's row in `event_texts.npy` holds a
  [content id](../glossary.md#content-id). `text/units.npy` turns the id into a range of `text/bytes.npy`.

What the figure leaves out:

- An extent row has five columns: event, stream, span, onset, duration. The labels give the last three. The event is
  the line from a box to its bracket. The stream is the strip the bracket sits on (stream 0, `eeg`).
- This recording also has a `gaze` stream. Every fixation has a second extent there.
- A stream can have several part files. This one has one.
- In this dataset words have no extent of their own. Their fixations do.
- Event rows are in the order the adapter wrote them, not in time order. Here event 6 comes before event 5 in time.

### Which event can sit under which

```mermaid
flowchart TD
  sentence["sentence"] --> word["word"]
  sentence --> onset["word_onset"]
  word --> fixation["fixation<br/>ordinal 0, 1, 2 ..."]
  block["trial (a block)"] --> trial["trial"]
```

| Event kind   | May sit under          |
| ------------ | ---------------------- |
| `sentence`   | nothing                |
| `word`       | a sentence, or nothing |
| `word_onset` | a sentence, or nothing |
| `fixation`   | a word                 |
| `trial`      | a trial, or nothing    |

The rule is `parent_fits` in `crates/the-ir/src/recording/event.rs`. A parent is always an earlier row than its
child. The `ordinal` column orders events that share a kind and a parent: a word's first, second and third fixation.

### How the signal was released

A recording says how its source released the signal (`crates/the-ir/src/layout/codes.rs`, `SignalForm`):

| Form         | Meaning                                                                         |
| ------------ | ------------------------------------------------------------------------------- |
| `continuous` | one or a few long spans: the session as recorded                                |
| `segmented`  | stretches cut by the source around stimuli, with unknown gaps between them      |
| `epoched`    | fixed windows around events; the window is stored in nanoseconds from the onset |

### Nothing is dropped silently

A recording also says where it came from (`crates/the-ir/src/recording/meta.rs`, `Provenance`): the adapter, its
version and the source file. Whatever the adapter left out is listed there as an
[omission](../glossary.md#omission), with a count and a reason.

## A dataset

A dataset is a second, small artifact of kind `ir.dataset` (`crates/the-ingest/src/engine/mod.rs`, `DATASET_KIND`).
It holds no samples. It holds:

- `dataset.json`, the [dataset index](../glossary.md#dataset-index) (`crates/the-ir/src/dataset/index.rs`,
  `DatasetIndex`);
- the texts of every recording, merged into one pair of text files.

The index lists:

| Field                      | What it holds                                                                                    |
| -------------------------- | ------------------------------------------------------------------------------------------------ |
| `card`                     | what the dataset is, and what the source already did to the data ([card](../glossary.md#card))   |
| `recordings`               | one entry per recording: its store [key](../glossary.md#key), identity, streams and event counts |
| `subjects`, `tasks`        | the subjects with neural samples, and every task, sorted                                         |
| `capabilities`             | what the data can be used for (next section)                                                     |
| `texts`, `shared_texts`    | distinct texts per level, and how many were shown to two or more subjects                        |
| `verified`, `verification` | whether the source's native parse passed its parity check, and how                               |

A reader finds a dataset by name. The store keeps a [pin](../glossary.md#pin) called `dataset.<id>`
(`crates/the-ir/src/dataset/reader.rs`, `dataset_pin`). The pin names the index artifact. The index names each
recording by its key. A recording is opened only when it is asked for.

```mermaid
flowchart LR
  pin["pin<br/>dataset.zuco1"] --> index["ir.dataset<br/>dataset.json + texts"]
  index -->|"key"| r1["ir.recording<br/>subject A, task 1"]
  index -->|"key"| r2["ir.recording<br/>subject A, task 2"]
  index -->|"key"| r3["ir.recording<br/>subject B, task 1"]
```

An entry in the index is enough to choose a recording without opening it
(`crates/the-ir/src/dataset/index.rs`, `RecordingEntry`).

## Capabilities

A [capability](../glossary.md#capability) says one thing a dataset can be used for. Nobody writes the list by hand. It
is computed from the recordings when the index is built (`crates/the-ir/src/dataset/builder.rs`, `DatasetBuilder`).

There are 14 (`crates/the-ir/src/dataset/capability.rs`, `Capability::ALL`):

| Capability          | Holds when                                                        |
| ------------------- | ----------------------------------------------------------------- |
| `text.sentence`     | sentence texts exist                                              |
| `text.word`         | word texts exist                                                  |
| `text.label`        | trial labels exist                                                |
| `neural.sentence`   | some sentence event has neural samples                            |
| `neural.fixation`   | some fixation event has neural samples                            |
| `neural.word_onset` | some word-onset event has neural samples                          |
| `neural.trial`      | some trial event has neural samples                               |
| `events.word`       | word events exist                                                 |
| `gaze.stream`       | a gaze stream exists                                              |
| `gaze.features`     | word events carry features from the source                        |
| `montage.positions` | every neural channel of every recording has a position            |
| `subjects.multi`    | two or more subjects have neural data                             |
| `stimuli.shared`    | some text, with neural samples, was shown to two or more subjects |
| `tasks.multi`       | two or more tasks                                                 |

"Neural samples" means samples in a stream of kind `neural`. A gaze stream does not count. An
[aggregate](../glossary.md#aggregate) recording (a grand average) counts as no subject.

A [requirement](../glossary.md#requirement) is what an experiment asks of a dataset. It is one capability, or several
joined by `|`. It is met when any one of them holds (`crates/the-ir/src/dataset/capability.rs`, `Requirement`):

```rust,ignore
let requirement = Requirement::parse("neural.fixation|neural.word_onset")?;
let unmet = dataset.index().unmet(&[requirement]);   // empty when the dataset can run the recipe
```

A view uses the same check. It refuses a dataset that lacks what it needs before it does any work
([Views](../views/README.md)).

## Levels and ids

A [text unit](../glossary.md#text-unit) is a [level](../glossary.md#level) and a text. The level says what kind of
stimulus it is (`crates/the-ir/src/text/level.rs`, `Level`):

| Code | Level      | Code | Level       |
| ---- | ---------- | ---- | ----------- |
| 0    | `passage`  | 3    | `label`     |
| 1    | `sentence` | 4    | `character` |
| 2    | `word`     | 5    | `phoneme`   |

Each text unit has a [content id](../glossary.md#content-id). The id is a hash of the level and the text. So the same
sentence has the same id in every recording, in every dataset and on every machine. No shared list of ids is needed.

This is what makes the [cross-subject positive](../glossary.md#cross-subject-positive) a join. Two subjects read the
same sentence when their sentence events hold the same id.

```mermaid
flowchart LR
  raw["'The  cat sat on the mat.'<br/>(two spaces after The)"] --> nfc["Unicode NFC"]
  nfc --> ws["each run of whitespace<br/>becomes one space;<br/>ends trimmed"]
  ws --> norm["'The cat sat on the mat.'"]
  norm --> hash["BLAKE3 derive-key of<br/>level code (1 byte) + text"]
  hash --> first["first 8 bytes,<br/>little-endian"]
  first --> id["content id<br/>871219204542252d"]
  id --> s1["S01's sentence event"]
  id --> s2["S02's sentence event"]
```

The steps, in words (`crates/the-ir/src/text/content/mod.rs`, `ContentId` and `normalize`):

1. **Normalise the text.** Apply Unicode NFC. Turn each run of whitespace into one space. Trim both ends. Case and
   punctuation are kept, because they are what was on the screen.
2. **Hash.** Feed the level's code (one byte) and the normalised UTF-8 text to BLAKE3 in derive-key mode. The
   context string is `thought-embeddings 2026-11 text content id v2` (`CONTENT_CONTEXT` in the same file).
3. **Take 64 bits.** The id is the first eight bytes of the hash, read as a little-endian `u64`.
4. **Never 0.** 0 means "no text" in the tables, so an id of 0 becomes 1.

Some consequences:

| These two                                  | Are                                          |
| ------------------------------------------ | -------------------------------------------- |
| `"  The  cat\tsat. "` and `"The cat sat."` | one sentence: only whitespace differs        |
| `"caf\u{e9}"` and `"cafe\u{301}"`          | one word: the same letters, encoded two ways |
| `"Stop"` as a word and as a sentence       | two units: the level is part of the id       |
| `"The cat sat."` and `"the cat sat."`      | two sentences: case is kept                  |

The example `cargo run -p the-ir --example lower_and_read` lowers two subjects who read `The cat sat on the mat.`.
It writes the sentence with a double space. Its last step prints the same id, `871219204542252d`, for both subjects.

### Can two texts get the same id?

An id has 64 bits. For `n` distinct texts the chance that any two collide is about `n² / 2⁶⁵`. For a million texts
that is about 3 in 100 million (the comment above `ContentId` in `crates/the-ir/src/text/content/mod.rs`).

A collision is never merged silently. A text table refuses an id that already names another text or another level,
with `IrError::Collision` (`crates/the-ir/src/text/table/mod.rs`, `TextTable`, method `insert`).

## Where to go next

- The files and their columns: [THE-IR: the files](files.md).
- Code that writes and reads: [THE-IR: writing and reading](api.md), and a whole reader in
  [THE-IR: a complete reader](reader.md).
- The rules and the version: [THE-IR: rules and versions](invariants.md).
- How ZuCo is lowered: [ZuCo pipeline](../datasets/zuco/pipeline.md). How to lower a new dataset:
  [Adding a dataset](../datasets/adding-a-dataset.md).
- What is computed on top of THE-IR: [Views](../views/README.md). From Python: [Datasets in THE-IR from Python](python.md).
