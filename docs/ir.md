# THE-IR

THE-IR is the dataset-agnostic intermediate representation (`crates/the-ir`). An adapter lowers each dataset into it
once, whatever the source format, paradigm or device. After that, everything downstream reads only these tables, never
a source format. It is plain NPY and JSON, so NumPy, Polars or any other language can map it without this crate
(`crates/the-ir/src/layout.rs:1-4`). The version on disk is `IR_VERSION = 3` (`layout.rs:39`). It is part of every
lowering recipe, and readers refuse any other version.

- [The model](#the-model)
- [Files and dtypes](#files-and-dtypes)
- [Code tables](#code-tables)
- [Texts and ContentId](#texts-and-contentid)
- [Capabilities](#capabilities)
- [How a recording is read](#how-a-recording-is-read)
- [The pinned datasets](#the-pinned-datasets)

## The model

A **dataset** artifact (`ir.dataset`) indexes **recording** artifacts (`ir.recording`), one per subject, session,
task and run. A recording holds:

- **streams** of samples: f32 in each channel's physical unit, time-major, split into spans recorded without a gap;
- **events** arranged as a tree by `parent` (a fixation on a word in a sentence), each naming its text by `ContentId`;
- **extents** placing an event in a stream's samples (normally one per stream; samples stored in two places are
  several, read end to end in table order);
- **features** the source supplies per event, NaN where absent.

```mermaid
classDiagram
  direction LR
  class DatasetIndex {
    ir_version: u32
    card: DatasetCard
    verified: bool
    verification: String
    recordings: Vec~RecordingEntry~
    subjects: Vec~String~
    tasks: Vec~String~
    capabilities: Vec~Capability~
    texts: Map level to count
    shared_texts: u64
  }
  class RecordingEntry {
    key: Key
    id: RecordingId
    streams: Vec~StreamSummary~
    events: Map kind to count
  }
  class RecordingMeta {
    ir_version: u32
    id: RecordingId
    form: SignalForm
    streams: Vec~StreamMeta~
    features: Vec~FeatureSpec~
    counts: RecordingCounts
    provenance: Provenance
  }
  class RecordingId {
    dataset: String
    subject: String
    session: Option
    task: String
    run: Option
    aggregate: bool
  }
  class StreamMeta {
    name: String
    kind: StreamKind
    rate_hz: f64
    rate_source: String
    montage: Montage
    parts: Vec~u64~
    rows: u64
    spans: u64
  }
  class Montage {
    name: String
    frame: Option~Frame~
    provenance: Option
    positions_source: String
    reference: Option~String~
    channels: Vec~Channel~
  }
  class Channel {
    name: String
    kind: ChannelKind
    unit: Unit
    position: Option xyz
    orientation: Option xyz
    status: ChannelStatus
  }
  class Event {
    kind: EventKind
    parent: Option~EventId~
    text: Option~ContentId~
    word_index: Option~u32~
    word: Option~ContentId~
    ordinal: u32
    timing: Timing
    role: Role
  }
  class Provenance {
    adapter: String
    adapter_version: u32
    source: String
    omissions: Vec~Omission~
    notes: Vec~String~
  }
  DatasetIndex *-- "1..*" RecordingEntry
  RecordingEntry ..> RecordingMeta : key names the artifact
  RecordingMeta *-- RecordingId
  RecordingMeta *-- "1..*" StreamMeta
  RecordingMeta *-- Provenance
  StreamMeta *-- Montage
  Montage *-- "1..*" Channel
  RecordingMeta ..> Event : rows of events.npy
  Event ..> Event : parent
```

| Type                     | Source                                     | Note                                                                                      |
| ------------------------ | ------------------------------------------ | ----------------------------------------------------------------------------------------- |
| `DatasetIndex`           | `dataset.rs:257-280`                       | `dataset.json`: the card, every recording's key, and the computed capabilities and counts |
| `RecordingEntry`         | `dataset.rs:244-253`                       | enough to choose a recording without opening it                                           |
| `RecordingMeta`          | `recording.rs:169-184`                     | `recording.json`                                                                          |
| `RecordingId`            | `recording.rs:138-153`                     | `aggregate` marks a grand average, which counts as no subject                             |
| `StreamMeta`             | `recording.rs:78-95`                       | `parts` are the row counts of each `part-<k>.npy`                                         |
| `Montage`, `Channel`     | `montage.rs:174-187`, `montage.rs:155-170` | positions in a stated `Frame` (`head_metres`, `head_unit_sphere`, `mni_metres`)           |
| `Event`                  | `recording.rs:211-229`                     | the in-memory form of one row of `events.npy` plus `event_texts.npy`                      |
| `Provenance`, `Omission` | `recording.rs:112-134`                     | every omission is counted and described: nothing is dropped silently                      |
| `DatasetCard`            | `card.rs:158-187`                          | what the dataset is, and what the source already did to it (`preprocessing`)              |

`SignalForm` says how the signal was released (`layout.rs:455-465`): `continuous`, `segmented` (stretches cut by the
source, with unknown gaps; ZuCo is released this way), or `epoched { window_ns }`.

## Files and dtypes

A recording artifact holds these files (`layout.rs:8-17`, names at `layout.rs:41-63`). Each NPY is little-endian and
C order:

| File                          | Shape, dtype             | Columns (`layout.rs`)                                                             |
| ----------------------------- | ------------------------ | --------------------------------------------------------------------------------- |
| `recording.json`              | JSON                     | a `RecordingMeta`                                                                 |
| `streams/<name>/part-<k>.npy` | `(rows, channels)` f32   | samples, time-major; a stream may span several parts                              |
| `streams/<name>/spans.npy`    | `(spans, 4)` i64         | `part`, `start`, `rows`, `start_ns` (`layout.rs:122-136`)                         |
| `events.npy`                  | `(events, 6)` i64        | `kind`, `parent`, `word_index`, `ordinal`, `timing`, `role` (`layout.rs:139-156`) |
| `event_texts.npy`             | `(events, 2)` u64        | `text`, `word` (`layout.rs:159-168`)                                              |
| `extents.npy`                 | `(extents, 5)` i64       | `event`, `stream`, `span`, `onset`, `duration` (`layout.rs:171-186`)              |
| `features.npy`                | `(events, features)` f32 | one column per `FeatureSpec`; absent when none are declared                       |
| `text/units.npy`              | `(units, 4)` u64         | `id`, `level`, `start`, `len` (`layout.rs:189-202`)                               |
| `text/bytes.npy`              | `(bytes,)` u8            | the UTF-8 bytes of every unit, concatenated                                       |

A dataset artifact holds `dataset.json` and the merged `text/units.npy` and `text/bytes.npy`.

Sentinels: `NONE = -1` marks an absent reference or value in the i64 tables, such as a root event's parent or a span's
unknown start time. `NO_TEXT = 0` marks an absent text, and no `ContentId` is ever 0 (`layout.rs:65-69`).

How the tables point at each other:

```text
events.npy row e            extents.npy row x                       streams/eeg/spans.npy row s
[kind parent ... role]  <-- [event=e stream=0 span=s onset duration] --> [part=k start rows start_ns]
   |                                                                        |
   | row e of event_texts.npy: [text word] -> text/units.npy [id level start len] -> text/bytes.npy
                                                                            v
                         streams/eeg/part-k.npy rows start+onset .. start+onset+duration, all channels
```

Every NPY file the store writes starts its data on a page boundary. That is what lets the store hash the header
last (`crates/the-store/src/npy.rs:1-4`). Here are the first bytes of a real `events.npy` (ZuCo 1.0, subject ZAB, task
NR; `head -c 96 events.npy | xxd`):

```text
offset  bytes                                    meaning
0       93 4e 55 4d 50 59                        magic "\x93NUMPY"
6       01 00                                    version 1.0
8       f6 0f                                    header length, u16 LE = 4086, so data starts at 10 + 4086 = 4096
10      {'descr': '<i8', 'fortran_order': False, 'shape': (13039, 6), }   then spaces up to byte 4095
4096    row 0: 6 x i64 LE, then row 1, ...
```

## Code tables

Each enum's code is its index in `ALL`, so `ALL[code]` is the variant. `from_code` returns `None` for any other value.

**EventKind**, column `kind` (`layout.rs:217-228`):

| Code | Name         | What                                                          |
| ---- | ------------ | ------------------------------------------------------------- |
| 0    | `sentence`   | a sentence on screen or in the ear, first word to last        |
| 1    | `word`       | one word of a presented text, whether or not it was looked at |
| 2    | `fixation`   | one eye fixation on a word during natural reading             |
| 3    | `word_onset` | a word onset in RSVP or speech, time-locked by the source     |
| 4    | `trial`      | one cued trial, with its label as the text                    |

**Timing**, column `timing` (`layout.rs:289-306`): how the source knows when an event happened.

| Code | Name          |     | Code | Name                         |
| ---- | ------------- | --- | ---- | ---------------------------- |
| 0    | `unknown`     |     | 4    | `forced_alignment`           |
| 1    | `eye_tracker` |     | 5    | `manual`                     |
| 2    | `trigger`     |     | 6    | `derived`                    |
| 3    | `photodiode`  |     | 7    | `interpolated` (the weakest) |

**Role**, column `role` (`layout.rs:379-390`): 0 `sole`, 1 `attended`, 2 `unattended`, 3 `mixture`, 4 `distractor`.

**Level**, column `level` of `text/units.npy`, and part of every `ContentId` (`text.rs:46-59`):

| Code | Name       |     | Code | Name        |
| ---- | ---------- | --- | ---- | ----------- |
| 0    | `passage`  |     | 3    | `label`     |
| 1    | `sentence` |     | 4    | `character` |
| 2    | `word`     |     | 5    | `phoneme`   |

**StreamKind** (`layout.rs:470-479`) is stored in JSON, not as a code: `neural`, `gaze`, `audio`, `auxiliary`. Only
`neural` streams count towards neural capabilities and subjects.

## Texts and ContentId

A text unit is a `Level` and a normalised string. Its id is a hash of both, so the same sentence read by twelve
subjects, or in two datasets, is one id, with no shared registry (`text.rs:1-5`). The cross-subject positive is then a
join on the id, not a guess.

$$
\mathrm{ContentId}(\ell, t) = \max\Big(1,\ \mathrm{le}_{64}\big(\mathrm{BLAKE3}_{\mathrm{dk}}(C_T,\ \mathrm{u8}(\ell) \Vert \mathrm{N}(t))_{[0..8)}\big)\Big)
$$

- $C_T$ is `thought-embeddings 2026-11 text content id v2` (`text.rs:124`).
- $\mathrm{u8}(\ell)$ is the level code as one byte. $\mathrm{N}(t)$ is the normalised UTF-8 text. The id is the first
  eight bytes of the digest, read little-endian, and 0 is remapped to 1 because 0 means `NO_TEXT`
  (`text.rs:177-187`).
- $\mathrm{N}$ applies Unicode NFC, collapses every run of whitespace (as Unicode defines it) to one space, and trims
  (`text.rs:219-234`). Case and punctuation are kept, because they are what was on the screen. So `"  The  cat\tsat. "`
  and `"The cat sat."` are one sentence, and `"caf\u{e9}"` and `"cafe\u{301}"` are one word.

**Collision bound.** With 64-bit ids, the birthday bound for $n$ distinct texts is

$$
p \approx \frac{n(n-1)}{2 \cdot 2^{64}} \approx \frac{n^2}{2^{65}}
$$

| $n$    | $p$                   | Where $n$ comes from                                   |
| ------ | --------------------- | ------------------------------------------------------ |
| $10^6$ | $2.7 \times 10^{-8}$  | the comment at `text.rs:131-132` ("about 3e-8")        |
| 8,203  | $1.8 \times 10^{-12}$ | ZuCo 1.0's pinned index: 1,039 sentences + 7,164 words |
| 5,457  | $8.1 \times 10^{-13}$ | ZuCo 2.0's pinned index: 663 sentences + 4,794 words   |

(Computed with `python3 -c 'n=8203; print(n*(n-1)/2/2**64)'` and so on.) A collision is never merged silently either:
`TextTable` refuses an id that already names another text or level, with `IrError::Collision` (`text.rs:338-341`).

## Capabilities

What a dataset can be used for is computed from its contents when the index is built, never declared by hand. An
experiment will name the capabilities it needs. The check exists now (`Requirement::parse` and `Requirement::met_by`,
`dataset.rs:161-201`); from phase 4 the experiment runner uses it to refuse a recipe a dataset cannot meet before any
work starts. There are 14 (`dataset.rs:90-105`):

| Capability          | Holds when                         |     | Capability          | Holds when                                                            |
| ------------------- | ---------------------------------- | --- | ------------------- | --------------------------------------------------------------------- |
| `text.sentence`     | sentence texts exist               |     | `events.word`       | word events exist                                                     |
| `text.word`         | word texts exist                   |     | `gaze.stream`       | a gaze stream exists                                                  |
| `text.label`        | trial labels exist                 |     | `gaze.features`     | word events carry source features                                     |
| `neural.sentence`   | some sentence has neural samples   |     | `montage.positions` | every neural channel of every recording has a position                |
| `neural.fixation`   | some fixation has neural samples   |     | `subjects.multi`    | two or more subjects have neural data                                 |
| `neural.word_onset` | some word onset has neural samples |     | `stimuli.shared`    | some text, with neural samples, was presented to two or more subjects |
| `neural.trial`      | some trial has neural samples      |     | `tasks.multi`       | two or more tasks                                                     |

A requirement is one capability or several joined by `|`, met when any one of them holds:
`Requirement::parse("neural.fixation|neural.word_onset")` (`dataset.rs:178-188`).

## How a recording is read

Nothing is copied on the way in. `Dataset::open` reads `dataset.json` and the text tables. `Dataset::recording` asks
the store for the recording's key and opens it. `Recording::open` memory-maps every table through the store's `Npy`
and checks every invariant once, so the accessors after it can trust what they read (`recording.rs:1394-1443`).

```mermaid
sequenceDiagram
  participant U as Caller
  participant D as Dataset
  participant S as Store
  participant R as Recording
  participant M as "Npy (mmap)"
  U->>D: Dataset::open(dir of the dataset.zuco1 pin)
  D->>D: read dataset.json, check ir_version, read text tables, check counts
  U->>D: recording(store, entry)
  D->>S: get(entry.key), verified by stamp or hash
  S-->>D: artifact dir
  D->>R: Recording::open(dir)
  R->>R: read recording.json, check ir_version and stream names
  R->>M: map every part, spans, events, event_texts, extents, features
  R->>R: check spans tile parts, event codes and parents, extents inside spans, counts
  U->>R: extent_samples(row)
  R->>R: fits_in(onset, duration, span rows)
  R->>M: slice rows start+onset .. +duration of the part
  M-->>U: an f32 slice of rows x channels, borrowed from the map
```

The slice arithmetic (`recording.rs:2015-2037`): for span $s$ in part $k$, an extent with onset $o$ and duration $d$
on a stream of $c$ channels covers the elements

```math
\big[(s_{\mathit{start}} + o)\,c,\ \ (s_{\mathit{start}} + o + d)\,c\big)
```

of `part-<k>.npy`'s data. `fits_in` (`recording.rs:2048-2050`) first requires $o \ge 0$, $d > 0$ and
$o + d \le s_{\mathit{rows}}$, so an extent can never read into the next span of the same part. Maps stay valid while
the store quarantines or collects the artifact, because the store only renames or unlinks published files
(`crates/the-store/src/mmap.rs:1-8`).

In Rust, through the facade. This compiles against the current API, and was run on the real store:

```rust
use the::ingest::pinned_dataset;
use the::ir::EventKind;
use the::ir::layout::{event, extent};
use the::store::{Store, default_root};

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let store = Store::open(default_root()?)?;
  let Some((key, dataset)) = pinned_dataset(&store, "zuco1")? else {
    return Err("zuco1 is not built: run `the ingest build --dataset zuco1`".into());
  };
  let index = dataset.index();
  println!("{key}: {} recordings, {} subjects, texts {:?}", index.recordings.len(), index.subjects.len(), index.texts);

  // Opening a recording maps its tables; nothing is copied until a slice is read.
  let recording = dataset.recording(&store, &index.recordings[0])?;
  let eeg = recording.stream_index("eeg").ok_or("no eeg stream")?;
  let channels = recording.streams()[eeg].meta.montage.channels.len();
  let events = recording.events()?;
  let sentence = recording
    .extents()?
    .iter()
    .find(|row| {
      let kind = usize::try_from(row[extent::EVENT]).map(|e| events[e][event::KIND]);
      row[extent::STREAM] == i64::try_from(eeg).unwrap_or(-1) && kind == Ok(EventKind::Sentence.code())
    })
    .ok_or("no sentence on the eeg stream")?;
  let samples = recording.extent_samples(sentence)?;
  println!("{}: first sentence {} rows x {channels} channels", recording.meta().id.subject, samples.len() / channels);
  Ok(())
}
```

```text
5d32da198dc07724f7c1a8f3955f39c75bf4010cff260dd60bf97be49b0d5eb0: 36 recordings, 12 subjects, texts {"sentence": 1039, "word": 7164}
ZAB: first sentence 1837 rows x 105 channels
```

Writing is the mirror image. `RecordingWriter` refuses anything that would break an invariant as it is added. The
smallest complete program is `cargo run -p the-ir --example lower_and_read`, which needs no data:

```text
capabilities: text.sentence, text.word, neural.sentence, neural.fixation, events.word, gaze.features, montage.positions, subjects.multi, stimuli.shared
texts: {"sentence": 1, "word": 6}, shared with two or more subjects: 1
unmet requirement: neural.trial|neural.word_onset
S01: "The cat sat on the mat." (871219204542252d), 250 samples x 3 channels
S02: "The cat sat on the mat." (871219204542252d), 250 samples x 3 channels
```

Both subjects' sentences have one id, `871219204542252d`, although the example writes the sentence with a double
space. From Python, `the.ir.dataset(store, 'zuco1').recording(0).epochs('fixation', 'eeg')` yields the same mapped
slices as NumPy arrays ([python.md](python.md)).

## The pinned datasets

Both implemented datasets are built in the local store. Their indexes, read from `dataset.json` under the pins
`dataset.zuco1` and `dataset.zuco2` with a short Python script over `res/store`:

|                | ZuCo 1.0                                                            | ZuCo 2.0                   |
| -------------- | ------------------------------------------------------------------- | -------------------------- |
| index key      | `5d32da198dc0...`                                                   | `0b40683ee352...`          |
| recordings     | 36                                                                  | 36                         |
| subjects       | 12                                                                  | 18                         |
| tasks          | NR, SR, TSR                                                         | NR, TSR                    |
| texts          | 1,039 sentences, 7,164 words                                        | 663 sentences, 4,794 words |
| `shared_texts` | 1,039                                                               | 663                        |
| capabilities   | 11 of 14: all but `text.label`, `neural.word_onset`, `neural.trial` | the same 11                |

One recording, ZuCo 1.0 subject ZAB, task NR (`recording.json` of key `588cc03a3c56...`): stream `eeg` (neural,
500 Hz, 105 channels, 3 parts, 802,139 rows, 640 spans) and stream `gaze` (500 Hz, 4 channels, 610,728 rows, 6,147
spans). It has 300 sentence, 6,588 word and 6,151 fixation events, 12,826 extents and 12 features. Its form is
`segmented`. How ZuCo is lowered is in [datasets/zuco.md](datasets/zuco.md), and how to lower a new dataset is in
[adding-a-dataset.md](adding-a-dataset.md).
