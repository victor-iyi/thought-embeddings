# Getting a dataset in

Every dataset is turned into one layout, [THE-IR](glossary.md#ir), once. Only the dataset's
[adapter](glossary.md#adapter) knows its file format. Everything after it reads THE-IR and names no dataset. The list
of datasets and what each one offers is the [dataset registry](../datasets/README.md).

## The path of a dataset

![Fetch fills the source folder, build parses and lowers one unit per job, largest first on every core, the index is
pinned once all are in, and verify checks each parse against an independent reader.](img/data-path.svg)

The adapter does the two dataset-specific steps. The optional [native parse](glossary.md#native-parse) is a lossless
copy of a hard format into easy files. The [lowering](glossary.md#lowering) writes one recording per
[unit](glossary.md#unit-source), the files of one recording. The engine does the rest. Every step makes an
[artifact](glossary.md#artifact) in the [store](glossary.md#store), so no step runs twice
([architecture](architecture.md)). The crates are `the-adapter` (the contract), `the-data` (the adapters), `the-ingest`
(the engine) and `the-ir` (the layout).

## THE-IR: one recording

![A fixation finds its eeg rows through an extent, and the sentence "the cat sat" finds its bytes through its content
id.](img/ir-recording.svg)

A [recording](glossary.md#recording) is one subject doing one task. It is one folder of NPY and JSON files, so
`numpy.load(path, mmap_mode='r')` opens any table without this project.

The figure follows two lookups. A fixation [event](glossary.md#event) finds its samples through an
[extent](glossary.md#extent): a [span](glossary.md#span) of a [stream](glossary.md#stream), an onset counted from the
span's start, and a duration in rows. The sentence finds its text through its [content id](glossary.md#content-id), a
hash of its level and its normalised text. The same sentence has the same id everywhere, so "two subjects read the
same sentence" is a join on an id. [Features](glossary.md#feature) add values per event, such as how often a word was
fixated. The figure's numbers are the synthetic `reading` dataset's first recording (`the.view.synthetic`).

| File                          | Holds                                                            |
| ----------------------------- | ---------------------------------------------------------------- |
| `recording.json`              | who and what, the streams and their montages, counts, provenance |
| `streams/<name>/part-<k>.npy` | the samples, `(rows, channels)` f32                              |
| `streams/<name>/spans.npy`    | which rows of which part each span covers                        |
| `events.npy`                  | per event: kind, parent, word index, ordinal, timing, role       |
| `event_texts.npy`             | the content ids each event names, row for row with `events.npy`  |
| `extents.npy`                 | event, stream, span, onset, duration                             |
| `features.npy`                | one column per feature; NaN where the source gave none           |
| `text/units.npy`, `bytes.npy` | content id -> level and a range of UTF-8 bytes                   |

The columns are named in `crates/the-ir/src/layout/mod.rs`. Whatever an adapter leaves out is listed in
`recording.json` as an [omission](glossary.md#omission), with a count and a reason. To watch two subjects lowered
and joined on one sentence: `cargo run -p the-ir --example lower_and_read`.

## A dataset and its capabilities

![The dataset index computes fourteen capabilities, and a requirement that reading meets and trials does not lets one
run and refuses the other.](img/data-capabilities.svg)

A dataset is a small second artifact: the [dataset index](glossary.md#dataset-index). It holds the
[card](glossary.md#card) (what the dataset is, and what the source already did to the data), one entry per
recording, and all texts merged. It holds no samples. A [capability](glossary.md#capability) is one thing the data
can be used for. Nobody writes the list: it is computed when the index is built
(`crates/the-ir/src/dataset/capability.rs`, `Capability::ALL`).

| Family                                                  | Says                                      |
| ------------------------------------------------------- | ----------------------------------------- |
| `text.sentence`, `text.word`, `text.label`              | which texts exist                         |
| `neural.sentence`, `.fixation`, `.word_onset`, `.trial` | which events have neural samples          |
| `events.word`, `gaze.stream`, `gaze.features`           | word events, a gaze stream, word measures |
| `montage.positions`                                     | every neural channel has a position       |
| `subjects.multi`, `tasks.multi`, `stimuli.shared`       | several subjects, tasks; texts they share |

An experiment never names a dataset. It names [requirements](glossary.md#requirement), such as
`neural.fixation|neural.word_onset` (either will do). Any dataset that meets them can run it, and one that does not
is refused before any work. So a new dataset needs no change outside its adapter. The lamps in the figure are what
`the.view.synthetic` builds as `reading` and `trials`.

## The ingest engine

![A file slides under one read head, and each byte goes both to the parse and to the hash, so the fingerprint needs
no second read.](img/ingest-single-read.svg)

The [engine](glossary.md#engine) needs the parse of a source file and its [fingerprint](glossary.md#fingerprint),
which keys the artifact. Both come from [one read](glossary.md#single-read). A byte the parse skips is hashed by
`finish`, at the end. How many bytes are read, per byte of the file:

| Read order                                               | Bytes read ÷ file size           |
| -------------------------------------------------------- | -------------------------------- |
| front to back                                            | 1.00: the hash shares every byte |
| seek ahead: reads bytes 0 to 10, then 50 to 60, of 100   | 1.10: `finish` hashes 10 to 100  |
| HDF5, hashing: gaps read in order, in pieces up to 8 MiB | 2.18 (2925.2 MB)                 |
| HDF5, fingerprint known: the parse seeks freely          | 1.18 (1585.1 MB)                 |

The HDF5 rows are the megabytes read that `cargo run --release -p the-adapter --example mat73_read -- <file>` prints
for `resultsYAC_NR.mat` of ZuCo 2.0 (1,340,390,157 bytes), divided by the file's size.

| Call   | What it promises                                                                                   |
| ------ | -------------------------------------------------------------------------------------------------- |
| fetch  | several files at once, largest first; a stopped download resumes; each file is checksummed         |
| build  | one read per file; units run largest first on every core; a rerun skips what the store already has |
| verify | each native parse is checked against an [independent reader](glossary.md#independent-reader)       |

```sh
the ingest fetch  --dataset zuco2          # download into res/data/zuco2 (or $THE_DATA/zuco2)
the ingest build  --dataset zuco2          # parse, lower to THE-IR, index, pin; --fetch does both
the ingest verify --dataset zuco2          # parity against res/parity/zuco2
```

A stopped build keeps its finished units, and the next run does only the rest
(`cargo run -p the-ingest --example resume_build`). Nothing is pinned unless every unit succeeded, and a dataset is
[verified](glossary.md#verified) only when every unit passed. The code is `crates/the-ingest/src/engine`.

## Adding a dataset

![Six numbered, ticked steps, each in the dataset's own places (registry, adapter file, list, test, reader, build and
verify), beside the crates after the engine, locked and unchanged.](img/data-add-dataset.svg)

The adapter is one file, `crates/the-data/src/<id>.rs`, or a folder when it holds several files. Step 3 also adds the
id to `IMPLEMENTED`, beside `ADAPTERS`. Step 6 sets `status = "implemented"` by hand; the test
`the_compiled_registry_parses_and_marks_every_adapter_implemented` checks it.

The contract is four types in `crates/the-adapter/src` (`adapter/mod.rs`, `adapter/native.rs`, `adapter/verify.rs`,
`source.rs`). The engine does the rest, the same way for every dataset.

| Type      | You write                                                                                      | Needed when                  |
| --------- | ---------------------------------------------------------------------------------------------- | ---------------------------- |
| `Adapter` | `id`, `card`, `expected`, `discover` (files -> units), `lowering`, `lower` (unit -> recording) | always                       |
| `Adapter` | `remote`, `place`, `descend`: where the files are published                                    | the dataset can be fetched   |
| `Native`  | `parse`: a lossless, cached copy of the source into easy files                                 | the format is hard to read   |
| `Parity`  | `digest`: the parse as a small JSON digest                                                     | an independent reader exists |
| `Source`  | nothing: the engine hands you each file, and hashes it as you read                             | always; read front to back   |

The smallest complete adapter is `cargo run -p the-ingest --example csv_dataset`, one file with every step marked.

**The rule:** nothing outside a dataset's adapter reads a source format or names a dataset. A format reader several
datasets share goes in `the-adapter`; code a family shares goes in its own folder, as `crates/the-data/src/zuco`.

## ZuCo

![Fixation slots slide along the sentence EEG in eeg.npy: a slice matches and becomes a pointer, the rest are
stored whole, and bars to scale show about 94 slices in 100 in two real files.](img/zuco-fixation-samples.svg)

[ZuCo](glossary.md#zuco) is people reading English sentences under EEG and eye tracking, one
[results file](glossary.md#results-file) per subject and task. One module, `crates/the-data/src/zuco`, parses, digests
and lowers both corpora. `crates/the-data/src/zuco1.rs` and `crates/the-data/src/zuco2.rs` keep only what differs:

|                    | ZuCo 1.0 (`zuco1`)                 | ZuCo 2.0 (`zuco2`)                        |
| ------------------ | ---------------------------------- | ----------------------------------------- |
| File format        | MAT v5, compressed                 | MAT v7.3 (HDF5)                           |
| Samples            | `single`: adopted as stream parts  | `double`: rounded to f32, as an omission  |
| Tasks              | SR, NR, TSR                        | NR, TSR                                   |
| Source's pipeline  | Automagic 1.4.6, notch at 49-51 Hz | Automagic 2.3.8, 50 Hz low-pass, no notch |
| Independent reader | scipy                              | h5py                                      |

The native parse writes [L2](glossary.md#l2), everything the file holds (`crates/the-data/src/zuco/layout.rs`). ZuCo
stores each fixation's EEG as its own copy. In the two files drawn (`resultsZAB_NR.mat` and `resultsYAC_NR.mat`; the
counts are each file's `summary.segments.eeg` in the source index) about 94 slots in 100 are a run of rows of their
sentence's EEG, the [sentence buffer](glossary.md#sentence-buffer). L2 stores a pointer to that run, so no sample is
stored twice. For [parity](glossary.md#parity), `tools/parity` reads the same files with scipy or h5py and writes one
[reference digest](glossary.md#reference-digest) per file; `verify` compares them pattern by pattern.

```sh
uv run --project tools/parity python -m parity res/data/zuco2/'Matlab files'/*.mat --dataset zuco2   # then verify
cargo run -p the-data --example zuco_walkthrough                   # a tiny file through every step, no data needed
cargo run --release -p the-data --example ir_matches_l2 -- zuco2   # every recording sample against L2
```

## File formats

![A MAT v5 file read in six numbered marks, front to back: the header, a tag, a zlib stream that inflates into one
struct, and that struct's 300 elements, read one at a time.](img/fmt-mat-v5-compressed.svg)

![Arcs hop through an HDF5 file from the superblock to one dataset's chunks, which fill that dataset's 4760 rows in
parallel.](img/fmt-hdf5-file-map.svg)

A [MAT v5](glossary.md#mat-v5) file is a chain: each variable starts with a tag that gives its length, so it is read
front to back, inflating as it goes. A [MAT v7.3](glossary.md#mat-v73) file is [HDF5](glossary.md#hdf5): nothing is
found by position, and a reader follows addresses from the superblock. Both readers hand out the same value trees
and stream a struct array one element at a time, so the code after them is shared.

| Format   | MATLAB flag         | Reader                                   | `cargo run -p the-adapter --example` |
| -------- | ------------------- | ---------------------------------------- | ------------------------------------ |
| MAT v5   | `-v5`, `-v6`, `-v7` | `crates/the-adapter/src/mat`             | `mat_tree`, `mat_stream`             |
| MAT v7.3 | `-v7.3`             | `crates/the-adapter/src/mat73`           | `mat73_read`                         |
| HDF5     | (under v7.3)        | `crates/the-adapter/src/hdf5`, pure Rust | `hdf5_walk`                          |

The HDF5 reader accepts the subset MATLAB writes and refuses anything else with a typed error. A reader for a new
shared format (EDF, BrainVision) goes beside these. `the ingest probe <file.mat>` prints the schema of a MAT v5 file.

## From Python

```python
import the
from the import ir

store = the.Store()
the.ingest.fetch(store, 'zuco1')  # optional: build(..., fetch=True) does both
zuco = the.ingest.build(store, 'zuco1')  # parse, lower, index, pin; a rerun does no work
the.ingest.verify(store, 'zuco1')  # parity against res/parity/zuco1

print(sorted(zuco.capabilities), zuco.missing(['neural.word_onset | neural.fixation']))  # have; lack

recording = zuco.recording(0)
for event, samples in recording.epochs('fixation', 'eeg'):
    ...  # (rows, channels) float32, mapped read-only (a copy when an event spans several extents)

texts = zuco.texts()  # content id -> (level, text)
assert ir.dataset(store, 'zuco1') == zuco  # later: read back without building
```

The calls do what the commands do. ZuCo's L2 reads from `the.data` (`zuco1`, `zuco2`). Runnable scripts are in the
[Python examples](../bindings/python/examples/README.md).
