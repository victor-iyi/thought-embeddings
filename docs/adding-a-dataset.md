# Adding a dataset

An adapter is the only dataset-specific code the engine runs. It says where the files are, how they split into
units, optionally how to parse a bespoke format losslessly, and how to lower one unit into one THE-IR recording. The
engine (`the-ingest`) does everything else, the same way for every dataset: fetch, read each byte once, cache every
stage in the store, run units largest first on every core, check parity, index and pin
([ingest.md](ingest.md)).

The worked example is `crates/the-ingest/examples/csv_dataset.rs`: a complete adapter in about 240 lines, run through
the engine twice. `cargo run -p the-ingest --example csv_dataset` needs no data and prints:

```text
first build: 2 recordings lowered, 1 sentences shared across subjects, verified: false
  why: no independent reader of csv-demo's source exists to check the parse against
  S1.csv -> 38 bytes, BLAKE3 14ee532acd08d9992fcecb1b92af922306036f5b4d98eec2a5776023976ccfec
  S2.csv -> 21 bytes, BLAKE3 8de100fbb2fb44fe50145383e949d025d206adc873492dca2843cdc2dea12f68
second build: nothing done = true, same dataset index = true
```

The real adapters are ZuCo's (`the_data::zuco1`, `the_data::zuco2`, [datasets/zuco.md](datasets/zuco.md)).

- [The contract](#the-contract)
- [Where code goes](#where-code-goes)
- [Step by step](#step-by-step)
- [What re-keys](#what-re-keys)
- [Checklist](#checklist)

## The contract

Three traits in `crates/the-adapter/src/adapter.rs`, re-exported by `the-ingest`:

```mermaid
classDiagram
  class Adapter {
    <<trait>>
    id() str
    card() DatasetCard
    remote() Option~Remote~
    place(remote_path) Option~String~
    descend(remote_folder) bool
    expected() str
    discover(root) Vec~Unit~
    native() Option~Native~
    lowering() Producer
    lowering_params() Value
    lower(input, sources, dir, job) Vec~FileEntry~
  }
  class Native {
    <<trait>>
    kind() str
    producer() Producer
    params() Value
    groups() list
    parse(unit, sources, dir, job) Vec~FileEntry~
    summary(artifact) Value
    parity() Option~Parity~
  }
  class Parity {
    <<trait>>
    producer() Producer
    digest(native, cancel) bytes
    compare(ours, theirs) Compared
  }
  Adapter ..> Native : native()
  Native ..> Parity : parity()
```

| Trait     | Required                                                  | Has a default                                                                                                  | Lines                |
| --------- | --------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | -------------------- |
| `Adapter` | `id`, `card`, `expected`, `discover`, `lowering`, `lower` | `remote` (none), `place` (download nothing), `descend` (list all), `native` (none), `lowering_params` (`null`) | `adapter.rs:339-424` |
| `Native`  | `kind`, `producer`, `parse`                               | `params` (`null`), `groups` (empty), `summary` (`null`), `parity` (none)                                       | `adapter.rs:221-284` |
| `Parity`  | `producer`, `digest`, `compare`                           | none                                                                                                           | `adapter.rs:288-315` |

How the engine calls them:

```mermaid
sequenceDiagram
  participant E as "the-ingest engine"
  participant A as "your Adapter"
  participant S as "the-store"
  E->>A: discover(root)
  A-->>E: units
  loop each unit, largest first
    opt adapter has a native parse
      E->>S: get_or_create(kind, producer, params, fingerprints)
      S->>A: parse(unit, sources, dir, job)
    end
    E->>S: get_or_create(ir.recording, lowering(), lowering_params, inputs)
    S->>A: lower(input, sources, dir, job)
  end
  E->>S: publish source and dataset indexes, pin both
  Note over E,A: verify, later: Parity digest and compare per unit
```

An adapter never touches the store, threads or pins (`adapter.rs:7-8`). It reads `Source`s the engine opens, writes
into the staging `dir` it is given, polls `job.check()` and reports `job.progress(bytes)`.

## Where code goes

Rule 8 of `CLAUDE.md`: nothing outside a dataset's adapter reads a source format or names a dataset.

```text
crates/
├── the-adapter/src/            the contract, and format readers several datasets share
│   ├── adapter.rs              Adapter, Native, Parity, Unit, Job, Lowering
│   ├── mat/ mat73/ hdf5/       MAT v5, MAT v7.3, HDF5 (a new shared reader, such as EDF, goes here)
│   ├── parity.rs samples.rs    digest comparison, sample precision
│   └── source.rs               Source: a file read once, hashed in the same pass
├── the-data/src/
│   ├── lib.rs                  ADAPTERS, IMPLEMENTED: list the new adapter here
│   ├── <id>/                   YOUR DATASET: identity, card, units, native parse, lowering
│   └── <family>/               code two datasets of one family share (as zuco/ for zuco1 and zuco2)
├── the-ingest/                 the engine: no dataset code
└── the-ir/                     THE-IR: no dataset code
datasets/registry.toml          the dataset's record; status = "implemented", adapter = "the_data::<id>"
tools/parity/                   an independent reader, where one exists
```

- `the-data` depends on `the-adapter`, never on `the-ingest`; a test in `the-store`'s lockfile module enforces it
  (`crates/the-store/src/lockfile.rs:480-519`).
- An adapter's artifacts are keyed on its crate's dependency closure, so `the-adapter` stays narrow: a reader added
  there re-keys every dataset's artifacts.

## Step by step

### 1. Identity: id, card, one version

`csv_dataset.rs:32-72`. One `DATASET` constant and one `ADAPTER_VERSION` feed the card, every recording's
provenance and the lowering's producer, so they cannot disagree:

```rust
const DATASET: &str = "csv-demo";
const ADAPTER_VERSION: u32 = 1;

fn card(&self) -> DatasetCard {
  DatasetCard { id: DATASET.to_owned(), adapter: DATASET.to_owned(), adapter_version: ADAPTER_VERSION, /* ... */ }
}
```

The card's `preprocessing` lists everything the source already did to the data (ZuCo's: `zuco1/mod.rs:169-179`).

### 2. Where the files are: `remote`, `place`, `descend`

Optional. ZuCo returns `Remote::Osf { project }` and places only `Matlab files/results*.mat`, listing only task
folders (`zuco/adapter.rs:141-162`), so `the ingest fetch` downloads 36 files rather than hundreds of GB.

### 3. Discovery: files -> units

`csv_dataset.rs:74-102`. One `Unit` per recording: its files (relative to the source folder), subject, session,
task and byte count. `expected()` is quoted by the error when nothing is found. The engine sorts units and starts
the largest first.

### 4. A native parse, if the format is bespoke

Optional. When the source is hard to read (MAT, HDF5), implement `Native`: a lossless parse into an artifact cached
per unit by its source's bytes. `parse` reads each source front to back once (`Source` hashes as it reads) and
returns the entries of files it hashed while writing. `groups()` names directory prefixes that get their own group
hash, so a lowering that reads one group is not redone when another changes. The facade's `pipeline` example shows a
native parse into an NPY table (`crates/the/examples/pipeline.rs`); ZuCo's is `zuco/adapter.rs:246-315`.

### 5. Parity, where an independent reader exists

Optional, on `Native::parity`. `digest` turns the native artifact into JSON in the independent reader's format;
`compare` sets the two side by side. `the_adapter::parity` gives `Digest`, `to_json` and `compare_json`, so a
digest keyed by path pattern needs no comparison code of its own (`zuco/adapter.rs:317-336`). The reference digests
are written by `tools/parity` into `res/parity/<id>`; `the ingest verify` marks the indexes verified only if every
unit passes.

### 6. The lowering's producer

`csv_dataset.rs:104-108`:

```rust
fn lowering(&self) -> Producer {
  producer!("example/csv-demo-lower", ADAPTER_VERSION)
}
```

`producer!` takes the closure of the crate it is written in. Put vendored data the lowering reads (a channel table)
in `lowering_params`, by hash, so a corrected table re-lowers (`zuco/adapter.rs:211-214`).

### 7. The lowering

`csv_dataset.rs:110-201`: one streaming pass over the unit's file with `the_ir::RecordingWriter`:

| Call                                                           | Makes                                                  |
| -------------------------------------------------------------- | ------------------------------------------------------ |
| `RecordingWriter::create(dir, id, form, provenance, features)` | the recording, with its `RecordingId` and `Provenance` |
| `add_stream(name, kind, rate_hz, rate_source, montage)`        | a stream with its montage                              |
| `append_span(stream, samples, ..)`                             | a span of samples                                      |
| `text(level, text)`                                            | a text by content id                                   |
| `add_event(Event { .. })`                                      | an event (sentence, word, fixation)                    |
| `add_extent(event, stream, span, start, len)`                  | the samples an event covers                            |
| `finish()`                                                     | the files, checked                                     |

Every source content not lowered goes into `provenance.omissions` with a count and a reason. The IR's model and files
are in [ir.md](ir.md).

### 8. Register it

1. `crates/the-data/src/<id>/mod.rs`, declared in `lib.rs`.
2. Add the adapter to `ADAPTERS` and its id to `IMPLEMENTED` (`crates/the-data/src/lib.rs:33-36`); a test checks each
   adapter is listed once under its own id (`lib.rs:81-88`).
3. In `datasets/registry.toml`, set `status = "implemented"` and `adapter = "the_data::<id>"`; a test in
   `registry.rs` checks it equals the adapter card's `adapter`.
4. A synthetic fixture test: write a tiny source with a test writer (`the_adapter::mat::testing`,
   `the_adapter::mat73::testing`) and build it (as `crates/the-data/tests/synthetic` and the `zuco_walkthrough`
   example do).
5. A parity check against an independent reader, where one exists.

Then:

```sh
the ingest build  --dataset <id> --source <folder>
the ingest verify --dataset <id>
```

## What re-keys

A key hashes kind, producer (name, version, closure), canonical params and inputs ([store.md](store.md#the-key)).
For an adapter author:

| You change                                        | Re-runs                                                                      |
| ------------------------------------------------- | ---------------------------------------------------------------------------- |
| lowering code, version unchanged                  | nothing: old recordings are served. Bump `ADAPTER_VERSION` when bytes change |
| `ADAPTER_VERSION`                                 | every recording of the dataset, then the dataset index                       |
| the native producer's version or `Native::params` | every native parse, then every lowering                                      |
| `lowering_params` (a vendored table)              | every recording                                                              |
| the card only                                     | the dataset index alone (cheap)                                              |
| a source file                                     | that unit's parse; its lowering only if a group it reads changed             |
| a dependency of `the-data`                        | every artifact of every `the-data` producer                                  |

The full table, with the code behind each row, is [architecture.md](architecture.md#what-re-keys-the-store).

## Checklist

- [ ] `the-data/src/<id>/`, no dataset code anywhere else
- [ ] card with every preprocessing step the source did
- [ ] `discover` and `expected`; `remote`/`place`/`descend` if published
- [ ] `Native` when the format is bespoke; `Parity` when an independent reader exists
- [ ] one `ADAPTER_VERSION` for card, provenance and `producer!`
- [ ] every omission counted, with its reason
- [ ] listed in `ADAPTERS` and `IMPLEMENTED`; `registry.toml` updated
- [ ] synthetic fixture test; `scripts/check.sh` green
