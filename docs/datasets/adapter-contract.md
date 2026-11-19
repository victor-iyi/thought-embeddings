# The adapter contract

An [adapter](../glossary.md#adapter) is the only code that knows one dataset. This page lists what an adapter must
write, and what the [engine](../glossary.md#engine) hands it. All of it lives in the crate `the-adapter`, and
`the-ingest` re-exports it.

To write an adapter step by step, read [Adding a dataset](adding-a-dataset.md). How the engine runs one is in
[The ingest engine](../ingest/README.md).

On this page:

- [Who does what](#who-does-what)
- [The three traits](#the-three-traits)
- [What the engine hands you](#what-the-engine-hands-you)
- [The ahead helper](#the-ahead-helper)
- [Shared format readers](#shared-format-readers)
- [Where code goes](#where-code-goes)

## Who does what

| The adapter says                                 | The engine does                                         |
| ------------------------------------------------ | ------------------------------------------------------- |
| the dataset's id and [card](../glossary.md#card) | downloads the files, with resume and checksums          |
| where the files are published                    | reads each source byte once and fingerprints it         |
| which files make up which unit                   | stores every stage as an artifact, so nothing is redone |
| how to parse a hard format (optional)            | runs units side by side, largest first                  |
| how to check that parse (optional)               | checks parity, writes the indexes, pins them            |
| how to lower one unit into one recording         | cancels cleanly and reports progress                    |

An adapter never touches the [store](../glossary.md#store) or the [pins](../glossary.md#pin). It starts no threads of
its own. Each unit runs on a rayon pool the engine lends it, so a parallel loop inside a parse or a lowering lands on
that pool.

## The three traits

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

| Trait     | You must write                                            | Has a default                                                                                                  | File                                       |
| --------- | --------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| `Adapter` | `id`, `card`, `expected`, `discover`, `lowering`, `lower` | `remote` (none), `place` (download nothing), `descend` (list all), `native` (none), `lowering_params` (`null`) | `crates/the-adapter/src/adapter/mod.rs`    |
| `Native`  | `kind`, `producer`, `parse`                               | `params` (`null`), `groups` (none), `summary` (`null`), `parity` (none)                                        | `crates/the-adapter/src/adapter/native.rs` |
| `Parity`  | `producer`, `digest`                                      | `compare` (pattern by pattern, `compare_json`)                                                                 | `crates/the-adapter/src/adapter/verify.rs` |

Which optional parts does a dataset need?

| Question                                               | If yes, write                                     |
| ------------------------------------------------------ | ------------------------------------------------- |
| Are the files published at a URL or on OSF?            | `Adapter::remote`, `place`, and perhaps `descend` |
| Is the format hard to read (MAT, HDF5, a binary dump)? | `Native`: a lossless parse, cached per unit       |
| Does another, independent reader of the format exist?  | `Parity`, returned by `Native::parity`            |

What each part means:

- **`Adapter::lower`** writes one [recording](../glossary.md#recording) for one unit. With a native parse it reads the
  native artifact (`Lowering::native`) and `sources` is empty. Without one it reads the unit's `sources` directly.
- **`Native::parse`** is a lossless copy of the source into files that are easy to read. It is cached by the source's
  bytes. A parse that was cancelled leaves nothing behind and starts again from the first byte.
- **`Native::groups`** names directory prefixes of the native artifact. Each gets its own hash. A lowering that reads
  one [group](../glossary.md#group) is not run again when another changes.
- **`Parity::digest`** turns a native artifact into a small JSON [digest](../glossary.md#digest), in the format the
  independent reader writes.
- **`parse` and `lower` return file entries** for files they hashed while writing them. The store hashes every other
  file in `dir`. Returning an empty list is always correct.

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
      E->>S: is the native artifact there?
      S->>A: if not, parse(unit, sources, dir, job)
    end
    E->>S: is the recording there?
    S->>A: if not, lower(input, sources, dir, job)
  end
  E->>S: publish source and dataset indexes, pin both
  Note over E,A: verify, later: Parity digest and compare per unit
```

## What the engine hands you

| Type       | What it is                                                       |
| ---------- | ---------------------------------------------------------------- |
| `Unit`     | the files of one recording, with subject, session, task and size |
| `Source`   | one source file, open for one pass                               |
| `Job`      | the cancel flag and the progress callback of the running unit    |
| `Lowering` | what a lowering reads: the unit and its native artifact, if any  |
| `Remote`   | where the files are published: `Files` or `Osf`                  |

Where they are defined:

- `crates/the-adapter/src/adapter/unit.rs`: `Unit`, `Remote`
- `crates/the-adapter/src/source.rs`: `Source`
- `crates/the-adapter/src/adapter/job.rs`: `Job`
- `crates/the-adapter/src/adapter/mod.rs`: `Lowering`

### `Unit`

A [unit](../glossary.md#unit-source) has a `name` (unique in the dataset), a `subject`, an optional `session` and
`task`, its `files` (relative to the source folder) and their total `bytes`.

- The name identifies the recording. Two units with equal bytes are still two recordings.
- The engine opens the files in the order `files` lists them.
- `bytes` decides the order units start in: largest first.
- `Unit::from_files(root, name, subject, files)` sizes the unit by asking the filesystem. Chain `.session(..)` and
  `.task(..)` to set the rest.

### `Source`

A `Source` implements `Read` and `Seek`. While you read it, the engine fingerprints it, unless the store already
knows the fingerprint. So a source file comes off the disk once.

| Call                            | Use                                                                  |
| ------------------------------- | -------------------------------------------------------------------- |
| `Source::single(sources, unit)` | the one source of a one-file unit; a named error for any other count |
| `source.path()`, `relative()`   | its full path, and its path inside the source folder                 |
| `source.len()`                  | its size when it was opened                                          |
| `source.is_hashing()`           | true while it is being fingerprinted: then read it in file order     |
| `Source::plain(path)`           | open a file with no store and no hashing, to try a parser in a test  |

Read front to back when you can. A parse that seeks ahead still works, but the skipped bytes are read a second time
at the end ([The ingest engine](../ingest/README.md#the-single-read-decision)). You never call `Source::finish`; the
engine does.

### `Job`

| Call                  | Use                                                                  |
| --------------------- | -------------------------------------------------------------------- |
| `job.check()?`        | fails with `IngestError::Cancelled` once the run is cancelled        |
| `job.progress(bytes)` | reports the running total of source bytes consumed, not an increment |
| `job.cancel()`        | the flag itself, for a reader that takes a `Cancel`                  |

Call `job.check()` at least once per second of work, so Ctrl-C stops a long unit and not only the units after it.

## The ahead helper

A parse is often two stages: a reader that decodes items one after another, and a consumer that writes each item.
In one loop, each stage waits for the other. `ahead` lets them overlap (`crates/the-adapter/src/ahead.rs`).

```rust,no_run
use the_adapter::ahead;

fn main() -> Result<(), std::num::ParseIntError> {
  // The producer: any iterator of results. Here, numbers parsed from text.
  let parsed = ["1", "2", "3"].into_iter().map(str::parse::<u32>);

  // The consumer sees the items in order, on the calling thread.
  let mut total = 0;
  ahead(parsed, |number| {
    total += number;
    Ok(())
  })?;

  assert_eq!(total, 6);
  Ok(())
}
```

- While the consumer handles one item, the next is decoded on another thread of the current rayon pool, if one is
  free.
- At most one item is produced ahead. Two items are alive at a time.
- The result is the same as the plain loop. The first error stops the run.
- On a pool of one thread it is the plain loop.
- It pays when both stages are slow: decoding a record of megabytes, not adding two numbers.

The doc example of `Native` in `crates/the-adapter/src/adapter/native.rs` uses `ahead` in a real parse of a MAT
struct array.

## Shared format readers

A reader that several datasets can use lives in `the-adapter`, beside the contract.

| Module    | Reads or does                                                                  | More                                          |
| --------- | ------------------------------------------------------------------------------ | --------------------------------------------- |
| `mat`     | MAT v5 files, streamed one variable or one struct element at a time            | [MAT v5](../formats/mat-v5/README.md)         |
| `mat73`   | MAT v7.3 files, into the same `mat::Value` trees; `Mat73File::from_source`     | [MAT v7.3](../formats/mat-v73-hdf5/README.md) |
| `hdf5`    | the part of HDF5 that MATLAB writes; no C library                              | [MAT v7.3](../formats/mat-v73-hdf5/README.md) |
| `parity`  | `Digest`, `to_json`, `compare_json`: a digest keyed by path pattern            | the module's docs                             |
| `samples` | sample columns of either `Precision`, converted to the `f32` that THE-IR holds | the module's docs                             |
| `probe`   | the schema of any MAT v5 file: a survey before an adapter is written           | the module's docs                             |

The last three are `crates/the-adapter/src/parity/mod.rs`, `crates/the-adapter/src/samples/mod.rs` and
`crates/the-adapter/src/probe.rs`.

Two things help with these readers:

- Both MAT readers hand out a struct array as an iterator of elements, which is what `ahead` takes.
- The `testing` feature adds writers (`mat::testing`, `mat73::testing`), so a test can build a tiny source file in
  memory. The `strategies` feature adds `testing::strategies`, the shared proptest strategies for MAT values.

## Where code goes

Nothing outside a dataset's adapter reads a source format or names a dataset.

```text
crates/
├── the-adapter/src/            the contract, and format readers several datasets share
│   ├── adapter/                Adapter, Lowering (mod.rs), Native, Parity, Unit, Job
│   ├── source.rs  ahead.rs     Source; the ahead helper
│   ├── mat/ mat73/ hdf5/       MAT v5, MAT v7.3, HDF5 (a new shared reader, such as EDF, goes here)
│   └── parity/ samples/        digest comparison, sample precision
├── the-data/src/
│   ├── lib.rs                  ADAPTERS, IMPLEMENTED: list the new adapter here
│   ├── <id>/                   YOUR DATASET: identity, card, units, native parse, lowering
│   └── <family>/               code two datasets of one family share (as zuco/ for zuco1 and zuco2)
├── the-ingest/                 the engine: no dataset code
└── the-ir/                     THE-IR: no dataset code
datasets/registry.toml          the dataset's record; status = "implemented", adapter = "the_data::<id>"
tools/parity/                   an independent reader, where one exists
```

Two rules keep the layout honest:

- `the-data` depends on `the-adapter`, never on `the-ingest`. The test
  `the_real_ingest_closure_reaches_what_it_links_but_not_its_test_tools` in
  `crates/the-store/src/lockfile/tests.rs` checks it.
- An adapter's artifacts are keyed on its crate's dependency [closure](../glossary.md#closure). So `the-adapter` stays
  narrow: a dependency added there [re-keys](../glossary.md#re-key) every dataset's artifacts.
