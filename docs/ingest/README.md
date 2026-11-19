# The ingest engine

The [engine](../glossary.md#engine) (`the-ingest`) turns a dataset's source files into THE-IR
[recordings](../glossary.md#recording) in the [store](../glossary.md#store). It does this once, and the same way for
every dataset. Everything that is special to one dataset comes from that dataset's [adapter](../glossary.md#adapter).

The engine has three calls. Each has a command with the same name ([Data and the store](../guide/data-and-store.md)).

| Call     | What it does                                                                | Page                       |
| -------- | --------------------------------------------------------------------------- | -------------------------- |
| `fetch`  | downloads the published files into the source folder                        | [Fetching](fetch.md)       |
| `build`  | parses and lowers every unit, then writes and pins two indexes              | this page, [Jobs](jobs.md) |
| `verify` | checks each native parse against an independent reader, updates the indexes | [Verify](verify.md)        |

On this page:

- [The build, end to end](#the-build-end-to-end)
- [The single-read decision](#the-single-read-decision)

## The build, end to end

A dataset's source is split into [units](../glossary.md#unit-source). A unit is the files of one recording. One
[job](../glossary.md#job) takes one unit from start to finish:

1. the [native parse](../glossary.md#native-parse), if the adapter has one: source files -> native artifact;
2. the [lowering](../glossary.md#lowering): native artifact (or the source files) -> one recording.

Because a job does both steps, one unit is lowered while other units are still being parsed.

```mermaid
flowchart TD
  sweep["remove staging left by interrupted runs"] --> discover["ask the adapter for the units"]
  discover --> order["sort the units, largest first"]
  order --> run["run the units, at most jobs at once"]
  subgraph unit["one unit's job"]
    direction TB
    read{"how must the source be read?"} --> native["native parse -> native artifact"]
    native --> lower["lowering -> recording"]
  end
  run --> unit
  unit --> settle["collect: all done, cancelled, or every failure named"]
  settle --> source["publish the source index"]
  source --> dataset["publish the dataset index"]
  dataset --> pin["pin source.&lt;id&gt;, then dataset.&lt;id&gt;"]
```

| Step                  | File                                      | Function                            |
| --------------------- | ----------------------------------------- | ----------------------------------- |
| the whole build       | `crates/the-ingest/src/engine/build.rs`   | `build`                             |
| find and check units  | `crates/the-ingest/src/engine/build.rs`   | `discover`                          |
| one unit's job        | `crates/the-ingest/src/engine/build.rs`   | `run_unit`                          |
| read the source once  | `crates/the-ingest/src/engine/sources.rs` | `from_sources`                      |
| run and collect       | `crates/the-ingest/src/jobs/mod.rs`       | `run`, `settle`                     |
| write the two indexes | `crates/the-ingest/src/engine/publish.rs` | `publish_source`, `publish_dataset` |

Rules the build keeps:

- Every step that makes something makes a store [artifact](../glossary.md#artifact). The step runs only if the store
  lacks that artifact.
- Unit names must be unique. Two units with one name stop the build before any work (`discover`).
- Both indexes are published before either is [pinned](../glossary.md#pin). So the two pins never name indexes from two
  different builds.
- One failed unit fails the build with `IngestError::Files`, which names every failed unit. The units that finished
  stay in the store. Nothing is pinned.
- A cancelled build returns `IngestError::Cancelled` once its running units have stopped. Nothing is pinned.

### Early cutoff

A recording is keyed by what the lowering reads. With a native parse, that is the hash of each
[group](../glossary.md#group) of files the adapter names in `Native::groups` (ZuCo names three: `GROUPS` in
`crates/the-data/src/zuco/layout.rs`). With no groups it is the whole native artifact. With no native parse it is the
source files' [fingerprints](../glossary.md#fingerprint).

So a new native artifact whose groups hash the same gives the same recording key, and the lowering does not run
again. This is [early cutoff](../glossary.md#early-cutoff) (`lowering_inputs` in
`crates/the-ingest/src/engine/recipes.rs`).

## The single-read decision

A big source file should come off the disk once. The engine needs two things from it: the parse, and its fingerprint
(the BLAKE3 hash of its bytes, which keys the artifact). So the parse and the hash share [one
read](../glossary.md#single-read).

For each unit the engine picks the cheapest of three ways (`from_sources`):

| What the store knows about the unit's files                                        | What the engine does                                                    | Bytes read          |
| ---------------------------------------------------------------------------------- | ----------------------------------------------------------------------- | ------------------- |
| every fingerprint is cached                                                        | looks the artifact up; on a [hit](../glossary.md#hit) no file is opened | none on a hit       |
| a fingerprint is lost, but the bytes look unchanged and the store has the artifact | hashes the file, then looks the artifact up; no parse                   | each lost file once |
| anything else (a first build)                                                      | the parse reads the files and hashes the unknown ones in the same pass  | each file once      |

A fingerprint is cached under the file's path, size, times and inode. A folder that is mounted again, copied or
restored, a `chmod` or a `touch` loses the fingerprint without changing a byte. The second row covers this. Two things
can say the bytes look unchanged (`seen` in `crates/the-ingest/src/engine/sources.rs`):

- the store's own record, when the file's size and modification time are the recorded ones;
- the last pinned source index, when the file has the size it recorded.

There is one exception to "once". If a file in the second row hashes to other bytes after all, the parse reads it a
second time. The engine logs that case.

When the fingerprints are known but the store lacks the artifact, the parse runs without hashing. The engine then
checks each file again after the parse. A file that changed while it was read fails its unit with
`StoreError::SourceChanged`, so nothing is published under a stale fingerprint.

### Reading in order

In the third row the file is read through `SourceReader` (`crates/the-store/src/sources/reader.rs`). It hashes bytes
only in order from the start:

| What the parse does | What gets hashed                                               |
| ------------------- | -------------------------------------------------------------- |
| reads front to back | every byte, as it passes; `finish` then reads nothing more     |
| seeks ahead         | nothing past the gap; `finish` reads and hashes the rest later |
| seeks back          | nothing again; those bytes were hashed once already            |

![Three ways a parse reads a file, each drawn as a bar from the first byte to the last. One pass: every byte is read
once and hashed as it passes, 100 bytes read for a 100-byte file. Seek ahead: the parse skips bytes 10 to 50, so
finish reads bytes 10 to 100 afterwards and bytes 50 to 60 are read twice, 110 bytes read. HDF5, a sketch that is not
to scale: the parse reads the start of the file, then a place near its end, then behind that place. In order, the gap
before the second read is read first and every byte up to the frontier is hashed, 2.18 bytes read per file byte; out
of order, the parse seeks over the gap and only its own reads happen,
1.18.](../img/ingest-single-read.svg)

How to read the figure:

- The top two rows are the 100-byte file of the tests in `crates/the-store/src/sources/tests.rs`
  (`a_front_to_back_read_hashes_every_byte_in_read_so_finish_reads_nothing_more` and
  `a_seek_ahead_leaves_a_gap_and_a_seek_back_rehashes_nothing`). In the second row the parse reads 10 + 10 bytes and
  `finish` reads 90, which makes 110.
- The HDF5 rows are a sketch of the order of the reads. They are not to scale. What lies past the frontier is left
  for `finish`.
- The two HDF5 numbers are for `resultsYAC_NR.mat` of ZuCo 2.0 (1,340,390,157 bytes). They are what
  `cargo run --release -p the-adapter --example mat73_read -- <file>` prints: 2925.2 MB read in order, 1585.1 MB out
  of order. The example counts the reader's own reads through a plain file, so any tail `finish` would read is not in
  them.

So a parse that seeks around is still correct, but it reads some bytes twice. An adapter can ask
`Source::is_hashing()` (`crates/the-adapter/src/source.rs`) and read in file order while the answer is yes. ZuCo's
native parse does this: it picks `ReadOrder::FileOrder` or `ReadOrder::ByAddress`
(`crates/the-data/src/zuco/adapter/mod.rs`). The HDF5 reader's two modes are in
[MAT v7.3 reader](../formats/mat-v73-hdf5/reader.md).

A downloaded file never needs the hashing pass. `fetch` computes the fingerprint from the bytes as they arrive.

This block runs as a test. It shows both sides of `Source`:

```rust
use std::io::Read;

use the_adapter::Source;
use the_store::Store;

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  std::fs::write(dir.path().join("a.bin"), b"some bytes")?;
  let store = Store::open(dir.path().join("store"))?;

  // First pass: unknown fingerprint, so the source hashes as it is read.
  let mut source = Source::open(&store, dir.path(), "a.bin", false)?;
  assert!(source.is_hashing());
  source.read_to_end(&mut Vec::new())?;
  let key = source.finish()?.ok_or("a hashing source returns its fingerprint")?;

  // The store remembers it: the next open reads the file without hashing.
  assert_eq!(store.cached_fingerprint(dir.path().join("a.bin"))?, Some(key));
  assert!(!Source::open(&store, dir.path(), "a.bin", true)?.is_hashing());
  Ok(())
}
```

Units and jobs, what a rerun skips, the artifacts and pins a build leaves, and the constants are on
[The ingest engine: units, jobs and reruns](jobs.md).
