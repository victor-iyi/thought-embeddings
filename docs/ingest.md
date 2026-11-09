# The ingest engine

How `the-ingest` turns any dataset's source files into pinned THE-IR, once. The commands that drive it are in
[USAGE.md](USAGE.md#data-fetch-build-verify); this page explains what happens underneath. The engine is
dataset-agnostic: everything dataset-specific comes through the `Adapter` trait (`crates/the-adapter/src/adapter.rs`).
The engine is built (`the-ingest` `STATUS.built = true`, `crates/the-ingest/src/lib.rs:53-59`).

- [The build, end to end](#the-build-end-to-end)
- [The single-read decision](#the-single-read-decision)
- [Scheduling: largest first on rayon's pool](#scheduling-largest-first-on-rayons-pool)
- [Verify](#verify)
- [Artifacts and pins](#artifacts-and-pins)
- [Constants](#constants)

## The build, end to end

`build` is `crates/the-ingest/src/engine.rs:245-320`. One job per unit (one recording's source files) runs the unit
start to finish: native parse, then lowering. So lowering overlaps the parsing of other units instead of waiting for the
slowest file.

```mermaid
flowchart TD
  fetch["fetch (optional): download, SHA-256 check, BLAKE3 while streaming"] --> src[("res/data/&lt;id&gt;")]
  src --> sweep["sweep staging (engine.rs:253)"]
  sweep --> discover["adapter.discover, sorted by name, names unique (engine.rs:328-346)"]
  discover --> order["order largest first (engine.rs:267)"]
  order --> run["run units on rayon's pool, at most jobs at once (jobs.rs:118-148)"]
  subgraph unit["one unit's job: run_unit (engine.rs:379-459)"]
    direction TB
    single{"single-read decision"} --> native["native parse -> L2 artifact"]
    native --> lower["lower -> ir.recording (inputs: L2 group hashes)"]
  end
  run --> unit
  unit --> settle["settle: every failure named, or Cancelled (jobs.rs:163-195)"]
  settle --> pubsrc["publish ingest.source (engine.rs:284)"]
  pubsrc --> pubds["publish ir.dataset: recordings opened in parallel (engine.rs:285, 784)"]
  pubds --> pin["pin source.&lt;id&gt; then dataset.&lt;id&gt; (engine.rs:286-287)"]
  pin -.-> verify["the ingest verify (separate command)"]
```

Rules the flow keeps:

- Every box that makes something is a store artifact, so a rerun on unchanged sources opens only the indexes
  (module doc, `engine.rs:1-6`).
- Both indexes are published before either is pinned, so the two pins never name indexes from two different builds
  (`engine.rs:282-287`).
- A failed unit fails the build (`IngestError::Files`), but the units that finished stay published, so the next run
  does only the rest (`jobs.rs:163-195`).
- A unit whose native artifact is unchanged keeps the parity an earlier `verify` recorded (`build` doc, `engine.rs:181-184`).
- Early cutoff: a recording's inputs are the native artifact's column-group hashes (`lowering_inputs`,
  `engine.rs:564-571`; ZuCo's groups are `samples/`, `index/`, `fields/`, `crates/the-data/src/zuco/layout.rs:103`).
  A new native artifact whose groups hash the same lowers to the same recording key, and the lowering is not run.

## The single-read decision

Every source byte is read from disk once. When the store does not yet know a file's fingerprint, the parse hashes the
file in the same pass, and the artifact is keyed afterwards (`from_sources`, `engine.rs:482-531`).

```mermaid
flowchart TD
  start["unit's files"] --> q{"every file's fingerprint cached? (cached_fingerprint, engine.rs:493)"}
  q -- yes --> pre["recipe known now: get_or_create_prehashed (engine.rs:505-512)"]
  pre --> hit{"store has the key?"}
  hit -- yes --> done["store hit: no source byte read"]
  hit -- no --> plain["Source::open(known = true): plain File reads"]
  q -- "no (first ingest)" --> after["create_keyed_after (engine.rs:516-530)"]
  after --> hashing["Source::open(known = false): SourceReader hashes bytes in order"]
  hashing --> parse["adapter parses, writing into staging"]
  parse --> finish["Source::finish: hash the bytes the parse skipped, check the file did not change"]
  finish --> key["recipe from the fresh fingerprints -> key, publish"]
```

The hashing reader is `the_store::SourceReader` (`crates/the-store/src/sources.rs:320-416`):

| What the parse does             | What gets hashed                                                    |
| ------------------------------- | ------------------------------------------------------------------- |
| reads front to back             | every byte, as it passes (`finish` then reads nothing more)         |
| seeks ahead                     | nothing past the gap; `finish` reads and hashes the gap later       |
| seeks back                      | nothing again (bytes before the frontier were hashed once)          |
| reads a piece of at least 1 MiB | hashed with `update_rayon`, on several cores (`sources.rs:397-398`) |

So a reader that seeks around is correct but reads some bytes twice. That is why the HDF5 reader has an in-order mode,
and why an adapter asks `Source::is_hashing()` (`crates/the-adapter/src/source.rs:119-139`) to pick it. ZuCo 2.0's
native parse passes `source.is_hashing()` as `in_order` (`crates/the-data/src/zuco2/mod.rs:262-264`). See
[the v7.3 reader's flow](formats/mat-v73-hdf5.md#the-readers-flow).

A downloaded file never needs that pass: `fetch` computes its BLAKE3 from the bytes as they stream in
(`crates/the-ingest/src/fetch.rs:1-5`).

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

## Scheduling: largest first on rayon's pool

```mermaid
sequenceDiagram
  participant B as build
  participant R as rayon pool
  participant W as worker k (of jobs)
  participant C as shared cursor
  B->>B: sort units by bytes, descending, ties by name
  B->>R: rayon::scope, spawn jobs workers
  loop until the cursor passes the end or cancel fires
    W->>C: fetch_add(1)
    C-->>W: next unit index
    W->>W: run_unit (its hashing joins on the same pool)
  end
  R-->>B: results sorted back by index
```

- Order: `b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name))` (`engine.rs:267`). The longest unit starts first,
  so it does not end the build alone.
- Cursor: an `AtomicUsize` that every worker takes the next item from, so items start strictly in slice order
  (`jobs.rs:124-137`).
- Workers are rayon tasks, not threads of their own (`jobs.rs:104-108`). The store's `update_rayon` hashing inside a
  job then joins on the same pool: it runs inline while every core has a unit, and spreads onto idle cores at the tail.
  Threads of their own left rayon's workers spinning (the comment cites a sampled ZuCo build that spent more samples in
  `swtch_pri` than in inflate).
- `jobs` is clamped to `1..=units` (`jobs.rs:124`). The default is

  ```math
  \text{jobs} = \max\left(1,\ \min\left(\text{cores},\ \left\lfloor \frac{\text{memory}/2}{\texttt{JOB\_MEMORY}} \right\rfloor\right)\right)
  ```

  (`default_jobs`, `jobs.rs:69-76`). On a 10-core, 24 GiB machine (`sysctl hw.ncpu hw.memsize`: 10, 25769803776),
  $\lfloor 12\thinspace\text{GiB} / 640\thinspace\text{MiB} \rfloor = 19$, so cores win: 10 jobs.

- The 640 MiB budget is measured (`jobs.rs:31-34`): ZuCo 1.0's 10 largest files (10.9 GB), fingerprints cached, took
  18.1 s / 17.6 s with 4 jobs and 10.7 s with 10, and peak footprint grew from 0.98 GB to 1.70 GB.
- `publish_dataset` opens and checks every recording with `par_iter`, then adds them to the index in order
  (`engine.rs:781-795`).

## Verify

`verify` (`engine.rs:990-1047`) compares each native artifact's digest with an independent reader's reference
(`tools/parity`, see USAGE).

```mermaid
flowchart TD
  pinned["pinned source.&lt;id&gt;"] --> refs{"reference folder exists and matches these sources? (check_references, engine.rs:1003)"}
  refs -- no --> err["NoReferences / StaleReference: nothing done"]
  refs -- yes --> order["units largest first (engine.rs:1007-1011)"]
  order --> unit["check_unit per unit (engine.rs:1129-1198)"]
  unit --> has{"res/parity/&lt;id&gt;/&lt;stem&gt;.json exists?"}
  has -- no --> keep["parity unchanged, warned"]
  has -- yes --> digest["ingest.digest: once per native artifact"]
  digest --> parity["ingest.parity: keyed by digest + reference BLAKE3"]
  parity --> status["Pass or Fail with pattern counts"]
  keep --> pub["republish ingest.source"]
  status --> pub
  pub --> lowered{"pinned dataset lowered from these sources? (lowered_from, engine.rs:1060-1073)"}
  lowered -- yes --> repub["republish ir.dataset with the verification sentence"]
  lowered -- no --> warn["warn: build again"]
  repub --> pins["pin both"]
  warn --> pins
```

`lowered_from` recomputes each unit's recording key from its source record alone (`recording_key`,
`engine.rs:1081-1108`). An index built by another lowering is therefore rebuilt, not relabelled.

## Artifacts and pins

| Kind                  | Producer                  | What it holds                              | Defined at                      |
| --------------------- | ------------------------- | ------------------------------------------ | ------------------------------- |
| `<id>.l2` (adapter's) | adapter's native producer | the native parse (ZuCo: L2)                | `Native::kind`                  |
| `ir.recording`        | `adapter.lowering()`      | one THE-IR recording                       | `engine.rs:54`                  |
| `ingest.source`       | `the-ingest/source` v1    | `source.json`: units, fingerprints, parity | `index.rs:29`, `engine.rs:703`  |
| `ir.dataset`          | `the-ingest/dataset` v2   | the THE-IR dataset index                   | `engine.rs:57`, `engine.rs:771` |
| `ingest.digest`       | parity's producer         | `digest.json`                              | `engine.rs:60`, `engine.rs:66`  |
| `ingest.parity`       | parity's producer         | `parity.json`: the comparison              | `engine.rs:63`, `engine.rs:69`  |

Pins: `source.<id>` and `dataset.<id>` (`index.rs:42-56`).

## Constants

| Constant                               | Value       | Where                                  | Why                                                                               |
| -------------------------------------- | ----------- | -------------------------------------- | --------------------------------------------------------------------------------- |
| `DEFAULT_JOBS`                         | 4           | `jobs.rs:29`                           | jobs when the core count cannot be read                                           |
| `JOB_MEMORY`                           | 640 MiB     | `jobs.rs:36`                           | memory budgeted per job (measured, above)                                         |
| `MAX_DOWNLOADS`                        | 6           | `fetch.rs:80`                          | bandwidth, not cores, bounds a download                                           |
| `ATTEMPTS`                             | 4           | `fetch.rs:83`                          | tries per page or file; pauses 2 s, 4 s, 8 s (`RETRY_BASE` 1 s, `fetch.rs:107`)   |
| `CHUNK`                                | 1 MiB       | `fetch.rs:89`                          | network read, write and hash step                                                 |
| `JOIN_HASHES`                          | 256 KiB     | `fetch.rs:95`                          | smallest piece whose BLAKE3 and SHA-256 run side by side                          |
| `RESPONSE_TIMEOUT` / `CONNECT_TIMEOUT` | 60 s / 30 s | `fetch.rs:115`, `fetch.rs:118`         | a silent host cannot hang a fetch                                                 |
| `MAX_PAGES`                            | 10,000      | `fetch.rs:103`                         | bound on a listing, not a measurement                                             |
| `SOURCE_CHUNK`                         | 16 MiB      | `crates/the-store/src/manifest.rs:502` | buffer `SourceReader::finish` hashes the skipped bytes with                       |
| rayon hashing threshold                | 1 MiB       | `crates/the-store/src/sources.rs:397`  | a read at least this long is hashed on several cores                              |
| `THE_DATA`, `THE_PARITY`               | env vars    | `location.rs:31`, `location.rs:35`     | where sources and references live (`res/data/<id>`, `res/parity/<id>` by default) |

The format readers the adapters use are described in [MAT v5](formats/mat-v5.md) and
[MAT v7.3 / HDF5](formats/mat-v73-hdf5.md). Measured costs are in [performance.md](performance.md).
