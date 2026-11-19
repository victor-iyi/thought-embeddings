# Garbage collection and source files

What the [store](README.md) removes when nothing needs it, and how it remembers a dataset's own files. Read
[The store on disk](layout.md) first: it explains the folders, checked reads and pins that this page uses.

- [Garbage collection](#garbage-collection)
- [Sweep](#sweep)
- [Source files and fingerprints](#source-files-and-fingerprints)

## Garbage collection

Garbage collection ([GC](../glossary.md#gc)) removes what nothing needs any more
(`crates/the-store/src/store/gc.rs`, `Store::gc`).

An artifact is **reachable** when a pin names it, or when a reachable artifact lists its key as an input. Everything
else can go.

By default GC only reports. Nothing is deleted until you ask (`GcOptions::apply`, or `the store gc --apply`).

| What                                              | Rule                                                            | Field of `GcReport`                |
| ------------------------------------------------- | --------------------------------------------------------------- | ---------------------------------- |
| reachable artifacts                               | kept                                                            | `kept`                             |
| unreachable artifacts                             | removed, oldest first                                           | `unreachable`, `unreachable_bytes` |
| unreachable, but younger than `min_age`           | kept, so a result made a moment ago is safe before it is pinned | `spared`                           |
| unreachable, but its key is locked right now      | kept: a producer or a fetch is using it                         | `spared`                           |
| entries of `tmp/` older than `staging_older_than` | removed, unless their key is locked                             | `stale_staging`                    |
| entries of `quarantine/` of that age              | removed                                                         | `old_quarantine`                   |
| records of `sources/` whose file is gone          | removed                                                         | `gone_sources`                     |

The defaults are `min_age` of 1 hour and `staging_older_than` of 24 hours (`crates/the-store/src/store/gc.rs`,
`GcOptions`).

Things to know:

- **GC refuses when it cannot be sure.** If any manifest or pin cannot be read, it returns `StoreError::GcRefused`
  and removes nothing. An unreadable manifest hides the inputs it would keep alive. A manifest in another format
  counts too. A forced verify moves such artifacts to quarantine, and GC then runs.
- **It is safe while builds run.** Each artifact is removed under its key's lock, so a producer cannot make the same
  key at the same moment. An applied GC first renames an artifact into `tmp/`, which unpublishes it whole, then removes
  it. A pin waits while an applied GC runs (`locks/gc.lock`).
- **It runs in parallel**, and the report still lists artifacts oldest first.
- **It can be stopped.** `Store::gc_cancellable` takes a [cancel](../glossary.md#cancel) flag. What was removed stays
  removed, and a second run collects the rest. `the store gc` stops this way on Ctrl-C.
- **When applied, the byte count is what was really removed.** An artifact spared because of a lock is not counted.
- **A source record is "gone" only if its drive is still there.** A dataset on an unplugged drive keeps its records
  (`crates/the-store/src/sources/prune.rs`, `volume_present`). Records left torn or half-written are removed too.
  Records of files that still exist are never collected.

## Sweep

A producer that was killed leaves its staging folder in `tmp/`. `Store::sweep_staging` removes such folders at once
(`crates/the-store/src/store/sweep.rs`, `Store::sweep_staging`). See [sweep](../glossary.md#sweep).

- It is safe while producers run. A live producer holds its key's lock for as long as its staging folder exists, and
  the sweep removes a folder only while it holds that lock itself.
- An entry of `tmp/` that is not named after a key is left until it is 24 hours old. That covers a stamp or a pin
  that is being written, and scratch files of other tools.
- The ingest engine sweeps at the start of every build (`crates/the-ingest/src/engine/build.rs`, `build`).

## Source files and fingerprints

A dataset's own files live outside the store. A recipe still needs an input that stands for such a file. That input
is the file's [fingerprint](../glossary.md#fingerprint): the BLAKE3 of its bytes
(`crates/the-store/src/sources/mod.rs`, `Store::fingerprint`).

Hashing a large file takes time, so the store remembers the answer in `sources/<id>.json`. The record holds the
file's full path, its fingerprint, and what the file looked like: size, modification time, change time, file number
(inode) and device.

A remembered fingerprint answers only for the exact same file. If anything in that list differs, the file is read
again.

There are four ways in:

| Call                          | What it does                                                                  |
| ----------------------------- | ----------------------------------------------------------------------------- |
| `Store::fingerprint`          | returns the remembered hash, or reads the file once and remembers it          |
| `Store::open_source`          | gives a reader that hashes the file in the same pass a parser reads it        |
| `Store::remember_fingerprint` | records a hash worked out while the file was being written (a download)       |
| `Store::source_state`         | says what is remembered, from the file's metadata alone; never reads the file |

**One pass, two jobs.** `Store::open_source` returns a `SourceReader`
(`crates/the-store/src/sources/reader.rs`, `SourceReader`). A parser reads through it, and each byte is hashed as it
goes by. At the end, `finish` hashes anything the parser skipped, checks the file did not change meanwhile, and
remembers the fingerprint. So the file is read from disk once, not once to hash and once to parse.

**Ask before a long parse.** `Store::source_state` gives one of three answers
(`crates/the-store/src/sources/mod.rs`, `SourceState`):

| Answer   | Meaning                                                                     |
| -------- | --------------------------------------------------------------------------- |
| `Known`  | the fingerprint is remembered, and the file has not changed                 |
| `Stale`  | a fingerprint is remembered for this path, but the file looks different now |
| `Unseen` | nothing is remembered for this path                                         |

`Stale` also says whether the size or the modification time changed (`modified`). If they did not, the file was most
likely only touched: renamed, restored, or given new permissions. One hashing pass will then most likely give the
remembered fingerprint, and that is far cheaper than a parse. How the ingest engine uses this is in
[The ingest engine](../ingest/README.md).

Source files belong to someone else, and a sync program may rewrite one at any moment. So the store reads them with
plain reads and never memory-maps them (`crates/the-store/src/hashing/files.rs`, `hash_rest`). If a file changes
while it is being hashed, the call fails with `StoreError::SourceChanged`.
