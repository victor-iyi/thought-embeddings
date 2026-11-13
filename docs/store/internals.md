# Inside the store

How the [store](README.md) keeps its promises under the hood: the exact steps of `get_or_create`, the locks, the
remote tier, and the writers that hash a file while they write it. Read [The store](README.md) first, then
[The store on disk](layout.md) for the folders this page names.

- [get_or_create, step by step](#get_or_create-step-by-step)
- [Locks](#locks)
- [Running apart](#running-apart)
- [Keyed after](#keyed-after)
- [Stopping a producer](#stopping-a-producer)
- [The remote tier](#the-remote-tier)
- [Writers that hash as they write](#writers-that-hash-as-they-write)
- [Reading files back](#reading-files-back)
- [Constants](#constants)

## get_or_create, step by step

`Store::get_or_create` calls `Store::get_or_create_prehashed`, and both end in `commit`
(all in `crates/the-store/src/store/produce.rs`). This is a miss with a remote tier attached:

```mermaid
sequenceDiagram
  autonumber
  participant C as Caller
  participant S as Store
  participant L as "locks/key.lock"
  participant R as Remote tier
  participant P as produce
  C->>S: get_or_create(recipe, determinism, produce)
  S->>S: key = recipe.key(), look in objects/ (no lock)
  Note over S: a checked local copy ends here with Hit
  S->>L: take the key's lock (waits while another producer runs)
  S->>S: look in objects/ again
  Note over S: a copy another caller just made ends here with Hit
  S->>R: has(key)?
  Note over S,R: a copy that fetches and passes its check ends here with Fetched
  S->>P: produce(tmp/key-suffix/)
  P-->>S: the files, and entries for files it hashed itself
  S->>S: hash the other files, write manifest.json
  S->>R: for Exact, manifest(key) to compare output hashes
  S->>S: flush files, manifest and folders to disk
  S->>S: rename into objects/, flush the parent folder
  S->>S: write stamps/key.json
  S->>L: release the lock
  S->>R: publish (a failure is only logged)
  S-->>C: (artifact, Created)
```

The order matters in three places:

- **Manifest last.** `manifest.json` is written after every file is hashed. Its presence is what marks an artifact
  complete (`crates/the-store/src/store/mod.rs`, `Store::contains`).
- **Flush before rename.** Files, manifest and folders are flushed to disk together, in parallel, before the rename
  makes them visible (`crates/the-store/src/durable.rs`, `sync_staging`). After the rename the parent folder is
  flushed too (`sync_dir`). So a published artifact survives a crash of the program, and a power cut as far as the
  disk honours a flush. On macOS the flush is `F_FULLFSYNC`, which empties the drive's own cache.
- **Stamp after rename.** The [stamp](../glossary.md#stamp) is written last, for the bytes that were just hashed. It is
  not flushed: a stamp lost in a crash only costs one more hash.

A fetch from the remote tier takes the same path. The copy lands in a staging folder, the manifest and every file are
checked there, and only then is it flushed, renamed and stamped (`crates/the-store/src/store/mod.rs`,
`Store::lookup_held`).

If the rename finds a complete artifact already in place, the new copy is dropped and the old one is checked and
kept. That is the `Raced` outcome (`crates/the-store/src/store/staging.rs`, `Store::install`). It can only happen
when another store shares the folder without sharing its locks, or with a keyed-after producer.

## Locks

Each key has one lock file, `locks/<key>.lock` ([per-key lock](../glossary.md#per-key-lock);
`crates/the-store/src/store/lock.rs`, `KeyLock`).

- It is a lock of the operating system on an open file. If the program dies, the system releases it. A crashed
  producer never leaves a key locked.
- A waiting caller blocks; it does not poll.
- The lock file is never deleted. Deleting it would let two programs lock two different files of the same name.
- A lock can be exclusive (one holder) or shared (many holders). Producers take it exclusive. Only a keyed-after
  producer takes a shared lock, on its temporary key.

Who takes which lock:

| Who                                   | Lock                         | Why                                              |
| ------------------------------------- | ---------------------------- | ------------------------------------------------ |
| a producer, a fetch                   | exclusive, waits             | one producer per key per machine                 |
| a keyed-after producer, while it runs | shared, on its temporary key | several may run side by side; a sweep stays away |
| garbage collection, a sweep           | exclusive, tried once        | skip anything a producer is using                |
| a read                                | none                         | published files never change                     |

## Running apart

The store runs every piece of work that holds a key's lock *apart*
([apart](../glossary.md#apart); `crates/the-store/src/apart.rs`, `apart`).

The problem it solves: work is spread over a shared pool of threads. A thread that holds a lock and waits for its
own helper jobs may pick up some other job while it waits. If that other job asks for the same lock, the thread
waits for itself, for ever.

The fix: the locked work gets a small pool of threads of its own, lent for that one call. Its helper jobs stay on
that pool, and no outside job can reach its threads.

- A lent pool has as many threads as the caller's pool, while the budget allows. The budget for all lent pools
  together is twice the number of cores. A pool always has at least one thread.
- Pools are kept and lent again, so a call does not pay to start threads each time.
- A call made from inside `apart` runs in place, on the pool it is already on.
- `is_apart` says whether the current thread already runs apart. Code that wants to make several artifacts side by
  side should fan out only when it says `false`.

One rule for callers: work must not call `apart` from a thread it started itself. That call would need a second
pool while the first is still held, and could wait for ever.

You need `apart` in your own code only when you hold a lock of your own across parallel work.

## Keyed after

Some work learns its recipe only by doing the work. Example: the recipe's input is the hash of a source file, and
the file is hashed in the same pass that parses it. `Store::create_keyed_after` serves that case
([keyed after](../glossary.md#keyed-after); `crates/the-store/src/store/produce.rs`, `Store::create_keyed_after`).

```mermaid
sequenceDiagram
  participant C as Caller
  participant S as Store
  participant P as produce
  C->>S: create_keyed_after(hint, determinism, produce)
  S->>S: temporary key = BLAKE3(hint)
  S->>S: take a shared lock on the temporary key
  S->>P: produce(tmp/temporary-key-suffix/)
  P-->>S: the recipe it learned, and file entries
  S->>S: key = recipe.key(), take the key's lock
  alt the store already holds the key
    S-->>C: (the copy already there, Raced)
  else
    S->>S: commit, as in get_or_create
    S-->>C: (artifact, Created)
  end
```

- The **hint** is a fixed name for the work, such as a source path. Its hash is the temporary key. It names the
  staging folder, and the producer in error messages.
- The work **always runs**, because the key is not known before it. If the store already holds the key, the fresh
  copy is dropped and the outcome is `Raced`.
- The shared lock keeps a sweep away from the staging folder while the producer runs, and still lets other producers
  with the same hint run beside it.

## Stopping a producer

A [`Cancel`](../glossary.md#cancel) is a shared stop flag (`crates/the-store/src/cancel.rs`, `Cancel`). A long producer
calls `Cancel::check` between steps. Once the flag is set, `check` returns `StoreError::Cancelled`. The producer
passes that error on, `get_or_create` returns it, the staging folder is removed and nothing is published.

A second run then does only what the first did not finish: every artifact the first run published is a hit.
`cargo run -p the-store --example resume` shows it.

## The remote tier

A [remote tier](../glossary.md#tier-remote) is a second place that holds whole artifacts. It outlives a throwaway
machine, such as a cloud notebook.

```mermaid
sequenceDiagram
  participant A as Machine A
  participant T as Remote tier
  participant B as Machine B
  A->>A: produce, publish locally
  A->>T: publish the artifact
  B->>B: miss in the local store
  B->>T: has(key)? then fetch into tmp/
  B->>B: check the manifest and every file
  B->>B: rename into objects/, outcome Fetched
```

**What exists today** (`crates/the-store/src/tier.rs`):

- `Tier` is the trait: `describe`, `has`, `manifest`, `fetch`, `publish`. Each works on one whole artifact.
- `DirTier` is the one tier that ships. It is a folder laid out like a store: `objects/<shard>/<key>/` for artifacts
  and `tmp/` for uploads in progress. A mounted Drive folder, a network share or a second disk will do.
- `DirTier::open` needs an absolute path to a folder that already exists. A drive that is not mounted is an error,
  never a new empty folder on the local disk.

**How a store uses it** (`crates/the-store/src/store/mod.rs`, `Store::with_remote`):

| When                                | What happens                                                                               |
| ----------------------------------- | ------------------------------------------------------------------------------------------ |
| a miss, in `get` or `get_or_create` | the tier is asked; a copy it holds is fetched, checked in full, then installed             |
| a fetched copy fails its check      | it is dropped, a warning is logged, and the call goes on as a miss                         |
| an artifact was just made           | it is copied to the tier before the call returns, after the key's lock is released         |
| that copy fails                     | a warning is logged; the call still succeeds, because the local copy is complete           |
| `Store::push`, or `the store push`  | every local artifact the tier lacks is copied, oldest first; it stops at the first failure |
| an `Exact` producer finishes        | its output hash is compared with the tier's copy; a difference is an error                 |

Nothing fetched is trusted. The tier itself only checks that a manifest names the right key, that its recipe hashes
to that key, and that its paths are allowed (`crates/the-store/src/manifest/mod.rs`, `Manifest::read_tier_copy`).
The full check happens on the machine that fetches.

An upload goes to a temporary name, with the manifest last, and is then renamed. On a file system where a rename is
not one step (a Drive mount, for one), a reader can still meet half a copy. That copy fails its check and is fetched
again later, so a wrong result is never served.

**How to attach one:**

- From the command line: `--remote DIR`, or the variable `THE_STORE_REMOTE`
  (`crates/the-cli/src/host.rs`, `REMOTE_ENV`, `open_store`).
- From Rust: `Store::open(root)?.with_remote(DirTier::open(dir)?)`.
- From Python: pass `remote` when you open the store ([Python](../guide/python.md)).

**What it does not do today:**

- Only whole artifacts move. [Pins](../glossary.md#pin), stamps, locks and source fingerprints stay on the machine.
- Nothing downloads a whole tier at once. An artifact is fetched when something asks for its key.
- Garbage collection works on the local store only. Nothing removes an artifact from a tier.
- `DirTier` is the only kind of tier in the code.

## Writers that hash as they write

Normally the store hashes each file after the producer has written it. That reads every byte a second time. Four
writers avoid that: they hash the bytes on their way to disk and hand back the file's entry
([file entry](../glossary.md#file-entry)).

| Writer       | For                                                 | Where                                             |
| ------------ | --------------------------------------------------- | ------------------------------------------------- |
| `NpyWriter`  | an array, as an [NPY file](../glossary.md#npy-file) | `crates/the-store/src/npy/writer.rs`, `NpyWriter` |
| `BlobWriter` | compressed data, as a [blob](../glossary.md#blob)   | `crates/the-store/src/blob/mod.rs`, `BlobWriter`  |
| `FileWriter` | any other file that arrives in pieces               | `crates/the-store/src/file.rs`, `FileWriter`      |
| `write_file` | any other file whose bytes are already whole        | `crates/the-store/src/file.rs`, `write_file`      |

A producer returns those entries from `Store::get_or_create_prehashed`. The store then checks only the size of each
such file and does not read it back ([prehashed](../glossary.md#prehashed)). Files with no entry are hashed by the
store as usual. A forced verify reads every file again.

What they share:

- **Steps of 1 MiB.** A streaming writer holds at most one step of bytes (`STEP`). Each full step is hashed on every
  core while it is written to the file.
- **Any piece sizes.** You may call `write` with pieces of any size. The hash and the file depend only on the bytes,
  in order.
- **No sync.** `finish` hands the file to the operating system. The store flushes it to disk when it publishes.
- **Finish or nothing.** A writer dropped without `finish` leaves a broken file. That is harmless: it sits in
  staging, and staging that is not published is removed.

### NPY arrays

An [NPY file](../glossary.md#npy-file) is NumPy's array format. The store writes version 1.0, little-endian, in row
order, with the data starting at byte 4,096 (`crates/the-store/src/npy/mod.rs`, module docs). Python opens one with
`numpy.load(path, mmap_mode='r')`.

| Call                     | Use it for                                              |
| ------------------------ | ------------------------------------------------------- |
| `NpyWriter::create`      | rows that arrive over time: call `write`, then `finish` |
| `NpyWriter::write_array` | a whole array of a known shape, in one call             |
| `NpyWriter::write_rows`  | a whole table of fixed-width rows, in one call          |
| `NpyWriter::write_vec`   | a whole one-dimensional array, in one call              |

A streaming writer does not know the number of rows until the end. But the header, which holds that number, sits at
the start of the file. So the writer leaves the first 4,096 bytes empty, streams the data after them, and writes the
header last, in `finish`.

The hash still comes out right, with no second read. BLAKE3 hashes a file as a tree of 1 KiB chunks. The first four
chunks, which are exactly the header, form one complete branch of that tree. So the body can be hashed as it
streams, and the header's branch is joined in at the end. The result equals the hash of the finished file
(`crates/the-store/src/hashing/header_last.rs`, `HeaderLastHasher`).

The element types are 32- and 64-bit floats, the eight fixed-width integers, and a one-byte boolean
(`crates/the-store/src/npy/dtype.rs`, `Dtype`).

### Blobs

A [blob](../glossary.md#blob) is one zstd frame in one file: a single compressed stream. It is for data that is read
rarely. `BlobWriter` compresses what it is given and hashes the *compressed* bytes, the ones on disk.

The compression level is fixed (`BLOB_LEVEL`). It is part of a blob's bytes, and so of its hash: changing it would
change the hash of every blob.

### Plain files

`write_file` and `FileWriter` cover everything else: a JSON card, a text log. Use them when the file is large enough
that reading it back to hash it would cost something. For a tiny file, plain `std::fs::write` is fine: the store
hashes what it finds.

## Reading files back

| Type       | What it gives                                                           | Where                                            |
| ---------- | ----------------------------------------------------------------------- | ------------------------------------------------ |
| `Npy`      | a [memory-mapped](../glossary.md#mmap) array: its elements with no copy | `crates/the-store/src/npy/reader.rs`, `Npy`      |
| `NpyTable` | the same, with its row width and element type checked once              | `crates/the-store/src/npy/reader.rs`, `NpyTable` |
| `Blob`     | a reader that decompresses a blob as you read it                        | `crates/the-store/src/blob/mod.rs`, `Blob`       |

- `Artifact::npy` maps one of an artifact's arrays. `Npy::as_slice` gives the elements, and `Npy::rows` gives rows
  of a fixed width. Both check the element type; neither copies.
- A map is safe because a published file is never rewritten. Quarantine and garbage collection rename or unlink,
  which leaves open files and maps intact (`crates/the-store/src/store/artifact.rs`, `Artifact`).
- `Npy` also opens files that NumPy wrote: versions 1.0 to 3.0, little-endian, of a supported type.
- `Blob::read_exact_len` reads a whole blob of a known size into one buffer.
- `Artifact::path` gives the path of any other file. Read it any way you like.

## Constants

| Constant             | Value                                            | What it sets                                                           | Where                                   |
| -------------------- | ------------------------------------------------ | ---------------------------------------------------------------------- | --------------------------------------- |
| `KEY_CONTEXT`        | `thought-embeddings 2026-11 artifact key v1`     | the context of a key                                                   | `crates/the-store/src/key/mod.rs`       |
| `EXACT_F64`          | 2^53                                             | floats below it that are whole are written as integers                 | `crates/the-store/src/key/mod.rs`       |
| `CLOSURE_CONTEXT`    | `thought-embeddings 2026-11 producer closure v1` | the context of a closure                                               | `crates/the-store/src/lockfile/mod.rs`  |
| `OUTPUT_CONTEXT`     | `thought-embeddings 2026-11 artifact output v1`  | the context of an output hash                                          | `crates/the-store/src/manifest/mod.rs`  |
| `GROUP_CONTEXT`      | `thought-embeddings 2026-11 artifact group v1`   | the context of a group hash                                            | `crates/the-store/src/manifest/mod.rs`  |
| `MANIFEST`           | `manifest.json`                                  | the manifest's name; no artifact file may use it                       | `crates/the-store/src/manifest/mod.rs`  |
| `FORMAT`             | 1                                                | the manifest format written, and the only one read                     | `crates/the-store/src/manifest/mod.rs`  |
| `HEADER_LEN`         | 4,096 bytes (four BLAKE3 chunks)                 | the size of an NPY header, written last                                | `crates/the-store/src/hashing/mod.rs`   |
| `STEP`               | 1 MiB                                            | bytes hashed and written per step, by every writer                     | `crates/the-store/src/hashing/steps.rs` |
| `PARALLEL_MIN`       | 128 KiB                                          | the shortest input hashed on every core                                | `crates/the-store/src/hashing/mod.rs`   |
| `OVERLAP_MIN`        | 256 KiB                                          | the shortest run hashed and written at the same time                   | `crates/the-store/src/hashing/mod.rs`   |
| `SOURCE_STEP`        | 1 MiB                                            | bytes read per step when hashing a source file; two buffers take turns | `crates/the-store/src/hashing/files.rs` |
| `SOURCE_STEP_MIN`    | 64 KiB                                           | the smallest read buffer, for a short source file                      | `crates/the-store/src/hashing/files.rs` |
| `BLOB_LEVEL`         | 3                                                | the zstd level of every blob                                           | `crates/the-store/src/blob/mod.rs`      |
| `STORE_ENV`          | `THE_STORE`                                      | the variable that names the store's folder                             | `crates/the-store/src/location.rs`      |
| `WORKSPACE_MARKER`   | `experiments/catalog.toml`                       | the file that marks the workspace root                                 | `crates/the-store/src/location.rs`      |
| `RES_DIR`            | `res`                                            | the folder under the workspace that holds the store                    | `crates/the-store/src/location.rs`      |
| `GcOptions::default` | report only; staging 24 hours; artifacts 1 hour  | what garbage collection does when not told otherwise                   | `crates/the-store/src/store/gc.rs`      |

A [context](../glossary.md#context) is a fixed line of text mixed into a hash. Changing one changes every hash made
with it, so these four never change.

Measured costs are not quoted here. The `store` suite prints them for your machine:
`cargo bench -p the-bench --bench store`.
