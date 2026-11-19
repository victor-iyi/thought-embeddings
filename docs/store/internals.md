# Inside the store

How the [store](README.md) keeps its promises under the hood: the exact steps of `get_or_create`, the locks and the
remote tier. Read [The store](README.md) first, then [The store on disk](layout.md) for the folders this page names.
The writers that hash a file while they write it, and the constants, are on
[Writers, readers and constants](writers.md).

- [get_or_create, step by step](#get_or_create-step-by-step)
- [Locks](#locks)
- [Running apart](#running-apart)
- [Keyed after](#keyed-after)
- [Stopping a producer](#stopping-a-producer)
- [The remote tier](#the-remote-tier)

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
- Garbage collection deletes a collected key's lock file while it holds the lock. A locker that then finds the file it
  locked is no longer the one at the path (another device or inode) locks the one there now, so two programs never
  hold one key's lock through two files. Elsewhere than Unix the file stays.
- `locks/gc.lock` keeps pins and a collection that removes apart: a pin takes it shared, `gc --apply` takes it
  exclusive (`crates/the-store/src/store/lock.rs`, `Store::gc_lock`).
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

- `Tier` is the trait: `describe`, `has`, `manifest`, `fetch`, `publish`, `replace`. Each works on one whole artifact.
  `replace` swaps a copy that fails its check for the copy produced next; its default is `publish`, and `DirTier`
  overrides it.
- `DirTier` is the one tier that ships. It is a folder laid out like a store: `objects/<shard>/<key>/` for artifacts
  and `tmp/` for uploads in progress. A mounted Drive folder, a network share or a second disk will do.
- `DirTier::open` needs an absolute path to a folder that already exists. A drive that is not mounted is an error,
  never a new empty folder on the local disk. A tier also keeps claims ([Local areas](local-areas.md)).

**How a store uses it** (`crates/the-store/src/store/mod.rs`, `Store::with_remote`):

| When                                | What happens                                                                               |
| ----------------------------------- | ------------------------------------------------------------------------------------------ |
| a miss, in `get` or `get_or_create` | the tier is asked; a copy it holds is fetched, checked in full, then installed             |
| a fetched copy fails its check      | it is dropped, a warning is logged, and the call goes on as a miss                         |
| the copy made after that miss       | it replaces the bad copy on the tier (`Tier::replace`)                                     |
| an artifact was just made           | it is copied to the tier before the call returns, after the key's lock is released         |
| that copy fails                     | a warning is logged; the call still succeeds, because the local copy is complete           |
| `Store::push`, or `the store push`  | every local artifact the tier lacks is copied, oldest first; it stops at the first failure |
| `push` meets a corrupt local copy   | it is quarantined and never uploaded                                                       |
| an `Exact` producer finishes        | its output hash is compared with the tier's copy; a difference is an error                 |

Nothing fetched is trusted. The tier itself only checks that a manifest names the right key, that its recipe hashes
to that key, and that its paths are allowed (`crates/the-store/src/manifest/file.rs`, `Manifest::read_tier_copy`).
The full check happens on the machine that fetches.

An upload goes to a temporary name, with the manifest last, and is then renamed. An upload that fails leaves nothing
in the tier's `tmp/`. On a file system where a rename is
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
