# The store on disk

What the [store](README.md) keeps on disk and how a read is checked. Read [The store](README.md) first: it explains
recipes, keys and `get_or_create`. How the store is kept tidy, and how it remembers source files, is on
[Garbage collection and source files](gc-and-sources.md).

- [The seven folders](#the-seven-folders)
- [Where the store is](#where-the-store-is)
- [What an artifact may hold](#what-an-artifact-may-hold)
- [Checked reads](#checked-reads)
- [Pins](#pins)

## The seven folders

![The store's seven folders. Top row, the path of a new artifact: in tmp/ a staging folder named key-suffix holds
table.csv, written by the producer, and manifest.json, written last by the store; after hashing and fsync, one rename
moves it to objects/shard/key, where shard is the key's first two hex digits and the manifest marks it complete. Bottom
row, the other five: stamps holds the last full verification of each key, pins the named roots that garbage collection
keeps, locks one lock file per key, sources the fingerprints of source files, and quarantine the corrupt
artifacts](../img/store-layout.svg)

A store is seven folders under its root. `Store::open` creates them (`crates/the-store/src/store/mod.rs`,
`Store::open`). Machine-local state sits beside them ([Local areas](local-areas.md)).

A new [artifact](../glossary.md#artifact) is built in `tmp/`, where no reader looks. The producer writes its files, and
the store adds `manifest.json` last. Once the files are hashed and flushed to disk, one rename moves the whole folder
into `objects/`. So an artifact is either absent or complete.

| Folder        | Holds                                                                             | Written when                     |
| ------------- | --------------------------------------------------------------------------------- | -------------------------------- |
| `objects/`    | published artifacts, as `objects/<shard>/<key>/`; never rewritten                 | at the rename, all at once       |
| `tmp/`        | [staging](../glossary.md#staging) folders: artifacts that are not finished        | while a producer or a fetch runs |
| `stamps/`     | `<key>.json`: what the files looked like at the last full hash                    | after each full hash             |
| `pins/`       | one small file per [pin](../glossary.md#pin); it holds a key as 64 hex characters | when you pin an artifact         |
| `locks/`      | `<key>.lock`: one lock file per key, removed with its key; `gc.lock`              | the first time a key is locked   |
| `sources/`    | `<id>.json`: the [fingerprint](../glossary.md#fingerprint) of a source file       | when a source file is hashed     |
| `quarantine/` | artifacts that failed their check, kept so you can look at them                   | when a check fails               |

Notes on the names in the figure:

- **The example.** `table.csv` is the one file of the example on `Store` (`crates/the-store/src/store/mod.rs`,
  `Store`). Its key depends on the build, so the figure writes `<key>`.
- **`<shard>`** is the key's first two hex characters ([shard](../glossary.md#shard)). It keeps any one folder small
  (`crates/the-store/src/key/mod.rs`, `Key::shard`).
- **`<suffix>`** is `<pid>-<nanoseconds>-<count>`, so no two staging or quarantine folders share a name
  (`crates/the-store/src/store/staging.rs`, `unique_suffix`).
- **`<key>` in `tmp/`** is the artifact's key when the key is known before the work starts. A
  [keyed-after](../glossary.md#keyed-after) producer does not know its key yet. Its staging folder is named after a
  temporary key, and the rename gives it the real one.
- **`<id>`** in `sources/` is the BLAKE3 of the source file's full path.
- **A fetch takes the same path.** A copy from the remote tier lands in `tmp/`, is checked, and is renamed into
  `objects/` the same way.

Three kinds of small file also pass through for a moment. Each is written under a temporary name and renamed, so a
reader never sees half of one:

| Temporary name                  | Renamed to          | Written by                                                   |
| ------------------------------- | ------------------- | ------------------------------------------------------------ |
| `tmp/stamp-<key>-<suffix>`      | `stamps/<key>.json` | `crates/the-store/src/store/verify.rs`, `Store::write_stamp` |
| `tmp/pin-<name>-<suffix>`       | `pins/<name>`       | `crates/the-store/src/store/pins.rs`, `Store::pin`           |
| `sources/<id>-<suffix>.partial` | `sources/<id>.json` | `crates/the-store/src/sources/mod.rs`, `remember`            |

`stamps/`, `locks/` and `sources/` describe this machine only. They are never copied to a remote tier.

## Where the store is

`default_root` picks the store when no folder is named (`crates/the-store/src/location.rs`, `default_root`):

1. `$THE_STORE`, if it is set and not empty. It must be an absolute path.
2. Else `res/store` in the [workspace](../glossary.md#workspace). The workspace is looked for from three places, in
   this order: the current folder, the running program, and the [anchor](../glossary.md#anchor-store) a host registered.
3. Else there is no default. Outside a workspace you must name a folder or set `THE_STORE`.

Paths inside a manifest are relative to the artifact's folder. So a whole store can be copied to another machine.
The stamps do not survive the copy, so the first read of each artifact there hashes its files again.

## What an artifact may hold

A producer may write any files and subfolders into its staging folder, with these limits
(`crates/the-store/src/manifest/paths.rs`, `safe_path`; `crates/the-store/src/manifest/walk.rs`):

| Not allowed                                                           | Error                      |
| --------------------------------------------------------------------- | -------------------------- |
| a file named `manifest.json` at the top: the store writes that one    | `StoreError::InvalidPath`  |
| `.DS_Store`, `Thumbs.db`, `desktop.ini`, or any name that starts `._` | `StoreError::ReservedPath` |
| a symbolic link, or anything else that is not a file or a folder      | `StoreError::SpecialFile`  |

The reserved names are the ones a file browser drops into any folder a person opens. A published artifact's listing
skips them, so one of them appearing later is not treated as damage (`crates/the-store/src/manifest/paths.rs`,
`is_os_metadata`).

The [manifest](../glossary.md#manifest) holds (`crates/the-store/src/manifest/mod.rs`, `Manifest`):

| Field             | Meaning                                                              |
| ----------------- | -------------------------------------------------------------------- |
| `format`          | the manifest format; this build writes and reads only `1` (`FORMAT`) |
| `key`             | the artifact's key                                                   |
| `recipe`          | the whole recipe, so an artifact always records how it was made      |
| `determinism`     | `exact` or `recipe`                                                  |
| `files`           | every file, sorted by path: path, size in bytes, BLAKE3              |
| `output`          | the [output hash](../glossary.md#output-hash) over that file list    |
| `wall_ms`         | how long the producer took, in milliseconds                          |
| `created_unix_ms` | when it was published, in milliseconds since 1970                    |

## Checked reads

Every read checks the artifact against its manifest first
(`crates/the-store/src/store/verify.rs`, `Store::verify_inner`):

```mermaid
flowchart TD
  read["a read: Store::get, a hit,<br/>or Store::verify"] --> m{"is manifest.json whole,<br/>and about this key?"}
  m -- no --> q["move the artifact to quarantine/,<br/>report it absent"]
  m -- yes --> s{"does the stamp match<br/>every file?"}
  s -- yes --> stamped["Stamped:<br/>no file is read"]
  s -- "no, or the check is forced" --> h{"does every file hash<br/>to its manifest entry?"}
  h -- yes --> hashed["Hashed:<br/>a new stamp is written"]
  h -- no --> q
```

**Step 1: the manifest.** It must pass every check of `Manifest::validate`
(`crates/the-store/src/manifest/mod.rs`):

- it parses, and its format is the current one;
- it records this key, and its recipe hashes to this key;
- it lists only allowed paths;
- it lists its files in path order, none twice;
- it carries the right output hash.

**Step 2: the stamp.** A [stamp](../glossary.md#stamp) records the hash of the manifest and, for each file, its size,
modification time, change time and file number (inode). If all of that still matches, and the folder holds exactly
the files the manifest lists, nothing is hashed. The answer is `Stamped`.

User code cannot set a file's change time. So a file rewritten with the same size, and its modification time put
back, still shows (`crates/the-store/src/store/verify.rs`, `FileStamp`).

**Step 3: the hash.** Otherwise every file is hashed and compared with its entry. An extra file or a missing file
fails too. On success a new stamp is written and the answer is `Hashed`.

The two answers are the [verification](../glossary.md#verification) of the read
(`crates/the-store/src/store/verify.rs`, `Verification`).

**What happens to a bad artifact:**

| What is found                                        | What the store does                                         |
| ---------------------------------------------------- | ----------------------------------------------------------- |
| a file, the file list or the manifest does not match | moves it to `quarantine/`; the next request makes it again  |
| a manifest that lists a reserved name                | the same                                                    |
| a manifest in another format (not `1`)               | leaves it in place and returns `StoreError::ManifestFormat` |
| the same, when the check is forced                   | moves it to `quarantine/`                                   |
| the disk cannot be read (too many open files, say)   | returns the error; the artifact stays                       |

A manifest in another format was written by another build of the code. It is not damage, so a plain read leaves it
alone.

**Forcing a full check.** `Store::verify(key, true)`, or `the store verify --force`, hashes every file whatever the
stamp says. That is also the one time the store reads back a [prehashed](../glossary.md#prehashed) file: until then it
trusts the hash its writer computed.

**Many at once.** `Store::verify_many` checks many artifacts in parallel and carries on past a failure, so one bad
artifact never hides the state of the rest. It returns one row per key, in the order given. It takes a
[cancel](../glossary.md#cancel) flag: once set, artifacts not yet started are left untouched. `the store verify` uses
it.

## Pins

A [pin](../glossary.md#pin) is a name that points at a key. Garbage collection keeps a pinned artifact, and every
artifact it was computed from.

```mermaid
flowchart LR
  pin["pin<br/>dataset.zuco1"] -->|"names"| index["dataset index"]
  index -->|"input: a key"| recording["recording"]
  recording -.->|"input: a group hash<br/>(not followed)"| native["native artifact"]
  pin2["pin<br/>source.zuco1"] -->|"names"| source["source index"]
  source -->|"input: a key"| native
```

- A name is made of ASCII letters, digits, `-`, `_` and `.` (`crates/the-store/src/store/pins.rs`,
  `Store::check_pin_name`).
- Pinning a name that exists moves it to the new key.
- Pinning a name to the key it already holds rewrites nothing. It only flushes the `pins/` folder.
- `Store::pin` does not check that the store holds the key. A pin may name an artifact that is still to be fetched.
- A [group hash](../glossary.md#group) names no artifact, so garbage collection cannot follow it. That is the dashed
  arrow above, and the reason a build pins two names.

The pins the code itself writes:

| Pin             | Points at                                                                 | Written by                                           |
| --------------- | ------------------------------------------------------------------------- | ---------------------------------------------------- |
| `source.<id>`   | a dataset's source index                                                  | `crates/the-ingest/src/index/mod.rs`, `source_pin`   |
| `dataset.<id>`  | a dataset's index of recordings                                           | `crates/the-ir/src/dataset/reader.rs`, `dataset_pin` |
| `bench-history` | the newest benchmark report; each report takes the one before as an input | `crates/the-bench/src/report.rs`, `HISTORY`          |
| `bench-latest`  | the newest benchmark report                                               | `crates/the-bench/src/report.rs`, `PIN`              |

`ls res/store/pins` lists the pins of your own store, and so does `the store pins`.
