# The store

`the-store` is the content-addressed artifact store that every other crate caches through. A result is computed once,
named by a hash of what produced it, and verified whenever it is read. Project rule 2 ("never do the same work twice")
works through it: anything expensive is an artifact obtained with `Store::get_or_create`. The commands that drive it
(`the store status`, `ls`, `verify`, `pins`, `gc`, `push`) are in [USAGE.md](USAGE.md#the-store).

- [The model](#the-model)
- [The key](#the-key)
- [Closures, output and group hashes](#closures-output-and-group-hashes)
- [get_or_create](#get_or_create)
- [Verified reads](#verified-reads)
- [On disk](#on-disk)
- [Tiers: local and remote](#tiers-local-and-remote)
- [Constants](#constants)
- [Code](#code)

## The model

```mermaid
classDiagram
  class Recipe {
    kind: String
    inputs: Vec~Key~
    params: JSON
    producer: Producer
    key() Key
  }
  class Producer {
    name: String
    version: String
    closure: String
  }
  class Manifest {
    format: u32
    key: Key
    recipe: Recipe
    determinism: Determinism
    files: Vec~FileEntry~
    output: Key
    wall_ms: u64
    created_unix_ms: u64
  }
  class FileEntry {
    path: String
    bytes: u64
    blake3: Key
  }
  class Determinism {
    <<enumeration>>
    Exact
    Recipe
  }
  class Outcome {
    <<enumeration>>
    Hit
    Fetched
    Created
    Raced
  }
  Recipe *-- Producer
  Manifest *-- Recipe
  Manifest *-- "1..*" FileEntry
  Manifest --> Determinism
```

| Type          | What it is                                                                                                                                                               | Source                              |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------- |
| `Key`         | 32 bytes, written as 64 lowercase hex characters. Used both for an artifact's identity and for content hashes. It orders bytewise, which is also its hex order           | `crates/the-store/src/key.rs:54-59` |
| `Recipe`      | What determines an artifact: kind, inputs (in order), parameters, producer                                                                                               | `key.rs:149-159`                    |
| `Producer`    | The code: a name, its own version, and the dependency closure it was built with                                                                                          | `producer.rs:99-107`                |
| `Manifest`    | Everything recorded about a published artifact, in `manifest.json`. Its presence marks the artifact complete                                                             | `manifest.rs:82-99`                 |
| `Determinism` | `Exact`: same recipe, same bytes, so a second, different output is an error. `Recipe`: the first published output wins (GPU training)                                    | `manifest.rs:53-61`                 |
| `Outcome`     | How `get_or_create` got it: `Hit` (local), `Fetched` (remote, verified), `Created`, or `Raced` (produced now, but another producer published first, so its copy is kept) | `store.rs:45-56`                    |

## The key

`Recipe::key` (`crates/the-store/src/key.rs:234-252`) hashes seven fields in BLAKE3's derive-key mode, under the
context `thought-embeddings 2026-11 artifact key v1` (`key.rs:31`). Each field is prefixed with its 8-byte
little-endian length, so no two recipes share an encoding, and the inputs' order is part of the key
(`key.rs:399-409`):

![The bytes the key hashes](img/core-key-fields.svg)

**Canonical parameters** (`key.rs:266-318`):

| Value                                                                             | Written as                                                                     |
| --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| object                                                                            | keys sorted bytewise (upper case before lower), `{"a":...,"b":...}`, no spaces |
| integer (`i64` or `u64`)                                                          | its decimal digits                                                             |
| float equal to an integer of magnitude below $2^{53}$ (`EXACT_F64`, `key.rs:257`) | that integer: `350.0` becomes `350`                                            |
| any other float                                                                   | Rust's shortest round-trip form (`0.1`, `1e300`, `9007199254740992.0`)         |
| string                                                                            | JSON-escaped                                                                   |
| NaN or infinity                                                                   | refused by `Recipe::params` with `StoreError::Params` (`key.rs:223-227`)       |

So `{"window": 350, "step": 50}` and `{"step": 50, "window": 350.0}` have one key (`key.rs:11-14`). The encoding is an
on-disk format, since every artifact is named by it. The test `the_key_encoding_is_stable` pins one recipe's key to
`ee2b9448...6c28` (`key.rs:356-367`).

The formula was checked against the real store: a scratch program written from this page alone recomputed the key of
all 416 artifacts in `res/store/objects/*/*/manifest.json` from their manifests, and every one matched (180
`ir.recording`, 72 `ingest.digest`, 72 `ingest.parity`, 36 `zuco1.l2`, 36 `zuco2.l2`, 11 `ir.dataset`, 8
`ingest.source`, 1 `bench.report`).

## Closures, output and group hashes

Three more derive-key hashes use the same length-prefix framing:

| Hash             | Over                                                                                                                                                                                                                                                                                         | Context                                                             | Source                |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | --------------------- |
| producer closure | each package the crate reaches through normal and build dependencies (itself included), sorted, as $\ell(\mathit{name})\Vert\ell(\mathit{version})\Vert\ell(\mathit{source})\Vert\ell(\mathit{checksum})$; `source` is `path` for a workspace crate, `checksum` empty when the lock has none | `thought-embeddings 2026-11 producer closure v1` (`lockfile.rs:13`) | `lockfile.rs:305-329` |
| output           | each file in path order, $\ell(\mathit{path})\Vert\mathrm{le}_{64}(\mathit{bytes})\Vert\mathit{blake3}$: the identity of the bytes, as opposed to the recipe                                                                                                                                 | `thought-embeddings 2026-11 artifact output v1` (`manifest.rs:45`)  | `manifest.rs:367-376` |
| group            | $\ell(\mathit{prefix})$, then the same as output, but only over files whose path starts with the prefix                                                                                                                                                                                      | `thought-embeddings 2026-11 artifact group v1` (`manifest.rs:48`)   | `manifest.rs:144-157` |

- **Closures** are computed from `Cargo.lock` by `crates/the-store/build.rs:33-67` and embedded in the library.
  `producer!("name", v)` takes the closure of the crate the macro is written in (`producer.rs:84-93`), so an upgrade
  re-keys only the crates that link the upgraded package. `Producer::built_in` takes `LOCK_HASH`, the BLAKE3 of the
  whole lock (`producer.rs:17-21`).
- **Group hashes** give early cutoff. A recipe that reads only one group of an artifact takes the group hash as its
  input, so re-producing the artifact with that group's bytes unchanged re-keys nothing downstream. The ingest engine
  lowers recordings from the native artifact's group hashes (`crates/the-ingest/src/engine.rs:564-575`). Garbage
  collection does not follow a group hash back to its artifact, so pin that artifact too (`manifest.rs:108-110`).

What re-keys what, change by change, is in [architecture.md](architecture.md#what-re-keys-the-store).

## get_or_create

`get_or_create` wraps `get_or_create_prehashed` (`store.rs:678-688`, `store.rs:726-754`), and both end in `commit`
(`store.rs:824-887`):

```mermaid
sequenceDiagram
  autonumber
  participant C as Caller
  participant S as Store
  participant L as "locks/key.lock"
  participant R as Remote tier
  participant P as Producer
  C->>S: get_or_create(recipe, determinism, produce)
  S->>S: key = recipe.key(), then local(key) without the lock
  alt verified local copy
    S-->>C: (artifact, Hit)
  else miss
    S->>L: lock(key), exclusive: waits while another producer runs
    S->>S: lookup_held: local again
    alt a waiter finds the copy just made
      S-->>C: (artifact, Hit)
    else the remote holds it
      S->>R: has(key), then fetch into tmp/
      S->>S: check manifest and every file, fsync, rename into objects/, stamp
      S-->>C: (artifact, Fetched)
    else produce it
      S->>P: produce(tmp/key-pid-ns-count)
      P-->>S: files, plus entries for files it hashed while writing
      S->>S: hash the rest, output hash, write manifest.json
      opt Exact and the remote has a manifest for the key
        S->>R: manifest(key)
        R-->>S: different output means a Nondeterministic error, nothing installed
      end
      S->>S: fsync files, manifest and dirs, rename into objects/, fsync parent
      S->>S: write stamps/key.json
      S->>L: release the lock
      S->>R: publish (a failure is logged, and retried by the store push command)
      S-->>C: (artifact, Created)
    end
  end
```

- The lock is an OS file lock on `locks/<key>.lock` (`store.rs:966-1052`), so it is released even if the producer's
  process dies. At most one producer per key runs at a time on a machine.
- Everything done under a key's lock (taking it, the producer, the commit's hashing and syncing, a remote fetch) runs
  through `apart` (`apart.rs:135-154`): on a worker of a rayon pool lent to that call alone, entered from a thread that
  takes no outside job. A thread waiting on its own parallel jobs could otherwise take another job asking for the same
  key and wait on itself. Pools are kept and lent again and share a budget of twice the cores in threads (the first
  lent gets as many as its caller, later ones what remains, at least one), and work already apart runs inline.
- Nothing is visible until the rename. A crashed producer leaves only `tmp/`, which `sweep_staging` and `gc` clear.
- A `Raced` outcome comes from `commit` when another store sharing the root, without sharing its locks, installed first
  (`store.rs:870-879`), or from `create_keyed_after`.
- `create_keyed_after` (`store.rs:776-802`) serves producers that learn their recipe only by producing. The ingest
  engine uses it to hash a source in the same pass that parses it. Such a producer holds a shared lock on the provisional
  key `BLAKE3(hint)` while it runs, and takes the real key's lock at the end. An artifact published meanwhile wins.

## Verified reads

Every read goes through `verify_inner` (`store.rs:1166-1212`):

```mermaid
flowchart TD
  read["Store::get or a local hit"] --> m{"manifest.json parses<br/>and describes the key?"}
  m -- no --> q["move to quarantine/,<br/>report absent"]
  m -- yes --> s{"stamps/key.json matches the manifest hash<br/>and every file's size, mtime, ctime, inode?"}
  s -- yes --> stamped["Verification::Stamped<br/>(no file read)"]
  s -- "no, or verify --force" --> h{"every file hashes to<br/>its FileEntry?"}
  h -- yes --> hashed["Verification::Hashed,<br/>stamp rewritten"]
  h -- no --> q
```

The change time (ctime) cannot be set by user code, so a same-size rewrite that restores the modification time still
shows (`store.rs:182-195`). Files a producer hashed while writing them (`NpyWriter`, `BlobWriter`) are checked by size
at publication and trusted until `verify --force` reads them again (`store.rs:690-692`). Only evidence of corruption
quarantines an artifact. An I/O error is returned as it is (`store.rs:1134-1136`).

## On disk

`Store::open` creates seven directories (`store.rs:418-425`). This is the tree, with the real store's pinned ZuCo 1.0
dataset index as the example artifact:

```text
res/store/                        the default root: $THE_STORE, else res/store in the enclosing workspace
  objects/
    5d/                           shard: the key's first two hex digits (key.rs:92-97)
      5d32da198dc0...5eb0/        one artifact (here the pin dataset.zuco1, kind ir.dataset)
        manifest.json             written last; its presence marks the artifact complete
        dataset.json
        text/units.npy
        text/bytes.npy
  tmp/<key>-<pid>-<ns>-<count>/   staging of a producer or fetch that is running or was interrupted
  locks/<key>.lock                the per-key OS lock file
  pins/<name>                     a named root: the file holds the key's 64 hex characters (store.rs:1346-1366)
  stamps/<key>.json               the last full verification: manifest hash and per-file stamps (store.rs:198-206)
  quarantine/<key>-<suffix>/      artifacts that failed verification, kept for inspection, removed by gc
  sources/<id>.json               source fingerprints, local only: id = BLAKE3 of the canonical path (sources.rs:37-39)
```

The root is chosen by `default_root` (`location.rs:43-91`): an absolute `$THE_STORE`, else `res/store` in the workspace
enclosing the working directory, the executable or the registered anchor. Outside a workspace there is no fallback.
Paths inside manifests are relative to the artifact, so a store copies between machines.

**Pins and GC.** `gc` keeps everything reachable from a pin through artifact-key inputs. By default it only reports.
It removes staging older than 24 hours and never collects an artifact younger than 1 hour (`GcOptions::default`,
`store.rs:153-161`). The ingest engine pins `source.<id>` and `dataset.<id>` after every build. The real store holds
five pins: `bench-latest`, `dataset.zuco1`, `dataset.zuco2`, `source.zuco1` and `source.zuco2` (`ls res/store/pins`).

## Tiers: local and remote

```mermaid
flowchart LR
  laptop[("local store<br/>res/store")]
  colab[("another machine's<br/>local store")]
  drive[("DirTier<br/>mounted Drive folder")]
  laptop -- "publish after commit<br/>(store push retries)" --> drive
  drive -- "fetch on a miss,<br/>verified before install" --> colab
  colab -- publish --> drive
```

- A `Tier` is anything that can `has`, `manifest`, `fetch` and `publish` whole artifacts (`tier.rs:36-89`). `DirTier`
  is a directory laid out like a store (`objects/<2 hex>/<key>/`, `tmp/`). Its root must be absolute and must already
  exist, so an unmounted Drive path is never silently created on local disk (`tier.rs:104-146`).
- Nothing fetched is trusted. A torn or partial remote copy fails verification and counts as a miss (`store.rs:611-629`).
- The CLI attaches a tier with `--remote DIR` or `$THE_STORE_REMOTE`, read from the shell or `.env` (`crates/the-cli/src/main.rs:51-53`, `:64-67`). Python passes
  `remote` explicitly.
- `sources/`, `stamps/` and `locks/` are machine-local and never published.

## Constants

| Constant                          | Value                                                                   | What it sets                                                      | Source                             |
| --------------------------------- | ----------------------------------------------------------------------- | ----------------------------------------------------------------- | ---------------------------------- |
| `KEY_CONTEXT`                     | `thought-embeddings 2026-11 artifact key v1`                            | key domain separation                                             | `key.rs:31`                        |
| `EXACT_F64`                       | $2^{53}$                                                                | integral floats below it are written as integers                  | `key.rs:257`                       |
| `CLOSURE_CONTEXT`                 | `thought-embeddings 2026-11 producer closure v1`                        | closure domain separation                                         | `lockfile.rs:13`                   |
| `OUTPUT_CONTEXT`, `GROUP_CONTEXT` | `... artifact output v1`, `... artifact group v1`                       | output and group hashes                                           | `manifest.rs:45`, `manifest.rs:48` |
| `MANIFEST`                        | `manifest.json`                                                         | the manifest's name; no artifact file may use it                  | `manifest.rs:39`                   |
| `FORMAT`                          | 1                                                                       | manifest format version                                           | `manifest.rs:42`                   |
| `HEADER_LEN`                      | 4 x 1024 = 4096 B                                                       | an NPY header, written last and hashed by merging BLAKE3 subtrees | `hashing.rs:16`                    |
| `STEP`                            | 1 MiB                                                                   | bytes per hashing step of a header-last file                      | `hashing.rs:82`                    |
| `PARALLEL_MIN`                    | 128 KiB                                                                 | shortest input hashed on every core                               | `hashing.rs:86`                    |
| `SOURCE_CHUNK`                    | 16 MiB                                                                  | bytes per step when hashing a source file                         | `manifest.rs:502`                  |
| `OVERLAP_MIN`                     | 256 KiB                                                                 | NPY write size from which hashing and writing overlap             | `npy.rs:285`                       |
| `BLOB_LEVEL`                      | 3                                                                       | zstd level of every blob; part of a blob's bytes, so of its hash  | `blob.rs:41`                       |
| `FILE_BUFFER`                     | 1 MiB                                                                   | blob writer buffer                                                | `blob.rs:44`                       |
| `STORE_ENV`                       | `THE_STORE`                                                             | the store root override                                           | `location.rs:31`                   |
| `WORKSPACE_MARKER`                | `experiments/catalog.toml`                                              | the file that marks a workspace root                              | `location.rs:34`                   |
| `GcOptions::default`              | report only, staging older than 24 h, artifacts younger than 1 h spared | GC                                                                | `store.rs:153-161`                 |

**Hash while writing.** An NPY file's data starts at byte 4096 (`npy.rs:3`), and its header, which holds the row
count, is written last. BLAKE3 is a tree over 1 KiB chunks. Because the first four chunks form a complete subtree,
`HeaderLastHasher` hashes the body as it streams and merges the header's subtree in at the end (`hashing.rs:1-6`,
`hashing.rs:57-60`):

$$
\mathrm{BLAKE3}(\mathit{header}_{4096} \Vert \mathit{body}) = \mathrm{merge}\big(\mathrm{cv}(\mathit{header}),\ \mathrm{cv}(\mathit{body}_{[4,8)}),\ \mathrm{cv}(\mathit{body}_{[8,16)}),\ \ldots\big)
$$

The ranges are in 1 KiB chunks, counted from the start of the file. So `FileEntry::blake3` is known the moment
`finish` returns, without reading the file back. Measured costs of these paths are in [performance.md](performance.md).

## Code

Produce once, then hit (the crate's own doctest, `crates/the-store/src/lib.rs:33-48`):

```rust
use the_store::{Determinism, Producer, Recipe, Store};

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let recipe = Recipe::new("demo.greeting", Producer::built_in("doc-example", "1"))
    .params(&serde_json::json!({ "n": 3 }))?;
  let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    std::fs::write(dir.join("greeting.txt"), "hello")?;
    Ok(())
  })?;
  assert_eq!(std::fs::read_to_string(artifact.path("greeting.txt")?)?, "hello");
  Ok(())
}
```

`cargo run -p the-store --example walkthrough` goes through the whole life cycle in a temporary store. Its output
(the keys depend on the build: the example keys by its crate closure):

```text
1. produced ceb1c3612af1...c4c1 (Created)
   asked again: Hit, verified by its stamp
2. mapped samples.npy: shape [4, 3], first row [0.0, 0.5, 0.25]
3. after tampering: artifact ceb1c3612af1...c4c1 is corrupt: notes.txt does not match its manifest
   recomputed and verified again; quarantined copies: 1
4. gc kept 2, removed 1 (1 bytes), cleared 1 quarantined
```

From Python, `the.Store()` opens the same default root ([python.md](python.md)).
