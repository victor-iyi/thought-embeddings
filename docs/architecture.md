# How it fits together

One Cargo workspace, and one [store](glossary.md#store) that every crate saves its work in. This page shows the
crates, the store and the threads. The path of the data is on the [map](README.md).

## The crates

![The crates in eight bands, hosts at the top and the base at the bottom; a crate depends only on its own band or a
band below](img/arch-crates.svg)

Read it bottom up. Green crates are marked built in code (`STATUS.built`); [phase](glossary.md#phase) 2's
[gate](glossary.md#gate) still waits for the owner's confirmation. Grey ones have code and are not yet marked built.
The list lives in `crates/the/src/lib.rs` (`CRATES`).

The shape is deliberate. Tests in `crates/the-store/src/lockfile/tests/resolved.rs` hold the first, second and fourth
rule:

| Rule | What it buys |
| --- | --- |
| `the-data` never depends on `the-ingest` | an upgrade of the download stack parses no dataset again |
| `the-view` depends on neither `the-data` nor `the-ingest` | a library only the views use parses no dataset again |
| Only an [adapter](glossary.md#adapter) names a dataset | everything after it reads THE-IR, so it works for any dataset |
| No data, view or verdict crate reaches the tensor stack | a Burn upgrade moves no dataset, view or score |
| [Hosts](glossary.md#host) sit above the [facade](glossary.md#facade) | a host's dependencies move no data |

## The store: a recipe becomes a key

![How a recipe becomes a key: kind, producer name, version and closure, canonical parameters, then each input are
written as length-prefixed fields and hashed with BLAKE3 into a 32-byte key](img/core-key-fields.svg)

A [recipe](glossary.md#recipe) is everything that decides a result. Its hash is the [key](glossary.md#key), and the
key is the artifact's name on disk (`crates/the-store/src/key/mod.rs`, `Recipe::key`).

| Part | What it is | Example |
| --- | --- | --- |
| [kind](glossary.md#kind) | what the artifact is | `ir.recording` |
| [producer](glossary.md#producer) | the code: a name, a version, a [closure](glossary.md#closure) | `the-view/epochs` |
| parameters | every setting that changes the output, in one [canonical](glossary.md#canonical-parameters) form | `{"step":50,"window":350}` |
| [inputs](glossary.md#input) | the keys or hashes it was made from, in order | a recording's key |

Change any part and the key changes. Field order and number spelling do not: `350.0` and `350` give one key.

## The store: a hit and a miss

```mermaid
sequenceDiagram
  participant C as caller
  participant S as Store
  participant R as remote tier
  participant P as produce
  C->>S: get_or_create(recipe, produce)
  S->>S: checked copy in objects/?
  alt it is there
    S-->>C: Hit
  else the remote tier holds the key
    S->>S: take the key's lock, look again
    S->>R: fetch into tmp/
    S->>S: check, rename into objects/
    S-->>C: Fetched
  else nobody has it
    S->>P: run produce in tmp/
    P-->>S: files
    S->>S: hash, write manifest, flush, rename
    S-->>C: Created
  end
```

`Store::get_or_create` is the one way to make anything costly (`crates/the-store/src/store/produce.rs`). It runs
`produce` only on a miss.

| Promise | How |
| --- | --- |
| Compute once | the [per-key lock](glossary.md#per-key-lock) lets one producer of a key run; the others wait and get its result |
| Never half an artifact | files are written in [staging](glossary.md#staging); one rename [publishes](glossary.md#publish) them |
| Check every read | a [hit](glossary.md#hit) is checked against its [manifest](glossary.md#manifest); a bad copy goes to [quarantine](glossary.md#quarantine) and the call goes on as a miss |
| A failed producer leaves nothing | its staging folder is removed; a rerun starts from the artifacts already finished |

Three programs show it and check what they print:

```sh
cargo run -p the-store --example walkthrough    # make, hit, tamper, recover, pin, collect
cargo run -p the-store --example resume         # a build stopped half way, then run again
cargo run -p the-store --example early_cutoff   # a recipe keyed on a group hash
```

## The store on disk

![The store's seven folders: a new artifact is staged in tmp and renamed into objects under its shard and key; stamps,
pins, locks, sources and quarantine sit beside them](img/store-layout.svg)

The store is `$THE_STORE`, else `res/store` in the [workspace](glossary.md#workspace). A published artifact is never
rewritten, so readers [memory-map](glossary.md#mmap) its files.

| Idea | In one line |
| --- | --- |
| [stamp](glossary.md#stamp) | what the files looked like at the last full hash; while it matches, a read hashes nothing |
| [pin](glossary.md#pin) | a name that points at a key, such as `dataset.zuco1` |
| [garbage collection](glossary.md#gc) | removes what no pin reaches, through inputs; reports only, unless `--apply` |
| [remote tier](glossary.md#tier-remote) | a second folder of whole artifacts (`--remote DIR`, else `THE_STORE_REMOTE`); a miss looks there before it computes |

A new artifact is copied to the tier when one is attached. `stamps/`, `locks/` and `sources/` describe one machine
and never go there.

```sh
the store status    # counts: artifacts, bytes, pins, staging, quarantine, the tier
the store gc        # what would go; add --apply to remove it
```

## Re-keying and closures

![A closure is what one crate alone compiles: the-ingest, the-data and the-view share the store and the IR and differ
elsewhere, so an upgrade of rustls, behind the net feature, moves none of their keys](img/store-closures.svg)

Work runs again only when a key moves: a [re-key](glossary.md#re-key). A key moves only when a part of its recipe
does. The closure is the part that tracks dependencies; it lives in `closures.lock`, written by
`cargo run -p the-testguard -- closures`.

| Change | What gets a new key |
| --- | --- |
| Edit code, version unchanged | nothing: bump the producer's version when its output changes |
| A source file's bytes change | that file's parse; later steps only if their input bytes change ([early cutoff](glossary.md#early-cutoff)) |
| Bump a producer's version or a parameter | that step and every step after it |
| Edit a dataset card | the dataset index only; views are keyed on recordings |
| Upgrade a dependency | every crate whose closure holds the package, and no other |
| Add a dev-dependency, bump the workspace version, upgrade the toolchain | nothing |
| A minor release of Burn or CubeCL | every trained result: they are keyed on the [numerics epoch](glossary.md#numerics-epoch), not a closure |

So a refactor should leave `Cargo.lock` alone.

## Threads and waiting

![Threads, lanes and the waits each may make: plain threads call block_on, the runtime awaits the two file lanes and the
rayon pool and never blocks, and a blocking call from a runtime thread or a rayon worker is refused](img/concurrency-threads.svg)

Async is for waiting, rayon is for computing. `the-io` holds the one [async runtime](glossary.md#async-runtime)
(`crates/the-io/src/lib.rs`); the store holds the two [lanes](glossary.md#lane) for blocking file calls
(`crates/the-store/src/io.rs`).

| You are on | Use |
| --- | --- |
| a plain thread | the sync call, or `the_io::block_on` |
| an async task | the async form; `the_io::compute` for CPU work, `the_io::blocking` for file work |
| Python | the sync call, or `await the.aio.<area>.<name>(...)` in a coroutine |

Every wait takes a [`Cancel`](glossary.md#cancel) and ends when it fires. `cargo run -p the-io --example bridge`
shows a cancel from another thread and the refusal on a rayon worker.

## Speed and memory

| Technique | Where |
| --- | --- |
| Every costly result is stored once | `crates/the-store/src/store/produce.rs`, `get_or_create` |
| A source file is hashed in the pass that parses it | `crates/the-store/src/sources/reader.rs`, `SourceReader` |
| Artifact files are mapped, not loaded | `crates/the-store/src/mmap.rs`, `Mapped` |

This page holds no timings: they are true for one machine and one build. The benchmarks measure them and compare
each run with the one before: [Benchmarks and logging](guide.md#benchmarks-and-logging).
