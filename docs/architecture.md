# How it fits together

One Cargo workspace, and one [store](glossary.md#store) that every crate saves its work in. This page shows the
crates, the store and the threads. The path of the data is on the [map](README.md).

## The crates

![The crates on eight bands: a crate needs only its own band or a band below, nothing below the models band reaches
Burn, and three edges a test forbids are barred](img/arch-crates.svg)

Read it bottom up. Dashed crates are placeholders. The exact edges are in each crate's `Cargo.toml`; two sit behind a
feature: `net` for `the-ingest` and `the-hub` -> `the-io`, `fixtures` for `the-bench` -> `the-adapter` and
`the-train`. The facade's re-exports live in `crates/the/src/lib.rs`.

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

![A recipe's seven fields, each written as its length and then its bytes, fall in order into BLAKE3, which lets out a
32-byte key](img/core-key-fields.svg)

A [recipe](glossary.md#recipe) is everything that decides a result. Its hash is the [key](glossary.md#key), and the
key is the artifact's name on disk (`crates/the-store/src/key/mod.rs`, `Recipe::key`).

| Part | What it is | Example |
| --- | --- | --- |
| [kind](glossary.md#kind) | what the artifact is | `ir.recording` |
| [producer](glossary.md#producer) | the code: a name, a version, a [closure](glossary.md#closure) | `the-view/epochs` |
| parameters | every setting that changes the output, in one [canonical](glossary.md#canonical-parameters) form | `{"step":50,"window":350}` |
| [inputs](glossary.md#input) | the keys or hashes it was made from, in order | a recording's key |

Change any part and the key changes. Field order and number spelling do not: `350.0` and `350` give one key. The
figure hashes the recipe that `the_key_encoding_is_stable` pins (`crates/the-store/src/key/tests.rs`), in derive-key
mode under the context string `thought-embeddings 2026-11 artifact key v1`. Its params are
`{"window":350.0,"tasks":["SR","NR"],"lr":0.001}`, 45 bytes in canonical form; the figure shortens the list.

## The store: a hit and a miss

![Three callers ask the store at once: one key is a hit, one is fetched from the remote tier and one is produced, each
miss under its key's lock and published from tmp/ by one rename](img/store-hit-miss.svg)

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

![The store as a cabinet of folders, with an artifact staged in tmp/ and the same folder renamed into objects/ under
its shard and key](img/store-layout.svg)

The store is `$THE_STORE`, else `res/store` in the [workspace](glossary.md#workspace). A published artifact is never
rewritten, so readers [memory-map](glossary.md#mmap) its files.

| Idea | In one line |
| --- | --- |
| [stamp](glossary.md#stamp) | what the files looked like at the last full hash; while it matches, a read hashes nothing |
| [pin](glossary.md#pin) | a name that points at a key, such as `dataset.zuco1` |
| [garbage collection](glossary.md#gc) | removes what no pin reaches, through inputs; reports only, unless `--apply` |
| [remote tier](glossary.md#tier-remote) | a second folder of whole artifacts (`--remote DIR`, else `THE_STORE_REMOTE`); a miss looks there before it computes |

| Folder | Holds |
| --- | --- |
| `objects/<shard>/<key>/` | published artifacts; the shard is the key's first two hex digits |
| `tmp/<key>-<suffix>/` | work in progress, hidden from readers; the manifest is written last |
| `stamps/<key>.json` | one stamp per verified artifact |
| `pins/<name>` | one pin per name |
| `locks/<key>.lock` | one lock file per key: one producer at a time |
| `sources/<id>.json` | the fingerprint of one source file |
| `quarantine/` | copies that failed a check |
| `local/` | machine areas (`downloads`, `compute`, `live`), made on first use |

`Store::open` makes the first seven. A new artifact is copied to the tier when one is attached. `stamps/`, `locks/`,
`sources/` and `local/` describe one machine and never go there.

```sh
the store status    # counts: artifacts, bytes, pins, staging, quarantine, the tier
the store gc        # what would go; add --apply to remove it
```

## Re-keying and closures

![An upgrade of rustls gives a new closure hash only to the facade and the hosts, which turn net on, while the-ingest,
the-data and the-view keep their keys](img/store-closures.svg)

Work runs again only when a key moves: a [re-key](glossary.md#re-key). A key moves only when a part of its recipe
does. The closure is the part that tracks dependencies: what one crate alone compiles, on every target. A
dev-dependency and a feature another crate turns on are left out, and a workspace crate counts by name only. The
closures live in `closures.lock`, written by `cargo run -p the-testguard -- closures`.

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

![A task's round trip from a plain thread through the runtime to the compute pool and the file lanes and back, then
block_on refused on a runtime worker and on a rayon worker](img/concurrency-threads.svg)

Async is for waiting, rayon is for computing. `the-io` holds the one [async runtime](glossary.md#async-runtime)
(`crates/the-io/src/lib.rs`); the store holds the two [lanes](glossary.md#lane) for blocking file calls
(`crates/the-store/src/io.rs`). The call lane runs whole store calls, which may take a key's lock; the leaf lane runs
single file calls and never takes one, so a locked call can always wait on it. A store call on a runtime thread panics
in debug builds.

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
