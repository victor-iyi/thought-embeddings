# Architecture

thought-embeddings is one Cargo workspace (`Cargo.toml:1-19`) with sixteen members: twelve library crates, the facade
`the`, the binary `the-cli`, the Python extension `the-py` and its stub generator `the-stub-gen`. Phases 0 and 1 are
built: the store, THE-IR, the adapter contract, the ingest engine and the dataset adapters. The table in [README.md](README.md#crate-status)
gives each crate's status.

- [Dependency graph](#dependency-graph)
- [What each member owns](#what-each-member-owns)
- [How they work together](#how-they-work-together)
- [What re-keys the store](#what-re-keys-the-store)

## Dependency graph

These are the normal workspace dependencies, read from each member's `[dependencies]` table. An arrow points from a
crate to a crate it depends on. The one dashed edge is a dev-dependency.

```mermaid
graph BT
  store["the-store"]
  ir["the-ir"]
  adapter["the-adapter"]
  ingest["the-ingest"]
  data["the-data"]
  view["the-view"]
  verdict["the-verdict"]
  kernels["the-kernels"]
  nn["the-nn"]
  train["the-train"]
  telepath["the-telepath"]
  lens["the-lens"]
  facade["the (facade)"]
  cli["the-cli (binary: the)"]
  py["the-py (Python: thought_embeddings)"]
  stubgen["the-stub-gen"]

  ir --> store
  adapter --> ir
  adapter --> store
  ingest --> adapter
  ingest --> ir
  ingest --> store
  data --> adapter
  data --> ir
  data --> store
  data -. "dev only, feature testing" .-> ingest
  view --> ir
  view --> store
  kernels --> store
  nn --> store
  nn --> kernels
  verdict --> store
  verdict --> view
  train --> store
  train --> view
  train --> nn
  telepath --> store
  telepath --> nn
  telepath --> train
  telepath --> verdict
  lens --> store
  lens --> nn
  lens --> verdict
  facade --> store & ir & adapter & ingest & data & view
  facade --> verdict & kernels & nn & train & telepath & lens
  cli --> facade
  py --> facade
```

Sources: `crates/*/Cargo.toml`, `bindings/python/Cargo.toml` and `bindings/python/tools/stub-gen/Cargo.toml`. The
dashed edge is `crates/the-data/Cargo.toml`'s dev-dependency on `the-ingest` with the `testing` feature. The adapter
tests use it to run the engine over synthetic sources. `the-stub-gen` has no workspace dependency: it reads the built
extension module through `pyo3-introspection`.

Four rules hold the graph in this shape:

| Rule                                                      | Why                                                                                                                                                                                                                             | Enforced by                                                                                                                                                                                                                                                                                                |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `the-data` never depends on `the-ingest` normally         | A dataset's artifacts are keyed on `the-data`'s closure. If that closure reached the engine's download stack (`ureq`, `sha2`, `tracing-indicatif`), an upgrade there would re-parse every source                                | `crates/the-store/src/lockfile.rs:504-517` (the test asserts `the-data` reaches `the-adapter` and `flate2`, and none of `the-ingest`, `ureq`, `sha2`, `tracing-indicatif`, `rustls`)                                                                                                                       |
| Dev-only edges are left out of every closure              | Test tools must not re-key data                                                                                                                                                                                                 | `crates/the-store/src/lockfile.rs:290-329` (`closures` walks normal and build edges only)                                                                                                                                                                                                                  |
| `the-view` depends on neither `the-data` nor `the-ingest` | Views are keyed on `the-view`'s closure and adapter artifacts on `the-data`'s. Kept apart, a view-only dependency (DSP, resampling) never re-parses a dataset, and an adapter or download-stack upgrade never recomputes a view | `crates/the-store/src/lockfile.rs:521-558` (the test asserts `the-view` reaches `the-ir` and `the-store` and none of `the-data`, `the-adapter`, `the-ingest`, `flate2`, `ureq`, `rustls`; that `the-data` does not reach `the-view`; and that nothing `the-view` alone adds is also reached by `the-data`) |
| No code outside `the-data/src/<id>` names a dataset       | Project rule 8: everything downstream reads THE-IR                                                                                                                                                                              | review; `the-ir`, `the-adapter` and `the-ingest` hold no dataset code                                                                                                                                                                                                                                      |

## What each member owns

| Member                                                                          | Owns                                                                                                                                                                                                                                                                                                                                                                                                                                                            | Look at                                                                                                         |
| ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `the-store`                                                                     | Content-addressed artifacts: keys, manifests, verified reads, the per-key lock, pins, GC, the remote tier, NPY and zstd writers that hash while they write, source fingerprints, per-crate dependency closures                                                                                                                                                                                                                                                  | [store.md](store.md); `crates/the-store/src/lib.rs:1-31`                                                        |
| `the-ir`                                                                        | THE-IR: the recording and dataset tables, their writer and their mapped reader, content ids for texts, the dataset card, capabilities                                                                                                                                                                                                                                                                                                                           | [ir.md](ir.md); `crates/the-ir/src/lib.rs:1-20`                                                                 |
| `the-adapter`                                                                   | The contract a dataset implements (`Adapter`, `Native`, `Parity`), the single-pass `Source`, and the readers several datasets share: `mat` (MAT v5), `mat73` over `hdf5` (MAT v7.3), `parity` digests, `samples` conversion to f32                                                                                                                                                                                                                              | [adding-a-dataset.md](adding-a-dataset.md), [formats/](formats/mat-v5.md); `crates/the-adapter/src/lib.rs:1-20` |
| `the-ingest`                                                                    | The engine, the same for every dataset: `fetch`, `build`, `verify`, the source and dataset indexes and their pins, default data and parity folders                                                                                                                                                                                                                                                                                                              | [ingest.md](ingest.md); `crates/the-ingest/src/lib.rs:1-20`                                                     |
| `the-data`                                                                      | Everything dataset-specific: `zuco` (shared by both ZuCo corpora: L2 layout, writer, digest, lowering, montage), `zuco1`, `zuco2`, and the registry of every known dataset                                                                                                                                                                                                                                                                                      | [datasets/zuco.md](datasets/zuco.md); `crates/the-data/src/lib.rs:1-39`                                         |
| `the-view`                                                                      | Views over THE-IR for any dataset; phase 2, in progress: epochs with containment (one artifact per spec and dataset, keyed on every recording's key), NaN runs per (dataset, stream) found by one sequential read of every part, masks (fixated, has samples, NaN per sample) per (epochs, unit kind), splits for the within-dataset protocols asserted disjoint from the data, the `View` that makes them, and synthetic datasets behind its `testing` feature | `crates/the-view/src/lib.rs`                                                                                    |
| `the-verdict`, `the-kernels`, `the-nn`, `the-train`, `the-telepath`, `the-lens` | Phases 2 to 7: placeholders today, each exporting only its `STATUS`                                                                                                                                                                                                                                                                                                                                                                                             | [README.md](README.md#crate-status)                                                                             |
| `the`                                                                           | The Rust API in one dependency: re-exports every crate under a short name (`the::store`, `the::ir`, ...), `the::CRATES`, and `the::telemetry`                                                                                                                                                                                                                                                                                                                   | `crates/the/src/lib.rs:9-67`                                                                                    |
| `the-cli`                                                                       | The `the` binary: `datasets`, `ingest`, `store` and `bench`, plus placeholders for later phases (`train`, `embed`, `verdict`, `transfer`, `decode`, `lens`)                                                                                                                                                                                                                                                                                                     | [USAGE.md](USAGE.md); `crates/the-cli/src/main.rs:128-155`                                                      |
| `the-py`                                                                        | The `thought_embeddings` Python package (also `import the`), a PyO3 extension over the facade                                                                                                                                                                                                                                                                                                                                                                   | [python.md](python.md); `bindings/python/src/lib.rs`                                                            |
| `the-stub-gen`                                                                  | Writes the package's `.pyi` stubs from the built extension                                                                                                                                                                                                                                                                                                                                                                                                      | `bindings/python/tools/stub-gen`                                                                                |

The source tree, abridged to what the table names:

```text
crates/
  the-store/      key.rs manifest.rs store.rs tier.rs npy.rs blob.rs hashing.rs sources.rs lockfile.rs (+ build.rs)
  the-ir/         layout.rs recording.rs dataset.rs text.rs montage.rs card.rs
  the-adapter/    adapter.rs source.rs mat/ mat73/ hdf5/ parity.rs samples.rs probe.rs
  the-ingest/     engine.rs fetch.rs index.rs jobs.rs location.rs
  the-data/       zuco/ zuco1/ zuco2/ registry.rs
  the-view/       epochs.rs masks.rs nan_scan.rs splits.rs view.rs error.rs testing.rs
  the/            lib.rs telemetry.rs
  the-cli/        main.rs datasets_cmd.rs ingest_cmd.rs store_cmd.rs bench.rs
bindings/python/  src/ (the-py)  python/thought_embeddings/  python/the/  tools/stub-gen/
```

## How they work together

A dataset enters once, through its adapter, and leaves as THE-IR in the store. Everything after that reads the IR.

```mermaid
flowchart LR
  src["res/data/&lt;id&gt;<br/>source files"]
  subgraph engine["the-ingest (same for every dataset)"]
    build["build: one unit per recording,<br/>largest first, every core"]
  end
  subgraph data["the-data/src/&lt;id&gt; (the adapter)"]
    native["Native::parse<br/>(lossless, optional)"]
    lower["Adapter::lower"]
  end
  subgraph store["the-store (res/store)"]
    l2[("native artifact<br/>e.g. zuco1.l2")]
    rec[("ir.recording<br/>one per unit")]
    idx[("ir.dataset + ingest.source<br/>pinned dataset.&lt;id&gt;, source.&lt;id&gt;")]
  end
  hosts["the-cli, the-py,<br/>later phases"]

  src --> build
  build --> native --> l2
  l2 --> lower --> rec
  rec --> idx
  idx --> hosts
```

Each step, with the engine code behind it, is walked through in [ingest.md](ingest.md#the-build-end-to-end); readers
then open the pinned `ir.dataset` and map recordings on demand ([ir.md](ir.md#how-a-recording-is-read)).

Every step is `Store::get_or_create` (or a variant of it), so a rerun on unchanged sources only hits the store:
[store.md](store.md#get_or_create).

## What re-keys the store

An artifact's key hashes its kind, its producer (name, version, dependency closure), its canonical parameters and its
inputs ([store.md](store.md#the-key)). A change re-keys an artifact only if it changes one of those. A new key means the
artifact is computed again, and so is everything keyed on it as an input.

| Change                                                                       | Effect                                                                                                                                                                                                                  | Why (source)                                                                                                                                   |
| ---------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Edit a producer's code, version unchanged                                    | **Nothing re-keys**: old artifacts are served. Bump the version when the bytes change                                                                                                                                   | A closure hashes `Cargo.lock` entries (name, version, source, checksum), not source code (`lockfile.rs:290-329`)                               |
| Move code between modules, producer strings unchanged                        | Nothing re-keys (round 14's ZuCo move relied on this)                                                                                                                                                                   | The producer name is a string literal, and the closure is still the calling crate's                                                            |
| Move a `producer!` call into another crate                                   | That producer's artifacts re-key                                                                                                                                                                                        | `producer!` takes the closure of the crate it is written in (`CARGO_PKG_NAME`, `producer.rs:84-93`)                                            |
| Bump a producer version (`ADAPTER_VERSION`, `LAYOUT_VERSION`, `DIGEST_SPEC`) | Its artifacts and everything downstream of them                                                                                                                                                                         | The version is a key field (`key.rs:242`). ZuCo's are at `zuco1/mod.rs:61`, `zuco/layout.rs:29` and `zuco/digest.rs:39`                        |
| Change `Native::params`                                                      | Re-parses every unit, then re-lowers                                                                                                                                                                                    | The params are in the native recipe (`engine.rs:551-560`)                                                                                      |
| Change `Adapter::lowering_params` (ZuCo: the `chanlocs.csv` bytes)           | Re-lowers every recording                                                                                                                                                                                               | `zuco/adapter.rs:211-214` puts `montage::table_hash()` in the lowering params                                                                  |
| Bump `IR_VERSION`                                                            | Re-lowers every recording and re-indexes. Readers refuse the old version                                                                                                                                                | `ir_version` is in the lowering and dataset params (`engine.rs:579-587`, `engine.rs:771-776`), and readers check it (`recording.rs:1443-1455`) |
| Edit a dataset card (prose, preprocessing list)                              | Only `ir.dataset` re-keys, which is cheap. Recordings stay                                                                                                                                                              | The card is a dataset param (`engine.rs:771-776`), not a lowering param                                                                        |
| A source file's bytes change                                                 | Re-parses that unit. Re-lowers only if a group's bytes changed                                                                                                                                                          | Fingerprints are native inputs (`engine.rs:551-560`). Lowering takes group hashes (`engine.rs:564-575`)                                        |
| Upgrade or add a normal dependency of crate X                                | Re-keys every `producer!` artifact of crates whose closure reaches it. Example: `flate2` re-keys `the-data`; `ureq` re-keys `the-ingest`'s indexes and the-cli's own artifacts (through the facade), never `the-data`'s | `lockfile.rs:290-329`, and the reach tests at `lockfile.rs:480-558`                                                                            |
| Add or upgrade a dev-dependency                                              | No closure changes. `LOCK_HASH` changes, which re-keys only `Producer::built_in` keys (tests, the `publish_latency` example)                                                                                            | Dev edges are dropped (`graph`, `lockfile.rs:247-268`). `LOCK_HASH` is the whole lock (`producer.rs:17-21`)                                    |
| Bump the workspace version (`Cargo.toml:22`, now `0.1.0`)                    | Everything                                                                                                                                                                                                              | Every path package's lock entry carries it, and every closure includes its own crate                                                           |
| Change a domain-separation context string                                    | Everything of that kind: keys (`key.rs:31`), closures (`lockfile.rs:13`), output or group hashes (`manifest.rs:45`, `manifest.rs:48`), content ids (`text.rs:124`)                                                      | Each one is the first input to its hash                                                                                                        |
| Upgrade the Rust toolchain                                                   | Nothing re-keys: the compiler is not in any key                                                                                                                                                                         | Only lock entries are hashed. An `Exact` producer whose bytes change anyway is caught against the remote tier's copy (`store.rs:849-861`)      |

This is why a refactor leaves `Cargo.lock` unchanged: a changed lock entry re-keys every crate whose closure reaches it.
