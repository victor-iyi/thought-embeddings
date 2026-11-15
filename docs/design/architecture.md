# Architecture

thought-embeddings is one Cargo workspace with eighteen members (`Cargo.toml`, `members`):

| Kind            | Members                                                                               |
| --------------- | ------------------------------------------------------------------------------------- |
| library crates  | twelve; six are built or in progress, six wait for later phases                       |
| the Rust facade | `the`: one dependency that re-exports every library crate                             |
| hosts           | `the-cli` (the `the` binary), `the-bench` (the benchmarks), `the-py` (Python package) |
| a build tool    | `the-stub-gen`: writes the Python package's type stubs                                |
| a test tool     | `the-testguard`: runs the test binaries under memory and time budgets ([Testing](../testing/README.md)) |

A [phase](../glossary.md#phase) is a step of the plan. Phases 0 and 1 are built: the store, THE-IR, the adapter
contract, the engine and the two ZuCo adapters. Phase 2 is under way: the views work today, and scoring
(`the-verdict`) works too ([Verdict](../verdict/README.md)); the phase's gate on real embeddings has not run. The status table is in [documentation index](../README.md#crate-status).

- [Dependency graph](#dependency-graph)
- [The rules that shape it](#the-rules-that-shape-it)
- [What each member owns](#what-each-member-owns)
- [The source tree](#the-source-tree)
- [How they work together](#how-they-work-together)
- [What re-keys the store](#what-re-keys-the-store)

## Dependency graph

An arrow points from a crate to a crate it depends on. Solid boxes are built or in progress. Dashed boxes are
placeholders for later phases.

Every library crate also depends on `the-store`. Those arrows are left out to keep the picture readable.

```mermaid
flowchart BT
  subgraph p0["phase 0"]
    store["the-store"]
  end

  subgraph p1["phase 1"]
    ir["the-ir"]
    adapter["the-adapter"]
    ingest["the-ingest"]
    data["the-data"]
  end

  subgraph p2["phase 2"]
    view["the-view"]
    verdict["the-verdict"]
  end

  subgraph later["phases 3 to 7"]
    kernels["the-kernels"]
    nn["the-nn"]
    train["the-train"]
    telepath["the-telepath"]
    lens["the-lens"]
  end

  subgraph hosts["facade and hosts"]
    facade["the<br/>re-exports all twelve library crates"]
    cli["the-cli<br/>binary: the"]
    bench["the-bench<br/>benchmarks"]
    py["the-py<br/>Python: thought_embeddings"]
  end

  ir --> store
  adapter --> ir
  ingest --> adapter
  ingest --> ir
  data --> adapter
  data --> ir
  data -. "tests only" .-> ingest
  view --> ir
  verdict --> view
  nn --> kernels
  train --> view
  train --> nn
  telepath --> nn
  telepath --> train
  telepath --> verdict
  lens --> nn
  lens --> verdict
  cli --> facade
  cli --> bench
  bench --> facade
  py --> facade

  classDef planned stroke-dasharray: 4 3
  class kernels,nn,train,telepath,lens planned
```

Where this comes from: the `[dependencies]` table of each `crates/*/Cargo.toml` and of
`bindings/python/Cargo.toml`.

- The dashed arrow is a dev-dependency: the tests of `the-data` run the engine on made-up files.
- `the-bench` can also name `the-adapter` directly, to switch on its test writers (the `fixtures` feature in
  `crates/the-bench/Cargo.toml`).
- `the-stub-gen` depends on no workspace crate. It reads the built Python extension.

## The rules that shape it

| Rule                                                      | Why                                                                    |
| --------------------------------------------------------- | ---------------------------------------------------------------------- |
| `the-data` never depends on `the-ingest`                  | an upgrade of the download stack must not parse every dataset again    |
| `the-view` depends on neither `the-data` nor `the-ingest` | a library only the views use must not parse a dataset again            |
| Test-only dependencies count for nothing                  | a test tool must not change any artifact's [key](../glossary.md#key)   |
| Only an adapter names a dataset                           | everything after the adapter reads THE-IR, so it works for any dataset |
| Hosts sit above the facade                                | no library depends on a host, so a host's dependencies re-key no data  |

The first three rules are about [closures](../glossary.md#closure): the hash of what a crate can link is part of every
key that crate makes. Tests in `crates/the-store/src/lockfile/tests.rs` hold them, and [Re-keying](rekeying.md)
explains them.

The fourth rule means: `the-ir`, `the-adapter`, `the-ingest` and `the-view` hold no code for one dataset. All of it
is in that dataset's module under `crates/the-data/src`.

## What each member owns

| Member         | Owns                                                                     | Read more                                               |
| -------------- | ------------------------------------------------------------------------ | ------------------------------------------------------- |
| `the-store`    | the content-addressed [store](../glossary.md#store)                      | [The store](../store/README.md)                         |
| `the-ir`       | THE-IR: the tables of a recording and a dataset, their writer and reader | [THE-IR](../ir/README.md)                               |
| `the-adapter`  | the contract a dataset implements, and the file-format readers           | [The adapter contract](../datasets/adapter-contract.md) |
| `the-ingest`   | the engine: fetch, build, verify, the indexes                            | [The ingest engine](../ingest/README.md)                |
| `the-data`     | everything about one dataset: the two ZuCo adapters, and the registry    | [datasets/](../datasets/)                               |
| `the-view`     | views over THE-IR: epochs, NaN runs, masks, splits                       | [Views](../views/README.md)                             |
| `the-verdict`  | scoring: metrics with their basis, brain-free floors, statistics         | [Verdict](../verdict/README.md)                         |
| five more      | phases 3 to 7; each exports only its `STATUS` today                      | [documentation index](../README.md#crate-status)        |
| `the`          | the Rust API in one dependency                                           | `crates/the/src/lib.rs`                                 |
| `the-cli`      | the `the` binary                                                         | [Usage](../guide/usage.md)                              |
| `the-bench`    | the benchmark suites and their reports                                   | [Performance](performance.md)                           |
| `the-py`       | the `thought_embeddings` Python package, also `import the`               | [Python](../guide/python.md)                            |
| `the-stub-gen` | writes the package's `.pyi` stubs from the built extension               | `bindings/python/tools/stub-gen`                        |
| `the-testguard`| runs the test binaries under memory and time budgets, with a result cache | [Testing](../testing/README.md)                         |

A little more on each:

- **`the-store`** holds keys, [manifests](../glossary.md#manifest), verified reads, the lock per key,
  [pins](../glossary.md#pin), garbage collection and the remote tier. It also has writers that hash a file while they
  write it, [fingerprints](../glossary.md#fingerprint) of source files, and the closure of each crate.
- **`the-ir`** holds the layout of every table, the code tables, text ids by content, the dataset card and the
  [capabilities](../glossary.md#capability).
- **`the-adapter`** holds what every adapter needs:
  - the traits `Adapter`, `Native` and `Parity`;
  - the `Source`, which hashes a file while it is read;
  - the readers several datasets can share: `mat` (MAT v5), `mat73` over `hdf5` (MAT v7.3), `parity` digests, and
    `samples` (conversion to `f32`).
- **`the-ingest`** is the same for every dataset. It re-exports `the-adapter`.
- **`the-data`** has `zuco` (what both ZuCo datasets share), `zuco1`, `zuco2` and `registry`.
- **`the-view`** makes nine kinds of artifact: `view.epochs`, `view.nan_recording`, `view.nan`, `view.masks`,
  `view.split_units`, `view.splits`, `view.resampled`, `view.fit` and `view.band_power`. Frames and packed batches are
  derived, not stored. Its `testing` feature builds small made-up datasets. Its `STATUS` says not built until the
  phase's checks on the real corpus have run.
- **`the`** adds five things of its own: `the::CRATES`, `the::telemetry`, `the::dotenv`, `the::open_store` and
  `the::testing`. The last one is behind the `testing` feature. It makes a scratch workspace for tests
  (`crates/the/src/testing.rs`, `scratch_workspace`).
- **`the-cli`** has four working commands (`datasets`, `ingest`, `store`, `bench`) and six placeholders for later
  phases (`crates/the-cli/src/main.rs`, `Command`).
- **`the-bench`** is a host like `the-cli`: it reaches the system only through `the`. It has no `STATUS` and is not
  in `the::CRATES`. The binary links it to run `the bench`.

## The source tree

Abridged to the folders the table names. A name that ends in `/` is a folder of several files.

```text
crates/
  the-store/     src: store/ key/ manifest/ hashing/ npy/ blob/ sources/ lockfile/ finite/
                      tier.rs producer.rs file.rs mmap.rs apart.rs cancel.rs durable.rs location.rs
                      environment.rs error.rs testing.rs        (+ build.rs)
  the-ir/        src: layout/ recording/ dataset/ text/ montage/
                      card.rs coded.rs json.rs tables.rs error.rs testing.rs
  the-adapter/   src: adapter/ mat/ mat73/ hdf5/ parity/ samples/
                      source.rs probe.rs ahead.rs crew.rs error.rs
  the-ingest/    src: engine/ fetch/ index/ jobs/ location/ testing/ util.rs
  the-data/      src: zuco/ zuco1/ zuco2/ registry/ support.rs
  the-view/      src: epochs/ masks/ nan_runs/ splits/ testing/
                      view.rs batch.rs table.rs lineage.rs json.rs error.rs
  the-verdict/ the-kernels/ the-nn/ the-train/ the-telepath/ the-lens/     src: lib.rs
  the/           src: lib.rs dotenv.rs testing.rs telemetry/        examples/: common/ pipeline/ and five more
  the-cli/       src: main.rs host.rs output.rs datasets.rs ir.rs bench.rs ingest/ store/
  the-bench/     src: suites/ measure.rs suite.rs run.rs report.rs table.rs alloc.rs process.rs
                      machine.rs options.rs scratch.rs error.rs        benches/: one line per suite
bindings/python/ src/ (the-py)   python/thought_embeddings/   python/the/   tools/stub-gen/
```

## How they work together

A dataset enters once, through its [adapter](../glossary.md#adapter). It leaves as THE-IR in the store. Everything
after that reads THE-IR.

```mermaid
flowchart LR
  src["res/data/&lt;id&gt;<br/>source files"]
  subgraph engine["the-ingest (same for every dataset)"]
    build["build: one unit per recording,<br/>largest first, every core"]
  end
  subgraph data["the-data (the adapter)"]
    native["Native::parse<br/>(lossless, optional)"]
    lower["Adapter::lower"]
  end
  subgraph store["the-store (res/store)"]
    l2[("native artifact<br/>e.g. zuco1.l2")]
    rec[("ir.recording<br/>one per unit")]
    idx[("ir.dataset + ingest.source<br/>pinned dataset.&lt;id&gt;, source.&lt;id&gt;")]
    views[("view.epochs, view.masks,<br/>view.splits, ...")]
  end
  view["the-view"]
  hosts["the-cli, the-py,<br/>later phases"]

  src --> build
  build --> native --> l2
  l2 --> lower --> rec
  rec --> idx
  idx --> view --> views
  idx --> hosts
  views --> hosts
```

Step by step:

1. The engine finds the dataset's [units](../glossary.md#unit-source). A unit is the files of one recording.
2. For each unit it runs the adapter's [native parse](../glossary.md#native-parse), if the adapter has one. The result
   is an artifact.
3. It runs the adapter's [lowering](../glossary.md#lowering). The result is one `ir.recording` artifact.
4. It writes two indexes and pins them: `source.<id>` and `dataset.<id>`.
5. A reader opens the pinned dataset index and maps recordings when it needs them.
6. A view reads the recordings and stores small tables of rows that point into them.

Every step asks the store first ([`get_or_create`](../glossary.md#get-or-create)). So a second run on unchanged files
does no work.

More detail: the build in [The ingest engine](../ingest/README.md), reading in [THE-IR: writing and
reading](../ir/api.md#reading), and the views in [Views](../views/README.md).

## What re-keys the store

A change makes the store compute something again only if it changes that thing's key. The full table, change by
change, is on its own page: **[Re-keying](rekeying.md)**.

The short version:

- Editing code does not change a key. Bump the producer's version when its output changes.
- A changed source file re-parses that one file.
- A dependency upgrade re-keys only the crates that can link the upgraded package.
- A new dataset card re-keys only the dataset index.
