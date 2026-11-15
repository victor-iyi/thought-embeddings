# thought-embeddings documentation

Each page explains one part of the system as it is built today. Pages are short and use plain words. A page names
the file and the symbol behind what it says, and the command behind every number.

**A word you do not know?** Look it up in the [glossary](glossary.md).

## How the pages are arranged

One folder per part of the system. A folder's `README.md` is its main page; the other pages in it go deeper.

```text
docs/
  README.md        this index
  glossary.md      every special word
  guide/           using it: commands, configuration, examples, Python
  design/          how it fits together: architecture, re-keying, performance
  store/           the content-addressed store
  ir/              THE-IR, the dataset-agnostic format
  ingest/          the engine: fetch, build, verify
  views/           epochs, masks, splits, frames, fits and batches over THE-IR
  verdict/         scoring: metrics with their basis, floors, statistics, parity with `zte`
  testing/         the test runner, its budgets, and CI
  datasets/        adding a dataset, the adapter contract, and one folder per dataset (zuco/)
  formats/         the file formats the adapters read (mat-v5/, mat-v73-hdf5/)
  img/             the figures
```

## Where to start

```mermaid
flowchart TD
  q{"What do you want to do?"}
  q -->|"look up a word"| gloss["glossary.md"]
  q -->|"run it"| guide["guide/<br/>usage, configuration"]
  q -->|"try an example"| ex["guide/examples.md"]
  q -->|"use it from Python"| py["guide/python.md"]
  q -->|"understand it"| design["design/<br/>architecture, re-keying"]
  q -->|"measure it"| perf["design/<br/>performance, speed and memory"]
  q -->|"score embeddings"| verdict["verdict/<br/>metrics, floors, parity"]
  q -->|"run the tests"| testing["testing/<br/>testguard, CI"]
  q -->|"add a dataset"| add["datasets/<br/>adding a dataset, adapter contract"]
  design --> store["store/"]
  design --> ir["ir/"]
  design --> ingest["ingest/"]
  design --> views["views/"]
  ingest --> formats["formats/<br/>mat-v5/, mat-v73-hdf5/"]
  ingest --> zuco["datasets/zuco/"]
  add --> ir
```

## The system on one page

```mermaid
flowchart LR
  src["source files"] --> ingest["ingest/<br/>fetch, build, verify"]
  ingest --> ir[("ir/<br/>THE-IR")]
  ir --> views["views/<br/>epochs, masks, splits, batches"]
  views --> verdict["verdict/<br/>metrics, floors, statistics"]
  views --> later["training, decoding<br/>(planned)"]
  later --> verdict
  store[["store/: every box above is a stored artifact"]] -.- ingest
  store -.- ir
  store -.- views
  store -.- verdict

  classDef planned stroke-dasharray: 4 3
  class later planned
```

Each box names the folder that explains it.

## Pages

### Start here

| Page                    | What it covers                                    |
| ----------------------- | ------------------------------------------------- |
| [Glossary](glossary.md) | every special words & concepts and what they mean |

### Guide: `guide/`

| Page                                    | What it covers                                                           |
| --------------------------------------- | ------------------------------------------------------------------------ |
| [Usage](guide/usage.md)                 | the commands: build, fetch, ingest, verify, the store, benchmarks, tests |
| [Configuration](guide/configuration.md) | where files go, the `THE_*` variables, the `.env` file                   |
| [Examples](guide/examples.md)           | every runnable example, Rust and Python, and how to run it               |
| [Python](guide/python.md)               | the `thought_embeddings` package (`import the`)                          |

### Design: `design/`

| Page                                           | What it covers                                                   |
| ---------------------------------------------- | ---------------------------------------------------------------- |
| [Architecture](design/architecture.md)         | the crates, what each owns, and how they depend on each other    |
| [Re-keying](design/rekeying.md)                | which changes make the store compute something again             |
| [Performance](design/performance.md)           | how to measure with the benchmarks, and how to read their tables |
| [Speed and memory](design/speed-and-memory.md) | what the design does to be fast and to use little memory; bounds |

### The store: `store/`

| Page                                   | What it covers                                                              |
| -------------------------------------- | --------------------------------------------------------------------------- |
| [The store](store/README.md)           | recipes, keys and `get_or_create`: how nothing is computed twice            |
| [The store on disk](store/layout.md)   | what is on disk, how a read is checked, pins and garbage collection         |
| [Inside the store](store/internals.md) | the exact steps of `get_or_create`, locks, the remote tier, hashing writers |

### THE-IR: `ir/`

| Page                                           | What it covers                                               |
| ---------------------------------------------- | ------------------------------------------------------------ |
| [THE-IR](ir/README.md)                         | the ideas: a recording, a dataset, capabilities, levels, ids |
| [THE-IR: the files](ir/files.md)               | every file of a recording and of a dataset, column by column |
| [THE-IR: writing and reading](ir/api.md)       | the code that writes a recording and reads one back          |
| [THE-IR: rules and versions](ir/invariants.md) | the rules every artifact keeps, versions, and the errors     |

### Getting a dataset in: `ingest/`

| Page                                  | What it covers                                           |
| ------------------------------------- | -------------------------------------------------------- |
| [The ingest engine](ingest/README.md) | the engine: the build, one read per file, units and jobs |
| [Fetching](ingest/fetch.md)           | downloading a dataset: parallel, resumable, checksummed  |
| [Verify](ingest/verify.md)            | checking a parse against an independent reader           |

### Views: `views/`

| Page                                | What it covers                                               |
| ----------------------------------- | ------------------------------------------------------------ |
| [Views](views/README.md)            | what a view is, the artifacts each one writes, how they join |
| [Epochs](views/epochs.md)           | epochs: anchors, windows, policies, containment              |
| [Masks](views/masks.md)             | masks and the NaN scan: what data is there                   |
| [Splits](views/splits.md)           | splits: folds, roles and the four protocols                  |
| [Frames](views/frames.md)           | frames, fitted transforms, resampling, band power, batches   |
| [Stopping a build](views/cancel.md) | how a view build is cancelled, and what a stop leaves behind |

### Verdict: `verdict/`

| Page                                 | What it covers                                                             |
| ------------------------------------ | -------------------------------------------------------------------------- |
| [Verdict](verdict/README.md)         | what a metric with basis is, the scorecard, fit honesty, how to run it     |
| [Galleries](verdict/galleries.md)    | the four galleries, excluded queries, ties, chance, scores                 |
| [Floors](verdict/floors.md)          | brain-free floors, clearing one, and the floor numbers measured on ZuCo    |
| [Statistics](verdict/statistics.md)  | the bootstrap, the binomial tail, permutations, a sweep over folds         |
| [Parity with zte](verdict/parity.md) | what is compared with Python, the tolerances, running it on a Drive export |

### Testing: `testing/`

| Page                         | What it covers                                                                |
| ---------------------------- | ----------------------------------------------------------------------------- |
| [Testing](testing/README.md) | testguard, memory and time budgets, the result cache and how to update them   |
| [CI](testing/ci.md)          | the CI jobs, the memory canary, the nightly build, and the plan for GPU tests |

### Datasets: `datasets/`

| Page                                                 | What it covers                                                    |
| ---------------------------------------------------- | ----------------------------------------------------------------- |
| [Adding a dataset](datasets/adding-a-dataset.md)     | how to write an adapter, step by step                             |
| [The adapter contract](datasets/adapter-contract.md) | what an adapter must write, and what the engine hands it          |
| [ZuCo](datasets/zuco/README.md)                      | ZuCo 1.0 and ZuCo 2.0 side by side, and which module owns what    |
| [ZuCo pipeline](datasets/zuco/pipeline.md)           | one ZuCo file through a build, end to end, and what its keys hold |
| [ZuCo L2](datasets/zuco/l2.md)                       | the L2 layout both ZuCo corpora parse into                        |
| [ZuCo parity](datasets/zuco/parity.md)               | the digest that `verify` compares, and the rounding bound         |
| [Dataset registry](../datasets/README.md)            | every dataset thought-embeddings knows, and what a record holds   |

### File formats: `formats/`

| Page                                              | What it covers                                                 |
| ------------------------------------------------- | -------------------------------------------------------------- |
| [MAT v5](formats/mat-v5/README.md)                | a MAT v5 file byte by byte: the header, tags and arrays        |
| [MAT v5 reader](formats/mat-v5/reader.md)         | how the MAT v5 reader walks a file, its buffers and its limits |
| [MAT v7.3](formats/mat-v73-hdf5/README.md)        | a MAT v7.3 file: the map, and how to read one                  |
| [MAT v7.3 layout](formats/mat-v73-hdf5/layout.md) | the HDF5 bytes, from the first one to the samples              |
| [MAT v7.3 reader](formats/mat-v73-hdf5/reader.md) | the reader's strategy: order, memory, threads, limits          |

## Crate status

Each library crate exports a `STATUS` constant. `the::CRATES` (`crates/the/src/lib.rs`) lists them all in phase
order.

- A crate is marked built once its [phase](glossary.md#phase)'s [gate](glossary.md#gate) has passed. `the-view` and
  `the-verdict` are built: phase 2's gate passed on a real checkpoint (see [Verdict: parity](verdict/parity.md)).
- `the bench` prints the same table, and so does Python's `the.crates()`.
- The test `crates/the/tests/docs_crates.rs` fails if the table below, or its copy in the root README, differs from
  `the::CRATES`. Run it with `cargo test -p the --test docs_crates`.

<!-- crates:begin -->

| Crate          | Phase | Built | Summary                                                                                                       |
| -------------- | ----- | ----- | ------------------------------------------------------------------------------------------------------------- |
| `the-store`    | 0     | yes   | Content-addressed artifacts, verified reads, tiers, pins, GC, NPY columns, per-crate closures                 |
| `the-ir`       | 1     | yes   | Dataset-agnostic IR: streams, spans, events, extents, features, texts by content id, capabilities             |
| `the-adapter`  | 1     | yes   | The adapter contract (Adapter, Native, Parity, Source) and shared format readers (MAT v5, MAT v7.3)           |
| `the-ingest`   | 1     | yes   | Dataset-agnostic engine: fetch (resumable, checksummed), single-read parse, lower, index, parity              |
| `the-data`     | 1     | yes   | Dataset adapters, one submodule per dataset (ZuCo 1.0, ZuCo 2.0), and the dataset registry                    |
| `the-view`     | 2     | yes   | Views over THE-IR for any dataset: epochs, segment policies, masks, splits, fitted transforms, packed batches |
| `the-verdict`  | 2     | yes   | Evaluation: metrics that carry their basis, brain-free floors and statistics                                  |
| `the-kernels`  | 3     | no    | Custom CubeCL kernels, written only where a profile shows stock operations dominate                           |
| `the-nn`       | 3     | no    | Model definitions on Burn: the thought encoder, Qwen2.5 and Telepath's bridge                                 |
| `the-train`    | 4     | no    | Training: the stratified sampler, runs keyed by recipe and the fold x seed x arm matrix                       |
| `the-telepath` | 6     | no    | Telepath, the decoder: frozen Qwen2.5 steered by a trained bridge, gated by eight controls                    |
| `the-lens`     | 7     | no    | Lens: saliency, attention and latency read-outs for one reading                                               |

<!-- crates:end -->

Six more workspace members are not library crates, so they have no `STATUS`: the facade `the`, the binary
`the-cli`, the benchmarks `the-bench`, the Python bindings `the-py`, the stub generator `the-stub-gen` and the test
runner `the-testguard` ([Testing](testing/README.md)). [Architecture](design/architecture.md) shows how all eighteen
members fit together.
