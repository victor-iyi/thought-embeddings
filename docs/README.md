# thought-embeddings documentation

Each page explains one part of the system as it is built today. A page cites the code it describes (`file:line`) and
the command behind every number.

## Where to start

```mermaid
flowchart TD
  q{"What do you want to do?"}
  q -->|"run it"| usage["USAGE.md"]
  q -->|"understand it"| arch["architecture.md"]
  q -->|"add a dataset"| add["adding-a-dataset.md"]
  q -->|"use it from Python"| py["python.md"]
  arch --> store["store.md"]
  arch --> ir["ir.md"]
  arch --> ingest["ingest.md"]
  ingest --> formats["formats/"]
  ingest --> datasets["datasets/"]
  add --> ir
  add --> ingest
```

## Pages

| Page                                               | What it covers                                                                                     |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| [USAGE.md](USAGE.md)                               | How to build, fetch, ingest, verify, test and debug: the commands                                  |
| [architecture.md](architecture.md)                 | The crates, what each owns, how they depend on each other, and what re-keys the store              |
| [store.md](store.md)                               | The content-addressed store: the key formula, `get_or_create`, the on-disk tree, tiers             |
| [ir.md](ir.md)                                     | THE-IR: the model, its files and dtypes, the code tables, `ContentId`, and how a recording is read |
| [ingest.md](ingest.md)                             | The engine: fetch, single-read build, lowering, the indexes, verify                                |
| [formats/mat-v5.md](formats/mat-v5.md)             | The MAT v5 reader (MATLAB `-v5` to `-v7`)                                                          |
| [formats/mat-v73-hdf5.md](formats/mat-v73-hdf5.md) | The MAT v7.3 reader and the HDF5 subset under it                                                   |
| [datasets/zuco.md](datasets/zuco.md)               | ZuCo 1.0 and ZuCo 2.0: what they are, and how their adapters lower them                            |
| [datasets/zuco-l2.md](datasets/zuco-l2.md)         | The L2 layout both ZuCo corpora parse into                                                         |
| [adding-a-dataset.md](adding-a-dataset.md)         | How to write an adapter, step by step                                                              |
| [python.md](python.md)                             | The `thought_embeddings` package (`import the`)                                                    |
| [performance.md](performance.md)                   | Measured costs, each with the command that printed it, and where memory goes                       |
| [examples.md](examples.md)                         | Every runnable example: purpose, command, data source                                              |

## Crate status

Each crate exports a `STATUS` constant, and `the::CRATES` (`crates/the/src/lib.rs`) lists them all in phase order. A
crate is `built` only once its phase's gate has passed. `the bench` prints the same table, and so does Python's
`the.crates()`. The test `crates/the/tests/docs_crates.rs` fails if the table below, or its copy in the root README,
drifts from `the::CRATES` (`cargo test -p the --test docs_crates`).

<!-- crates:begin -->

| Crate          | Phase | Built | Summary                                                                                                       |
| -------------- | ----- | ----- | ------------------------------------------------------------------------------------------------------------- |
| `the-store`    | 0     | yes   | Content-addressed artifacts, verified reads, tiers, pins, GC, NPY columns, per-crate closures                 |
| `the-ir`       | 1     | yes   | Dataset-agnostic IR: streams, spans, events, extents, features, texts by content id, capabilities             |
| `the-adapter`  | 1     | yes   | The adapter contract (Adapter, Native, Parity, Source) and shared format readers (MAT v5, MAT v7.3)           |
| `the-ingest`   | 1     | yes   | Dataset-agnostic engine: fetch (resumable, checksummed), single-read parse, lower, index, parity              |
| `the-data`     | 1     | yes   | Dataset adapters, one submodule per dataset (ZuCo 1.0, ZuCo 2.0), and the dataset registry                    |
| `the-view`     | 2     | no    | Views over THE-IR for any dataset: epochs, segment policies, masks, splits, fitted transforms, packed batches |
| `the-verdict`  | 2     | no    | Evaluation: metrics that carry their basis, brain-free floors and statistics                                  |
| `the-kernels`  | 3     | no    | Custom CubeCL kernels, written only where a profile shows stock operations dominate                           |
| `the-nn`       | 3     | no    | Model definitions on Burn: the thought encoder, Qwen2.5 and Telepath's bridge                                 |
| `the-train`    | 4     | no    | Training: the stratified sampler, runs keyed by recipe and the fold x seed x arm matrix                       |
| `the-telepath` | 6     | no    | Telepath, the decoder: frozen Qwen2.5 steered by a trained bridge, gated by eight controls                    |
| `the-lens`     | 7     | no    | Lens: saliency, attention and latency read-outs for one reading                                               |

<!-- crates:end -->

The facade `the`, the binary `the-cli`, the Python bindings `the-py` and the stub generator `the-stub-gen` are hosts,
not library crates, so they have no `STATUS`. [architecture.md](architecture.md) shows how all sixteen workspace
members fit together.
