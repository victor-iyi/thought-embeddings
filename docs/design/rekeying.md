# What makes the store compute something again

Every result in the [store](../glossary.md#store) has a [key](../glossary.md#key). The key is a hash of what made the
result. If a change gives a result a new key, the store has never seen that key, so the work runs again. This is
called a [re-key](../glossary.md#re-key). If the key stays the same, the stored result is served.

This page says which changes re-key which results.

- [What is in a key](#what-is-in-a-key)
- [The chain of artifacts](#the-chain-of-artifacts)
- [Change by change](#change-by-change)
- [Why each row holds](#why-each-row-holds)
- [Three rules that keep the damage small](#three-rules-that-keep-the-damage-small)

## What is in a key

A key hashes four things (`crates/the-store/src/key/mod.rs`, `KEY_CONTEXT` and the `key` method below it):

| Part       | What it is                                                                             |
| ---------- | -------------------------------------------------------------------------------------- |
| kind       | the sort of [artifact](../glossary.md#artifact), such as `ir.recording`                |
| producer   | the code that made it: a name, a version, and a [closure](../glossary.md#closure) hash |
| parameters | the settings, in a [canonical](../glossary.md#canonical-parameters) form               |
| inputs     | the keys or hashes of what it was made from, in order                                  |

The closure is a hash of every package the producer's crate can link, as `Cargo.lock` lists them: name, version,
source and checksum (`crates/the-store/src/lockfile/mod.rs`, `closures`). It does not hash source code.

A change re-keys an artifact only if it changes one of these four parts.

## The chain of artifacts

Each artifact names the ones before it as inputs. So a new key at one step gives new keys to the steps after it.

```mermaid
flowchart LR
  src["source file<br/>(its BLAKE3)"] --> native["native parse<br/>(ZuCo: L2)"]
  native -- "group hashes" --> rec["ir.recording"]
  rec -- "recording keys" --> ds["ir.dataset"]
  rec -- "recording keys" --> ep["view.epochs"]
  rec -- "part file hashes" --> nan["view.nan_recording<br/>view.nan"]
  ep --> masks["view.masks"]
  nan --> masks
  rec -- "events, event_texts, extents hashes" --> units["view.split_units"] --> splits["view.splits"]
```

Two edges are worth a second look:

- A recording is keyed on [group](../glossary.md#group) hashes of the native parse, not on its key. A group hash covers
  only the bytes of some files. If a new parse writes the same bytes, the recording keeps its key. This is
  [early cutoff](../glossary.md#early-cutoff) (`crates/the-ingest/src/engine/recipes.rs`, `lowering_inputs`).
- The views are keyed on recordings, not on the dataset index. So a change to the index alone leaves every view in
  place (`crates/the-view/src/epochs/open.rs`, `"view.epochs"`).

## Change by change

`new` means a new key: the work runs again. `same` means the stored result is served. `if bytes change` means the
key only changes when the files it reads hold other bytes.

| Change                                               | Native parse    | `ir.recording`  | `ir.dataset` | `view.epochs` |
| ---------------------------------------------------- | --------------- | --------------- | ------------ | ------------- |
| Edit a producer's code, version unchanged            | same            | same            | same         | same          |
| Move code between modules of one crate               | same            | same            | same         | same          |
| A source file's bytes change                         | new (that unit) | if bytes change | follows      | follows       |
| Bump the native parse's version or `Native::params`  | new             | if bytes change | follows      | follows       |
| Bump the lowering's version or `lowering_params`     | same            | new             | new          | new           |
| Bump `IR_VERSION`                                    | same            | new             | new          | new           |
| Edit a dataset card                                  | same            | same            | new          | same          |
| Bump `EPOCHS_VERSION`, or ask for another epoch spec | same            | same            | same         | new           |
| Upgrade a dependency the adapters reach              | new             | new             | new          | new           |
| Upgrade a dependency only the engine reaches         | same            | same            | new          | same          |
| Upgrade a dependency only the views reach            | same            | same            | same         | new           |
| Add or upgrade a dev-dependency                      | same            | same            | same         | same          |
| Bump the workspace version                           | new             | new             | new          | new           |
| Upgrade the Rust toolchain                           | same            | same            | same         | same          |

"follows" means: new if any recording under it got a new key, else the same.

"if bytes change" holds for an adapter that names groups of files, as the ZuCo adapters do. An adapter with a
native parse and no groups keys each recording on the whole native artifact, so the recording is new whenever the
parse is.

The other views follow the chain above. `view.masks` is new whenever its epochs or its NaN runs are new.

- `view.nan_recording` reads the hashes of a recording's part files. It changes only when the samples change.
- `view.split_units` reads the hashes of a recording's `events.npy`, `event_texts.npy` and `extents.npy`, with its
  subject, task and neural streams. It changes only when those do (`crates/the-view/src/splits/units.rs`,
  `split_units`).

Only a recording whose part files in the stream hold 64 MiB or more has a `view.nan_recording` (`OWN_SCAN_BYTES` in
`crates/the-view/src/nan_runs/scan.rs`). A smaller one is scanned straight into `view.nan`.

## Why each row holds

| Change                             | Why                                                                                   |
| ---------------------------------- | ------------------------------------------------------------------------------------- |
| Edit code, version unchanged       | The closure hashes lock entries, not code. Bump the version when the output changes   |
| Move code inside a crate           | The producer's name is a string, and the closure is still that crate's                |
| Move a `producer!` call to a crate | Its artifacts get new keys: the macro takes the closure of the crate it is written in |
| Source bytes change                | The file's BLAKE3 is a parameter and an input of the native parse                     |
| Native version or params           | Both are in the native parse's recipe                                                 |
| Lowering version or params         | Both are in the recording's recipe                                                    |
| `IR_VERSION`                       | It is a parameter of every recording and of the index. Readers refuse the old one     |
| Dataset card                       | The card is a parameter of the dataset index only                                     |
| Dependency upgrade                 | It changes the closure of every crate that reaches the package, and no other          |
| Dev-dependency                     | Dev-only edges are left out of every closure                                          |
| Workspace version                  | Every workspace package's lock entry carries it, and a closure includes its own crate |
| Toolchain                          | The compiler is in no key                                                             |

Where to read each one:

- Native recipe: `crates/the-ingest/src/engine/recipes.rs`, `native_recipe`.
- Recording recipe: `crates/the-ingest/src/engine/recipes.rs`, `lowering_recipe`.
- Dataset index recipe: `crates/the-ingest/src/engine/publish.rs`, `publish_dataset`.
- `IR_VERSION`: `crates/the-ir/src/layout/mod.rs`, `IR_VERSION`. The reader's refusal is `IrError::Version`
  (`crates/the-ir/src/recording/reader/mod.rs`).
- The `producer!` macro: `crates/the-store/src/producer.rs`, `CARGO_PKG_NAME`.
- Dev-only edges: `crates/the-store/src/lockfile/mod.rs`, `graph`.

The views have a version each:

| Version                 | Keys                 | File                                  |
| ----------------------- | -------------------- | ------------------------------------- |
| `EPOCHS_VERSION`        | `view.epochs`        | `crates/the-view/src/epochs/mod.rs`   |
| `MASKS_VERSION`         | `view.masks`         | `crates/the-view/src/masks/mod.rs`    |
| `NAN_VERSION`           | `view.nan`           | `crates/the-view/src/nan_runs/mod.rs` |
| `NAN_RECORDING_VERSION` | `view.nan_recording` | `crates/the-view/src/nan_runs/mod.rs` |
| `SPLIT_UNITS_VERSION`   | `view.split_units`   | `crates/the-view/src/splits/mod.rs`   |
| `SPLITS_VERSION`        | `view.splits`        | `crates/the-view/src/splits/mod.rs`   |

For the two ZuCo datasets the versions are:

| Version           | Keys                                       | File                                     |
| ----------------- | ------------------------------------------ | ---------------------------------------- |
| `LAYOUT_VERSION`  | the native parse ([L2](../glossary.md#l2)) | `crates/the-data/src/zuco/layout.rs`     |
| `ADAPTER_VERSION` | the lowering of ZuCo 1.0                   | `crates/the-data/src/zuco1/mod.rs`       |
| `ADAPTER_VERSION` | the lowering of ZuCo 2.0                   | `crates/the-data/src/zuco2/mod.rs`       |
| `DIGEST_SPEC`     | the digest that `verify` compares          | `crates/the-data/src/zuco/digest/mod.rs` |
| `CHECK_VERSION`   | the check of THE-IR against L2             | `crates/the-data/src/zuco/check.rs`      |

ZuCo's lowering also takes the hash of its channel table as a parameter. A corrected table lowers every recording
again, whatever the version says (`crates/the-data/src/zuco/adapter/mod.rs`, `lowering_params`).

Three more things to know:

- A test or a tool that uses `Producer::built_in` is keyed on the whole `Cargo.lock`
  (`crates/the-store/src/producer.rs`, `LOCK_HASH`). Any dependency change re-keys it. Code in the workspace uses
  `producer!` instead.
- Each hash starts with its own context string. Changing one changes every hash of that sort: keys (`KEY_CONTEXT`),
  closures (`CLOSURE_CONTEXT` in `crates/the-store/src/lockfile/mod.rs`), output and group hashes (`OUTPUT_CONTEXT`
  and `GROUP_CONTEXT` in `crates/the-store/src/manifest/mod.rs`) and text ids (`CONTENT_CONTEXT` in
  `crates/the-ir/src/text/content/mod.rs`).
- A new toolchain re-keys nothing. If it changes the bytes of an artifact marked `Determinism::Exact`, and a remote
  tier holds the old copy, publishing fails with `StoreError::Nondeterministic`
  (`crates/the-store/src/store/produce.rs`, `commit`).

## Three rules that keep the damage small

The dependency graph is shaped so that an upgrade re-keys as little as it can. Tests in
`crates/the-store/src/lockfile/tests.rs` hold the shape:

| Rule                                                      | What it buys                                                  |
| --------------------------------------------------------- | ------------------------------------------------------------- |
| `the-data` never depends on `the-ingest`                  | An upgrade of the download stack never parses a dataset again |
| `the-view` depends on neither `the-data` nor `the-ingest` | A dependency only the views use never parses a dataset again  |
| Dev-only edges are in no closure                          | A test tool never re-keys data                                |

The tests, in the same order:

- `the_real_ingest_closure_reaches_what_it_links_but_not_its_test_tools`
- `the_real_view_closure_shares_nothing_with_the_adapters_beyond_the_ir_and_the_store`
- `a_dev_only_upgrade_leaves_the_closure_alone_and_a_normal_one_does_not`

This is also why a refactor should leave `Cargo.lock` alone: a changed lock entry re-keys every crate that reaches
it.
