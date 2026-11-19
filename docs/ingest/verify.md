# Verify: checking a parse

`verify` is the third call of the [ingest engine](README.md). It runs after a build. The command is
`the ingest verify --dataset <id>` ([Data and the store](../guide/data-and-store.md)).

## Why

A native parse is our own reader of a hard format. `verify` checks it against an
[independent reader](../glossary.md#independent-reader) of the same files. This is the [parity](../glossary.md#parity)
check.

## The flow

For a unit named `<stem>.<ext>`, the [reference digest](../glossary.md#reference-digest) is `<stem>.json` in the
reference folder (`res/parity/<id>` by default).

```mermaid
flowchart TD
  pinned["read the pinned source index"] --> refs{"reference folder usable?"}
  refs -- no --> err["error: nothing is done"]
  refs -- yes --> unit["each unit, largest first"]
  unit --> has{"has a reference?"}
  has -- no --> keep["keep the status it had"]
  has -- yes --> digest["digest the native artifact (once, cached)"]
  digest --> compare["compare with the reference (cached)"]
  compare --> status["pass or fail"]
  keep --> source["publish the source index again"]
  status --> source
  source --> same{"pinned dataset index built from these units?"}
  same -- yes --> restate["publish it again with the new verdict"]
  same -- no --> warn["warn: build again"]
  restate --> pins["pin"]
  warn --> pins
```

## What to know

The code is `verify` and `check_unit` in `crates/the-ingest/src/engine/verify.rs`.

- A folder is refused before any work if it is missing, holds no reference for any unit, or holds a reference made
  from another source file (`check_references` in `crates/the-ingest/src/engine/references.rs`).
- A [digest](../glossary.md#digest) is computed here, never by `build`. A dataset nobody checks never pays for it.
- The digest and the comparison are store artifacts. A second `verify` opens no native artifact and reads no unchanged
  reference.
- The dataset is [verified](../glossary.md#verified) only when every unit passed.
- The dataset index is written again from its own files, and no recording is opened for it. This holds only for an
  index the current index producer wrote. `publish_dataset` (`crates/the-ingest/src/engine/publish.rs`) proves that
  by forming the index's recipe again and comparing its key with the key the pinned index is stored under. Any
  other index (an older producer version wrote it, or someone pinned their own) is built again from the recordings.
- So a check does not look at the recordings. A recording that is lost or damaged is not noticed by `verify`.
  `the store verify` checks them.
- A check is refused when a unit failed, or when a unit has no reference and the caller did not allow that
  (`--allow-missing`, or `allow_missing=True` in Python). The comparisons that ran are recorded either way.
- That rule is written once, as `VerifySummary::require` in `crates/the-ingest/src/engine/verify.rs`. The command
  line calls it in `crates/the-cli/src/ingest/verify.rs` (`verify`) and adds a hint about `--allow-missing`. Python
  calls it in `bindings/python/src/ingest/engine.rs` (`verify`). So both refuse the same checks with the same
  message.
- A cancelled verify pins nothing.
- If the pinned dataset index is gone, or another IR version wrote it, `verify` fails. The source index is pinned
  first all the same, with the parity it found, so the next `build` carries that parity. Only the dataset's pin is
  left alone.

## The gate

Later phases read a source only through `verified_source` (`crates/the-ingest/src/index/mod.rs`). It refuses a
source that is not verified.

The same gate exists in Python as `SourceIndex.require_verified()`. Both call one Rust function, `require_verified`,
so they cannot disagree.

## What is stored

| Kind            | Holds                         | Keyed by                                        |
| --------------- | ----------------------------- | ----------------------------------------------- |
| `ingest.digest` | `digest.json`                 | the native artifact and the parity producer     |
| `ingest.parity` | `parity.json`: the comparison | the digest and the BLAKE3 of the reference file |

So a new reference file is compared again, and an unchanged one is not even read. The two recipes are `digest_recipe`
in `crates/the-ingest/src/engine/recipes.rs` and the one built in `check_unit`.

To add a parity check to an adapter, see [The adapter contract](../datasets/adapter-contract.md).
