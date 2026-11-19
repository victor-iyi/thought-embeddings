# get_or_create, hits and misses

How the [store](README.md) hands out an artifact: the one call that makes it, what counts as a hit and what as a
miss, and a short program to try. Read [The store](README.md) first: it explains recipes, keys and closures.

- [get_or_create](#get_or_create)
- [Hits and misses](#hits-and-misses)
- [Try it](#try-it)

## get_or_create

`Store::get_or_create` is the usual way to get an artifact (`crates/the-store/src/store/produce.rs`,
`Store::get_or_create`). You give it three things:

- the recipe;
- a [determinism](../glossary.md#determinism): does the code give the same bytes on every run?
- a function, `produce`, that writes the files into an empty folder.

The store runs `produce` only when it has to:

```mermaid
flowchart TD
  ask["get_or_create(recipe, determinism, produce)"] --> local{"a checked copy<br/>in the local store?"}
  local -- yes --> hit["Hit"]
  local -- no --> lock["take the key's lock,<br/>then look again"]
  lock --> again{"there now?"}
  again -- yes --> hit
  again -- no --> remote{"does a remote tier<br/>hold the key?"}
  remote -- "yes, and the copy passes its check" --> fetched["Fetched"]
  remote -- "no, or the copy is bad" --> run["run produce in tmp/"]
  run --> publish["hash the files, write manifest.json,<br/>flush to disk, rename into objects/"]
  publish --> created["Created"]
```

What the steps mean:

- **The lock.** Only one producer of a key runs at a time on a machine. A second caller waits, then finds the first
  one's result ([per-key lock](../glossary.md#per-key-lock)).
- **`produce` writes in private.** Its folder is under `tmp/` ([staging](../glossary.md#staging)). No reader looks
  there.
- **One rename publishes it.** The store hashes the files, writes the manifest last, flushes everything to disk and
  renames the folder into `objects/`. An artifact is either absent or complete ([publish](../glossary.md#publish)).
- **A failed producer leaves nothing.** If `produce` returns an error, the staging folder is removed and nothing is
  published. The next call starts again.
- **The remote tier is optional.** With none attached, the two remote steps are skipped. See
  [the remote tier](internals.md#the-remote-tier).

There are two variants, for special producers:

| Call                             | Use it when                                                                                |
| -------------------------------- | ------------------------------------------------------------------------------------------ |
| `Store::get_or_create_prehashed` | the producer hashed its files as it wrote them ([prehashed](../glossary.md#prehashed))     |
| `Store::create_keyed_after`      | the recipe is only known once the work is done ([keyed after](../glossary.md#keyed-after)) |

Both are in `crates/the-store/src/store/produce.rs`. The step-by-step sequence, with locks and syncs, is in
[Inside the store](internals.md#get_or_create-step-by-step).

`Store::get` only reads. It returns the artifact if the local store or the remote tier has it, and never runs a
producer (`crates/the-store/src/store/mod.rs`, `Store::get`).

## Hits and misses

Every call says how it got the artifact. That is its [outcome](../glossary.md#outcome)
(`crates/the-store/src/store/artifact.rs`, `Outcome`):

| Outcome   | What happened                                                                  | Did `produce` run? |
| --------- | ------------------------------------------------------------------------------ | ------------------ |
| `Hit`     | the local store already had it                                                 | no                 |
| `Fetched` | it was copied from the remote tier and checked                                 | no                 |
| `Created` | it was made now                                                                | yes                |
| `Raced`   | it was made now, but another copy was published first; that other copy is kept | yes                |

A [hit](../glossary.md#hit) is the common case. Run a build twice on unchanged files and the second run is all hits.

`Raced` is rare. It happens in two cases:

- `create_keyed_after` found the key already in the store. Its work always runs, because the key is not known
  before.
- Another store that shares the folder, but not its locks, published the same key first.

**Determinism** says what a second, different output for one key means
(`crates/the-store/src/manifest/mod.rs`, `Determinism`):

| Value    | Promise                         | A different output turns up           |
| -------- | ------------------------------- | ------------------------------------- |
| `Exact`  | same recipe, same bytes         | error: `StoreError::Nondeterministic` |
| `Recipe` | bytes may differ (GPU training) | the first one published is kept       |

With `Exact`, the store compares the output hash of the new copy with the remote tier's copy before it installs
anything, so a disagreement is never served later as a hit (`crates/the-store/src/store/produce.rs`, `commit`).

**Every hit is checked.** A hit is not just "the folder exists". The store checks the artifact against its manifest
first. A copy that fails is moved to quarantine, and the call goes on as a miss. See
[checked reads](layout.md#checked-reads).

## Try it

Produce once, then hit. This block is compiled and run with the tests:

```rust
use the_store::{Determinism, Outcome, Producer, Recipe, Store};

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let recipe = Recipe::new("demo.greeting", Producer::built_in("doc-example", "1"))
    .params(&serde_json::json!({ "n": 3 }))?;

  let (artifact, outcome) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    std::fs::write(dir.join("greeting.txt"), "hello")?;
    Ok(())
  })?;

  assert_eq!(outcome, Outcome::Created);
  assert_eq!(std::fs::read_to_string(artifact.path("greeting.txt")?)?, "hello");

  // The same recipe again: the producer does not run.
  let (_, outcome) = store.get_or_create(&recipe, Determinism::Exact, |_| Err("not run on a hit".into()))?;

  assert_eq!(outcome, Outcome::Hit);

  Ok(())
}
```

The crate has three small programs that check what they print:

| Command                                         | What it shows                                                           |
| ----------------------------------------------- | ----------------------------------------------------------------------- |
| `cargo run -p the-store --example walkthrough`  | the whole life of an artifact: make, hit, tamper, recover, pin, collect |
| `cargo run -p the-store --example resume`       | a build stopped half way, then run again                                |
| `cargo run -p the-store --example early_cutoff` | a recipe keyed on a group hash                                          |

The store's speed is measured by the `store` suite of the benchmarks: `cargo bench -p the-bench --bench store`. See
[Performance](../design/performance.md).

From Python, `the.Store()` opens the same default store ([The store from Python](python.md)). The areas of a store
that stay on this machine are in [Local areas](local-areas.md).
