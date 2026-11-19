# The store

The store keeps every expensive result, so nothing is computed twice. It is the crate `the-store`, and every other
crate saves its work through it.

It makes two promises:

- **Compute once.** A result is named by a hash of what made it. Ask for the same thing again and you get the saved
  copy.
- **Check every read.** A file that no longer matches what was saved is never handed out. The result is made again.

This page covers the main idea: recipes and keys. More pages go deeper:

| Page                                                     | What it covers                                                          |
| -------------------------------------------------------- | ----------------------------------------------------------------------- |
| [get_or_create, hits and misses](get-or-create.md)       | the one call that makes an artifact, what a hit is, a program to try    |
| [The store on disk](layout.md)                           | the folders on disk, checked reads, pins                                |
| [Garbage collection and source files](gc-and-sources.md) | what is removed, and how a dataset's own files are remembered           |
| [Inside the store](internals.md)                         | the steps of `get_or_create`, locks, `apart`, the remote tier           |
| [Writers, readers and constants](writers.md)             | the writers that hash as they write, reading files back, sizes          |

The commands (`the store status`, `ls`, `verify`, `pin`, `gc`, `push`) are in
[Data and the store](../guide/data-and-store.md).

- [The words](#the-words)
- [The key](#the-key)
- [Closures, output and group hashes](#closures-output-and-group-hashes)

## The words

Five words carry the whole page. Each links to the [glossary](../glossary.md).

| Word                                | In one line                                                         | Type in `the_store` |
| ----------------------------------- | ------------------------------------------------------------------- | ------------------- |
| [artifact](../glossary.md#artifact) | a finished folder of files that the store keeps                     | `Artifact`          |
| [recipe](../glossary.md#recipe)     | everything that decides an artifact: kind, inputs, parameters, code | `Recipe`            |
| [producer](../glossary.md#producer) | the name, version and dependencies of the code that makes it        | `Producer`          |
| [key](../glossary.md#key)           | the hash of a recipe; the artifact's name in the store              | `Key`               |
| [manifest](../glossary.md#manifest) | `manifest.json`: the recipe and the hash of every file              | `Manifest`          |

They fit together like this:

```mermaid
flowchart LR
  producer["producer<br/>name, version, closure"] -->|"is part of"| recipe["recipe<br/>kind, inputs, parameters"]
  recipe -->|"hashed"| key["key<br/>64 hex characters"]
  key -->|"names"| artifact["artifact<br/>objects/&lt;shard&gt;/&lt;key&gt;/"]
  artifact -->|"holds"| files["its files"]
  artifact -->|"holds"| manifest["manifest.json"]
```

A recipe has four parts (`crates/the-store/src/key/mod.rs`, `Recipe`):

| Part       | What it is                                                                               | Example                           |
| ---------- | ---------------------------------------------------------------------------------------- | --------------------------------- |
| `kind`     | what the artifact is, as a dotted name ([kind](../glossary.md#kind))                     | `ir.recording`                    |
| `inputs`   | the keys of what it is computed from, in order ([input](../glossary.md#input))           | the key of a parsed file          |
| `params`   | every setting that changes the output                                                    | `{"window": 350, "step": 50}`     |
| `producer` | the code: a name, its version, and its [closure](../glossary.md#closure) of dependencies | `the-view/epochs` and its version |

Change any part and the key changes. The store then treats it as a new computation.

## The key

`Recipe::key` turns a recipe into a key (`crates/the-store/src/key/mod.rs`, `Recipe::key`). It writes the parts as
bytes, one after another, and hashes them with [BLAKE3](../glossary.md#blake3).

![How a recipe becomes a key: the kind, the producer's name, version and closure, the parameters as canonical JSON, then
the input count and each input are written as length-prefixed fields; BLAKE3 in derive-key mode hashes those bytes into
a 32-byte key, whose first two hex digits name its folder under objects](../img/core-key-fields.svg)

How to read the figure:

- Each field starts with its own length, as 8 bytes. So two different recipes can never give the same bytes.
- The fields come in a fixed order: kind, producer name, producer version, producer closure, parameters, the number
  of inputs, then each input.
- The order of the inputs is part of the key. Swap two inputs and the key changes.
- The hash is BLAKE3 in derive-key mode with a fixed line of text mixed in (`KEY_CONTEXT`, in the same file). That
  text is a [context](../glossary.md#context): it keeps a key apart from every other kind of hash.
- The example in the figure is the recipe of the test `the_key_encoding_is_stable`
  (`crates/the-store/src/key/tests.rs`). The test pins its key, so the encoding cannot change by accident.

### Parameters are written one fixed way

Two people can write the same parameters differently. The key must not care. So before hashing, the parameters are
put in one fixed form, the [canonical parameters](../glossary.md#canonical-parameters)
(`crates/the-store/src/key/mod.rs`, `canonical`):

| Value                                     | Written as                                                    |
| ----------------------------------------- | ------------------------------------------------------------- |
| object                                    | field names sorted by their bytes, no spaces: `{"a":1,"b":2}` |
| whole number                              | its digits                                                    |
| float equal to a whole number, below 2^53 | that whole number: `350.0` becomes `350`                      |
| any other float                           | the shortest form that reads back the same: `0.001`, `1e300`  |
| text                                      | JSON text, with escapes                                       |
| NaN or infinity                           | refused: `Recipe::params` returns `StoreError::Params`        |

The limit 2^53 is `EXACT_F64` in the same file. This block is compiled and run with the tests:

```rust
use the_store::{Key, Producer, Recipe};

fn main() -> Result<(), the_store::StoreError> {
  let recording = Key::from_bytes([1; 32]);
  let producer = || Producer::built_in("doc/views", "1");

  let one = Recipe::new("demo.epochs", producer())
    .input(recording)
    .params(&serde_json::json!({ "window": 350, "step": 50 }))?;

  // The same parameters in another order, with 350 written as a float.
  let two = Recipe::new("demo.epochs", producer())
    .input(recording)
    .params(&serde_json::json!({ "step": 50, "window": 350.0 }))?;

  assert_eq!(one.key(), two.key());

  // A different setting is a different computation.
  let wider = one.clone().params(&serde_json::json!({ "window": 500, "step": 50 }))?;

  assert_ne!(one.key(), wider.key());

  Ok(())
}
```

## Closures, output and group hashes

Three more hashes sit beside the key. Each has its own context text, so none can be mistaken for another.

| Hash                                      | What it covers                                                             | Made by                                                        |
| ----------------------------------------- | -------------------------------------------------------------------------- | -------------------------------------------------------------- |
| [closure](../glossary.md#closure)         | every package a crate can link: name, version, source and checksum of each | `crates/the-store/src/lockfile/mod.rs`, `closures`             |
| [output hash](../glossary.md#output-hash) | the artifact's file list: each file's path, size and BLAKE3, in path order | `crates/the-store/src/manifest/mod.rs`, `output_hash`          |
| [group hash](../glossary.md#group)        | a path prefix, then the same as the output hash for the files under it     | `crates/the-store/src/manifest/mod.rs`, `Manifest::group_hash` |

**Closure: which code made it.** The build script reads `Cargo.lock` and works out one closure per workspace crate
(`crates/the-store/build.rs`, `main`). The macro `producer!("name", version)` takes the closure of the crate it is
written in (`crates/the-store/src/producer.rs`, `producer`). So when a dependency is upgraded, only the crates that
use it get new keys.

A closure hashes package versions, not source code. When you change what a producer writes, raise its version: that
is what gives its artifacts new keys.

`Producer::built_in` is for tools and tests. Its closure is [`LOCK_HASH`](../glossary.md#lock-hash), the hash of the
whole `Cargo.lock`, so any dependency change anywhere changes its keys.

**Output hash: which bytes came out.** The key names the recipe that went in. The output hash names the bytes that
came out. The manifest records both.

**Group hash: part of an artifact.** A [group](../glossary.md#group) is the files of an artifact under one path prefix,
such as `samples/`. A recipe that reads only one group can take that group's hash as its input, in place of the
artifact's key. Then the artifact can be made again, and as long as those files hold the same bytes, nothing after
it gets a new key. This is [early cutoff](../glossary.md#early-cutoff).

- Name a folder with its trailing `/`. The match is a plain text prefix, so `index` also matches `index2.bin`.
- The ingest engine does this: a recording is lowered from the group hashes of its native artifact
  (`crates/the-ingest/src/engine/recipes.rs`, `lowering_inputs`).
- Garbage collection cannot follow a group hash back to its artifact. Pin that artifact too
  ([pins](layout.md#pins)).
- `cargo run -p the-store --example early_cutoff` shows it end to end.

What gives what a new key, change by change, is in [Re-keying](../design/rekeying.md).
