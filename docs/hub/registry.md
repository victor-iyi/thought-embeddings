# The registry

`models/registry.toml` lists every model a recipe may name. It is read once into `ModelEntry` values
(`crates/the-hub/src/source/mod.rs`) by `Registry::load` (`crates/the-hub/src/registry/mod.rs`). A recipe names an
entry by `name`, and nothing else names a model.

## What an entry holds

```toml
[[model]]
name = "e5-base-v2"
status = "pinned"                       # candidate | pinned | verified
role = "text-encoder"
family = "bert"
endpoint = "https://huggingface.co"
repo = "intfloat/e5-base-v2"
revision = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"      # a 40-hex commit, never a branch
license = "mit"
license_class = "permissive"
gated = false
languages = ["en"]
dim = 768
max_length = 512
pooling = { kind = "masked_mean", normalize = true }
prefixes = { query = "query: ", passage = "passage: " }
use_prefix = "query"

  [[model.file]]
  path = "model.safetensors"
  bytes = 437955512
  sha256 = ""                           # written by `the models pin`
```

| Part | Fields | Meaning |
| --- | --- | --- |
| identity | `name`, `status`, `role`, `family` | what a recipe writes; how far the entry has been checked; what it is used for; the architecture |
| source | `endpoint`, `repo`, `revision`, `[[model.file]]` | where the files are: the Hub, `owner/name`, a commit, and each file with its size and SHA-256 |
| card | `license`, `license_class`, `gated`, `languages` | the licence ([Licences](licences.md)), whether the Hub gates the files, the languages covered |
| loader | `dim`, `max_length`, `pooling`, `prefixes`, `use_prefix` | what a loader needs to build the encoder and embed a text |

### The values

| Field | Values |
| --- | --- |
| `status` | `candidate`: named and pinned to a commit, not file by file or against parity; `pinned`: sizes and checksums recorded; `verified`: pinned, and its outputs agree with the reference |
| `role` | `text-encoder`, `static-embedding`, `tokenizer`, `language-model` |
| `family` | `bert`, `xlm-roberta`, `static`; a tokeniser has none |
| `license_class` | `permissive`, `share_alike`, `non_commercial`, `unknown` |
| `pooling.kind` | `masked_mean`, `cls`, `max`; `normalize` scales the result to unit length |
| `use_prefix` | `query` or `passage`: which prefix goes before every text |

## What the registry refuses

A registry that does not read stops everything that names a model. `Registry::load` refuses, with a message that
names the entry:

- another `schema` than the build reads (1);
- an entry with no `license`, or a `revision` that is not a 40-digit commit;
- a name with a character other than letters, digits, `-`, `_` and `.`, or a repository that is not `owner/name`;
- a file listed twice;
- a text encoder with no `pooling`, a `use_prefix` that is neither `query` nor `passage`, or a static embedding whose
  family is not `static`;
- two entries with one name.

A name that is not in the registry is `HubError::Unknown`, which lists the names that exist.

A candidate may have no files and no `dim` or `max_length`: nothing records them until it is pinned. Code never
guesses them.

## The entries today

`the models ls` prints the entries:

```text
model                  status     role             license              size  files
e5-base-v2             pinned     text-encoder     mit             418.3 MiB  6 of 6 missing
multilingual-e5-base   candidate  text-encoder     mit                   0 B  0 of 0 missing
potion-base-8m         pinned     static-embedding mit              29.4 MiB  2 of 2 missing
qwen2.5-0.5b-tokenizer pinned     tokenizer        apache-2.0        6.7 MiB  1 of 1 missing
```

| Entry | Used for |
| --- | --- |
| `e5-base-v2` | a text encoder: 768-wide vectors from sentences, with the `query: ` prefix |
| `multilingual-e5-base` | non-English datasets, later; a candidate until its own parity runs |
| `potion-base-8m` | a static-embedding arm: one table of word-piece vectors, averaged (256-wide) |
| `qwen2.5-0.5b-tokenizer` | a tokeniser alone, for the piece counts of Verdict's signature floors |

The committed registry still has an empty `sha256` for every file. A file with none has no key, so `the models fetch`
refuses it as unpinned until `the models pin NAME --write` has filled the entry in.
`the models show e5-base-v2` prints one entry: its source, its files, its licence and what the store holds.

```text
e5-base-v2 (Pinned, TextEncoder)
repository intfloat/e5-base-v2 at f52bf8ec8c7124536f0efb74aca902b2995e5bcd
endpoint https://huggingface.co
licence mit (permissive)
  model.safetensors             417.6 MiB  missing
  tokenizer.json                694.7 KiB  missing
```

## Where a registry entry is used

- `the models` commands read it ([The model hub](README.md)).
- A recipe's `[text]` part names one: `text.kind = "registry"`, a `model` name and a `level` (`sentence` or `label`)
  ([Parts](../training/parts.md)).
- `the-text` builds an encoder from an entry's files and keys the targets on its spec
  ([Text targets](../models/text.md)).
- A run's card records the entry's name, commit and licence.

## Editing it

Write an entry by hand only to name a new model, with the revision a commit. Let `the models pin NAME --write` fill
the rest: it replaces that entry's table and keeps every other byte of the file, and nothing is written unless the
result still reads as a registry (`write_entry`, `crates/the-hub/src/registry/write.rs`).
