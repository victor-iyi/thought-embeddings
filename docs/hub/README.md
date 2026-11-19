# The model hub

A model enters this system as a **pinned** set of files from the Hugging Face Hub. Nothing names a model but the
[registry](registry.md): code holds types and loaders, never a repository id. A recipe names an entry.

`crates/the-hub/src/lib.rs` holds the crate.

![Pin, fetch, verify: the registry names a commit and each file's checksum; a fetch downloads only what the store lacks; a file's key is made from the registry alone](../img/hub-pin-fetch.svg)

## Three commands, three jobs

| Command | Network? | Does |
| --- | --- | --- |
| `the models pin NAME` | yes, a few small requests | resolves a revision to a commit and writes down each file's size and SHA-256 |
| `the models fetch NAME...` | yes: the only command that downloads weights | downloads the files the store lacks, checked as the bytes arrive |
| `the models verify NAME` | no | hashes the stored files again and compares them with the registry |

`the models add NAME --from DIR` imports the same files from a folder under the same keys. `the models ls` and
`the models show NAME` say what the registry holds and what the store has. Neither asks the network.

```sh
the models ls
```

```text
model                  status     role             license              size  files
e5-base-v2             pinned     text-encoder     mit             418.3 MiB  6 of 6 missing
multilingual-e5-base   candidate  text-encoder     mit                   0 B  0 of 0 missing
potion-base-8m         pinned     static-embedding mit              29.4 MiB  2 of 2 missing
qwen2.5-0.5b-tokenizer pinned     tokenizer        apache-2.0        6.7 MiB  1 of 1 missing
```

This is the output on a store with no model files in it. "Missing" counts files the store lacks.

## What a pin does

`the_hub::pin` (`crates/the-hub/src/api/pin.rs`) asks the Hub four things and no more:

1. Which commit a revision is, with the repository's card data (licence, languages, whether it is gated).
2. Which files that commit holds, each with its size and, for a file the Hub keeps outside git, its SHA-256.
3. The bytes of each small file that has no recorded SHA-256. They are hashed here and the entry says
   `pinned_by = "first-use"`.
4. With a shape check, the header of each `.safetensors` file, read from a byte range, so no weights are downloaded to
   learn that a tensor is missing.

Every call that moves bytes names a commit, never a branch. A pin writes nothing to the registry or the store: it
prints the entry. `--write` replaces that entry's table in `models/registry.toml` through `write_entry`
(`crates/the-hub/src/registry/write.rs`): staged, checked to still read as a registry, then renamed over the file.

## What a fetch does

`the_hub::fetch` (`crates/the-hub/src/fetch/download.rs`):

- It asks `resolve/<commit>/<path>` for each file the store lacks, ranged and resumable.
- It checks each file against the registry's size and SHA-256 as the bytes arrive. A file that fails publishes
  nothing.
- A partial download waits in the store's `downloads` [local area](../store/local-areas.md) and moves into the
  artifact by rename once its checksum matches. An interrupted fetch resumes there.
- A file the store already holds is not requested, and only the files an entry lists are fetched.
- A token, if one is needed, comes from `THE_HF_TOKEN` and the endpoint from `THE_HF_ENDPOINT`, both read with
  `the_store::env_var`. The token is sent as one header and is never logged or written into an artifact.

Nothing downloads by itself. A run that finds a model's files missing stops, and the owner calls `fetch`.

## A file's key is made from the registry alone

A `hub.file` artifact's key is made of the endpoint's host, the repository, the commit, the path, the size and the
SHA-256, under a fixed producer (`file_recipe`, `crates/the-hub/src/source/key.rs`). No network is needed to compute
it, so `the models ls` can say what the store holds offline. A file fetched from the Hub and one added from a folder
get the same key.

`the models verify` reads each stored file once and checks it twice: the store re-hashes it against its own manifest,
and the same bytes give a SHA-256 that is compared with the registry's. A file the store finds corrupt is moved aside
(`quarantine/`), so the next fetch makes it again.

An entry whose files have no SHA-256 yet (a candidate, or a pin not yet written) has no key, so `fetch` refuses it
with `Unpinned`.

## A loader never meets half a model

`Snapshot::open` opens the artifacts of an entry's files, and only when every file is in the store. Weights are read in
place from the artifact; nothing is copied. A loader that is asked for a model with files missing gets `NotFetched`,
naming the fetch command and the size.

## Pages

| Page | What it covers |
| --- | --- |
| [The registry](registry.md) | The entries of `models/registry.toml`. |
| [Licences](licences.md) | The licence each model carries, and the list they are checked against. |
| [Parity](parity.md) | How a fetched model is checked against its reference outputs. |
