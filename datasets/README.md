# Datasets

[`registry.toml`](registry.toml) lists every dataset thought-embeddings knows. For now it holds two:

| id      | Status      | Tier | Device                        | Paradigm                      | Subjects | Source                             |
| ------- | ----------- | ---- | ----------------------------- | ----------------------------- | -------- | ---------------------------------- |
| `zuco1` | implemented | 1    | 128-ch EGI HydroCel + EyeLink | natural reading (SR, NR, TSR) | 12       | [OSF q3zws](https://osf.io/q3zws/) |
| `zuco2` | implemented | 1    | same rig and lab as ZuCo 1.0  | natural reading (NR, TSR)     | 18       | [OSF 2urht](https://osf.io/2urht/) |

`zuco1` is the reference adapter and regression baseline. `zuco2` adds 18 new subjects for cross-corpus LOSO, and
sentences shared with ZuCo 1.0: text ids are hashes of normalised text, so the 155 identical sentence texts share ids
across corpora (counted on the pinned datasets by the snippet in
[docs/datasets/zuco.md](../docs/datasets/zuco.md#how-the-totals-were-counted); the paper counts 185 overlapping
sentences, not all identical). Its results files are MAT v7.3 (HDF5), read by `the_adapter::mat73` into the same values as ZuCo 1.0's v5 files, so both corpora share one L2
layout, digest, lowering and adapter implementation: the ZuCo results-file family, `the_data::zuco`. Each corpus's
module (`the_data::zuco1`, `the_data::zuco2`) keeps only its identity, card, montage, OSF project, tasks and format
reader.

```sh
the datasets            # implemented, planned and tier-1, with what this store has built
the --json datasets --all
```

## A record

```toml
[[dataset]]
id = "zuco1"                       # names folders (res/data/zuco1), pins and commands
status = "implemented"             # implemented | planned | candidate
tier = 1                           # 1 next · 2 secondary · 3 auxiliary
subjects = 12                      # subjects with usable neural data
capabilities = ["text.sentence", "neural.fixation", "subjects.multi", ...]   # expected once lowered
properties = [1, 2, 4, 5]          # which of the five properties it can test
adapter = "the_data::zuco1"        # only when implemented: the adapter its card names
evidence = ["https://..."]         # what every field was checked against
```

`capabilities` are a plan, not a claim: the IR computes the real list from the data, and `the ingest build` reports
any expected capability the data does not give, so the file cannot drift silently.

## Adding a dataset

```mermaid
flowchart LR
  a["registry.toml<br/>status = planned"] --> b["the-data/src/&lt;id&gt;<br/>impl Adapter"]
  b --> c["the_data::ADAPTERS"]
  c --> d["synthetic fixture test<br/>+ parity check"]
  d --> e["status = implemented"]
```

The adapter supplies only what is specific to the dataset:

| It provides                                 | The engine (`the-ingest`) does, for every dataset |
| ------------------------------------------- | ------------------------------------------------- |
| where the files are published               | parallel, resumable, checksummed download         |
| how files split into units                  | read every byte once, hashing in the same pass    |
| a lossless native parse (if bespoke)        | run units largest first on every core             |
| a lowering to THE-IR, every omission stated | cache every stage in the store                    |
| a card: what the source already did         | index and pin the result                          |

Rules: no dataset code in `the-adapter`, `the-ingest` or `the-ir`; a format reader several datasets share (EDF,
BrainVision, ...) goes in `the-adapter` beside `mat`. Experiments find the new dataset through its capabilities, so
nothing else changes.
