# Datasets

[`registry.toml`](registry.toml) lists every [dataset](../docs/glossary.md#dataset) thought-embeddings knows. For now
it holds two:

| id      | Status      | Tier | Device                        | Paradigm                      | Subjects | Source                             |
| ------- | ----------- | ---- | ----------------------------- | ----------------------------- | -------- | ---------------------------------- |
| `zuco1` | implemented | 1    | 128-ch EGI HydroCel + EyeLink | natural reading (SR, NR, TSR) | 12       | [OSF q3zws](https://osf.io/q3zws/) |
| `zuco2` | implemented | 1    | same rig and lab as ZuCo 1.0  | natural reading (NR, TSR)     | 18       | [OSF 2urht](https://osf.io/2urht/) |

What to know about the two:

- **`zuco1` is the reference.** Its adapter was written first, and other work is checked against it.
- **`zuco2` adds 18 new subjects.** That allows training on one corpus and testing on the other.
- **Some sentences are in both.** A text's id is a hash of its normalised text, so the same sentence has the same id
  in both datasets. 155 sentence texts are shared this way. The number is in `registry.toml`, in the `adapter_notes`
  of `zuco2`. The commands that count it are in
  [ZuCo](../docs/datasets/zuco/README.md#how-the-totals-were-counted). The paper counts 185 overlapping
  sentences; not all of them are the same text.
- **The two share almost all their code.** ZuCo 2.0's files are MAT v7.3 and ZuCo 1.0's are MAT v5, but both readers
  give the same values. So both datasets use one native layout ([L2](../docs/glossary.md#l2)), one digest and one
  lowering: the module `the_data::zuco`. The modules `the_data::zuco1` and `the_data::zuco2` keep only what differs:
  the name, the card, the montage, the OSF project, the tasks and the file reader.

```sh
the datasets                # implemented, planned and tier-1 datasets, and what this store has built
the datasets --tier 2       # one tier only
the --json datasets --all   # every record, as JSON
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

`capabilities` is a plan, not a claim. THE-IR works out the real list from the data. If the data lacks a
[capability](../docs/glossary.md#capability) the record expects, `the ingest build` prints a warning. So this file
cannot drift from the data without anyone noticing.

## Adding a dataset

```mermaid
flowchart LR
  a["registry.toml<br/>status = planned"] --> b["the-data/src/&lt;id&gt;<br/>impl Adapter"]
  b --> c["the_data::ADAPTERS"]
  c --> d["synthetic fixture test<br/>+ parity check"]
  d --> e["status = implemented"]
```

An [adapter](../docs/glossary.md#adapter) supplies only what is special about its dataset. The engine does the rest,
the same way for every dataset:

| The adapter provides                              | The engine (`the-ingest`) does                 |
| ------------------------------------------------- | ---------------------------------------------- |
| where the files are published                     | parallel, resumable, checksummed download      |
| how files split into units                        | read every byte once, hashing in the same pass |
| a lossless native parse (if the format needs one) | run units largest first on every core          |
| a lowering to THE-IR, every omission stated       | keep every stage in the store                  |
| a card: what the source already did               | index and pin the result                       |

Two rules:

- No dataset code goes in `the-adapter`, `the-ingest`, `the-ir` or `the-view`.
- A file-format reader that several datasets can share (EDF, BrainVision, ...) goes in `the-adapter`, beside `mat`.

Experiments find a new dataset through its capabilities, so nothing else has to change. The steps are in
[Adding a dataset](../docs/datasets/adding-a-dataset.md).
