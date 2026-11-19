# Text targets

The thought encoder is trained towards a [text target](../glossary.md#text-target): a unit-length vector for each sentence (or class label) that the
reader read. A frozen text encoder makes those vectors once. This page is about that side: the encoders, and the
artifacts a run reads.

`crates/the-text/src/lib.rs` holds the crate. The models it can run are the entries of the
[registry](../hub/registry.md); a recipe names one.

## Three sorts of text model

| Sort | `role` and `family` in the registry | What runs |
| --- | --- | --- |
| a transformer | `text-encoder`, `bert` or `xlm-roberta` | `BertFamily` (`crates/the-text/src/bert/mod.rs`): BERT, RoBERTa and XLM-R in one module, built from the model's `config.json` |
| a static table | `static-embedding`, `static` | `Static` (`crates/the-text/src/statics/mod.rs`): one `[V, D]` table, a tokeniser, a masked mean |
| a tokeniser alone | `tokenizer` | no vectors; it only counts word pieces |

- **A transformer** differs between the three families only in how position ids are made. Every size, the layer-norm
  epsilon, the pad id and the number of token types are read from the file and never defaulted. A `hidden_act` other
  than exact GELU is refused. Weights are loaded from Hugging Face names, and the load must be complete: every
  parameter found a tensor, every tensor was used (but a short list), and every float has the dtype asked for.
- **A static table** comes from a model2vec repository (one `embeddings` tensor beside a `tokenizer.json`) or from a
  GloVe text file converted once into a `text.static` artifact (`the models add NAME --glove FILE --license ID`). The
  mean is taken on the host in f64, token by token in order, then rounded to f32, so no device reduction can change a
  last bit.
- **A tokeniser** gets its truncation and padding from the registry entry, never from `tokenizer.json`, which holds
  `null` for both. A text is cut from the right at the entry's `max_length`, and a batch pads to its longest row.

A transformer reads texts in batches bucketed by token count. A batch holds at most 4,096 tokens, padding included,
and at most 64 rows (`BATCH_TOKENS`, `BATCH_ROWS` in `crates/the-text/src/encoder/mod.rs`). That keeps one batch's
attention scores near a hundred megabytes in f32 at the longest inputs, while short texts still fill a batch.

An entry's prefix goes in front of every text before it is tokenised: for E5, `use_prefix = "query"`, so each
sentence is `query: ...`.

## From a dataset to a target

```mermaid
flowchart LR
  v["a dataset's view"] --> t["texts<br/>(content id, text)"]
  t --> tok["text.tokens"]
  t --> pc["text.pieces"]
  tok --> tg["text.targets"]
  f["model files<br/>(hub.file)"] --> tg
  f --> pc
  f --> pr["text.parity"]
  tg --> run["a run's bill"]
  pc --> run
```

| Artifact | What it holds | Keyed by |
| --- | --- | --- |
| `text.tokens` | the token ids of each text at one level: `ids.npy`, `tokens/ids.npy`, `tokens/mask.npy` | this crate's closure: exact, and a tokeniser upgrade rebuilds it in milliseconds |
| `text.targets` | one unit-length f32 vector per text: `ids.npy`, `vectors/vectors.npy`, and a `card.json` | the numerics epoch, the model's files, the spec, the level and the **content hash** of `text.tokens` |
| `text.pieces` | how many sub-word pieces each word of each text is, under one tokeniser | the tokeniser file's key and the digest of the texts: exact |
| `text.parity` | a text encoder's gate against its reference ([Parity](../hub/parity.md)) | the numerics epoch, the files, the spec and the reference's hash |

A **level** says which text of a unit is embedded: `sentence` (what a reader read) or `label` (a trial's class
label).

Three choices keep the keys quiet:

- Targets take the content hash of `text.tokens`, not its key. A rebuilt tokeniser that changes no id leaves the
  targets' key alone.
- Targets are keyed by the numerics epoch and never by a closure. They are not bit-reproducible across machines, and
  a patch release of a package under Burn must not discard them.
- Targets are always computed on Flex in f32, whatever device a run trains on. Their key leaves the device out, so
  another backend is refused.

Token ids and piece counts are exact, so a run's bill enters them by content ([Re-keying](../design/rekeying.md)).
Targets are inexact, so the bill enters them by key: two machines that hold different bytes under one key compute
one run key.

The card (`card.json`) records the model's name, its commit, its licence and class, the load report, and the parity
record's key or `null`. A run's own card cites it. A model that has no parity record has `parity: null` there.

The files' layout is written and read in one place, `the_verdict::artifacts::text`, so the producer and every reader
agree ([Units in the verdict](../verdict/units.md)).

## Commands

| Command | What it does |
| --- | --- |
| `the models targets --dataset D --model M [--level L]` | builds, or finds, the text targets of a dataset under a model |
| `the models pieces --dataset D --tokenizer M` | builds, or finds, the piece counts |
| `the models parity M --reference FILE.npz` | runs the parity gate and publishes the record |
| `the models add NAME --from DIR` or `--glove FILE --license ID` | imports a model's files, or converts a GloVe file into a static table |

A second call of any of them is a hit. Nothing here downloads: `the models fetch` is the only command that does
([The model hub](../hub/README.md)).

## What a run sees

A run never links this crate. The hosts hand it a `Provider` (`crates/the-text/src/provider.rs`), which
implements `TextProvider`, the trait `the-verdict` defines. It gives a run:

- `spec(model)`: the keyed spec of a model with no work and no file, enough to compute a run key;
- `resolve(...)`: a `TextHandle` with the targets' key, the group hash of the vectors, their width, the piece counts'
  key, the card and the spec.

`cargo run -p the-text --example tiny_text_targets` does this on a synthetic dataset with the tiny test encoder: the
entry, its files measured and added to a scratch store, then the provider
(`crates/the-text/examples/tiny_text_targets.rs`). `text_targets.py` does it from Python
(`bindings/python/examples/text_targets.py`).
