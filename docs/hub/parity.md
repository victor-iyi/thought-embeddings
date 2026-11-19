# Parity

A fetched text encoder is checked against the reference implementation, PyTorch, before its vectors are trusted. The
check is the [parity gate](../glossary.md#parity-gate). Its record is an artifact, and a run's card can cite it.

The gate is `parity` in `crates/the-text/src/parity/mod.rs`. It runs a BERT-family encoder and refuses an entry that
is not one.

```sh
the models parity NAME --reference FILE.npz
```

## The reference

A script runs the real model in PyTorch and writes an `.npz` (`tools/reference/text_reference.py`). The gate reads it
and runs our encoder on the same texts. The `.npz` holds:

| Array | Holds |
| --- | --- |
| `texts` | the texts |
| `revision` | the model's commit |
| `max_length` | the truncation length |
| `prefix_names`, `prefix_values` | each prefix the ids were made with, and its text |
| `ids_<name>`, `offsets_<name>` | per prefix, every text's ids, special tokens on, truncated |
| `batch_offsets`, `batch_rows` | which texts form each batch |
| `b<i>_ids`, `b<i>_mask` | batch `i` as the reference padded it |
| `b<i>_hidden_f64`, `b<i>_pooled_f64`, `b<i>_hidden_f32`, `b<i>_pooled_f32` | the last hidden state and the pooled vectors, in both dtypes |
| `sdpa_f32` | the largest difference of the f32 hidden states between eager and SDPA attention in the reference itself |

The script never downloads: give it the folder of the files at the pinned commit
(`tools/reference/README.md`). The reference must name the registry's commit and truncation length, or the gate stops
with an error before it measures anything.

## What the gate checks

1. Every file is the one the registry names (its size and SHA-256).
2. The load, in f64 and in f32, is complete: nothing missing, nothing left over but the allowed few, the dtype asked
   for.
3. The token ids of every text, under every prefix the entry names, equal the reference's.
4. Each reference batch, including batches with padding and texts cut at the limit, gives the same hidden states and
   pooled vectors within a tolerance, in f64 and in f32.
5. Four [negative controls](../glossary.md#negative-control) each miss the reference by far more than the tolerance.

### The bounds

`TOLERANCES` in the same file:

| Bound | Value |
| --- | --- |
| largest f64 hidden-state difference | 1e-9 |
| largest f64 pooled difference | 1e-10 |
| largest f32 pooled difference | 1e-5 |
| f32 hidden-state difference | within 10 times the reference's own eager-against-SDPA difference (`sdpa_f32`) |
| each negative control | misses the reference by at least 1000 times the f64 hidden tolerance |

The f32 hidden bound is relative to the reference because PyTorch's two attention kernels disagree with each other in
f32 by some amount. Our encoder may not be asked to agree closer than PyTorch does with itself.

### The negative controls

A control builds the encoder again with one plausible mistake, and the gate requires the mistake to be loud
(`Defect::CONTROLS`, `crates/the-text/src/bert/mod.rs`). A tolerance that passes a defective encoder is a bad
tolerance.

| Control | The mistake |
| --- | --- |
| `tanh_gelu` | the tanh approximation of GELU instead of the exact one |
| `swapped_epsilon` | the other common layer-norm epsilon |
| `inverted_mask` | attention to the padding instead of the real tokens |
| `no_mask` | no attention mask at all |

## The record

The gate records everything it measured in `parity.json`, whether it passed or not: the model and commit, the bounds,
the number of files verified, both load reports, the texts compared, each batch's differences, the reference's SDPA
difference, the controls, and the list of failures. `passed()` is true when that list is empty.

It is a `text.parity` artifact, keyed by the numerics epoch, the model files' keys, the spec and the reference file's
hash. A second call is a hit, and a failed gate is stored too, so a failure is not recomputed.

A text-targets card names the record's key, or `null` when there is none ([Text targets](../models/text.md)).

The registry's `status` says how far an entry has been checked (`candidate`, `pinned`, `verified`). No command changes
it: moving an entry to `verified` is an edit of `models/registry.toml` once a passing record exists
([The registry](registry.md)).

## Why f64

The f64 comparison is what finds a real defect. On the tiny test fixtures f64 runs agree with PyTorch to about 5e-15,
and a real defect is 1e-4 or more, so the bound of 1e-9 leaves room for a deep model's accumulated error and still
catches a defect many thousands of times over (the comment above `TOLERANCES`). The f32 comparison checks the dtype a
run actually uses. Both run on Flex, the device the targets are made on ([Precision](../compute/precision.md)).
