# tools/reference

PyTorch-side references for the native text encoders of `crates/the-text`. Each script runs in this tool's own
environment, never in the package's, and nothing here is imported by the package or run by a required CI job.

| File | What it does |
| --- | --- |
| `tiny_text.py` | Makes the tiny fixtures of `crates/the-text/tests/fixtures`: two small tokenisers, a tiny BERT and a tiny XLM-R with random weights, a static table, a GloVe-style file, and their PyTorch outputs |
| `text_reference.py` | Writes the `.npz` a real model's parity gate reads (`the models parity NAME --reference FILE.npz`) |
| `legacy_zte.py` | Makes the tiny zte checkpoints of `crates/the-nn/tests/fixtures/legacy` with zte's own modules: plain, with torch.compile's key prefix, and the reference outputs |
| `texts.txt` | Texts every parity reference covers: short, long (cut at 512 tokens), accented, emoji, other scripts |

## Set up

Nothing is installed by default. Pick the group a script needs:

```sh
cd tools/reference
uv sync --group text      # torch, transformers: both scripts
uv sync --group formats   # torch, onnx, onnxruntime
```

## The tiny fixtures

```sh
uv run python tiny_text.py --out ../../crates/the-text/tests/fixtures
```

Tokeniser training gives other vocabularies from one run to the next, so a new run writes other fixtures. The
committed ones are one run's. `bert/entry.toml` is written by hand and is not touched. The script prints how far
eager and SDPA attention disagree on the first batch in f32: PyTorch's own noise, which bounds the f32 comparison.

## A parity reference

Download the model's files at the commit the registry pins into a folder first; the script reads that folder and
never downloads. Give it `texts.txt` and a file of every distinct sentence of the dataset, one per line:

```sh
uv run python text_reference.py --model PATH/TO/e5-base-v2 --revision COMMIT \
    --texts texts.txt --texts sentences.txt --out e5-base-v2.npz
```

The reference holds each text's token ids under both prefixes, and a few batches of mixed lengths with their last
hidden state and pooled vectors in f64 and f32. One batch is a single text, so it has no padding; another holds the
longest text, cut at the maximum length, and the shortest. A mask bug shows only on a padded batch.

The gate then compares the Rust encoder with it, runs the four negative controls, and records every difference in
a `text.parity` artifact.

## The legacy fixtures

```sh
uv run --group legacy python legacy_zte.py --zte PATH/TO/zte/src --out ../../crates/the-nn/tests/fixtures/legacy
```
