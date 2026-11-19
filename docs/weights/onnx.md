# ONNX

The thought encoder exports to an ONNX graph. The graph is for inference elsewhere: a viewer, onnxruntime, another
language. It is written, never read back as a trainable module.

`export` is in `crates/the-nn/src/onnx/mod.rs`; the builder and the checker are in `crates/the-formats/src/onnx/`.

## What is exported

The whole encoder, with the fit and the training montage baked in: the fit, the montage projection, the stem, both
rotary stacks, both pools, the gather into readings and the head.

| | |
| --- | --- |
| opset | 20 (`OPSET`) |
| IR version | 9 (`IR_VERSION`) |
| weights | initialisers, named by their paths in the model |
| dropout | absent |
| metadata | a card (`the.card`), the same content as `export.json` beside the file |
| written by | `the weights export RUN --format onnx --out PATH` |

Only `kind = "encoder"` is exported. The legacy arm is refused before anything is written
([The legacy arm](../models/legacy.md)). A model with a montage other than the one its basis was made from is refused
too.

## The call

The graph takes **one tile per call; the caller pads**.

| Input | Shape | Type | Holds |
| --- | --- | --- | --- |
| `windows` | `[N, T, C]` | f32 | raw samples, the fit not applied |
| `window_lengths` | `[N]` | i64 | each window's valid rows after the stem's lead |
| `window_class` | `[N]` | i64 | each window's row of the fit's classes |
| `place` | `[B, L]` | i64 | the window each word slot takes, or `N` for an empty slot |
| `word_mask` | `[B, L]` | bool | the slots that hold a word, packed from slot 0 |

The output is `embeddings [B, d_e]`: not normalised.

Four axes are dynamic: windows `N`, samples per window `T`, readings `B` and word slots `L` (`AXES`). `C` is the
training montage's channel count and is fixed. The card names the channels of the `C` axis in order, with their
positions, the harmonic degree and the digest of the basis, so a user knows what each column is.

A window longer than the encoder's `max_tokens` is not refused by the graph. The caller refuses it, as the feed does
([Shapes](../compute/shapes.md)).

## The operators

The checker accepts a fixed set of 27 operators of the default domain (`OPERATORS`,
`crates/the-formats/src/onnx/mod.rs`). The export uses 24 of them:

```text
Add Cast Concat Conv Cos Div Gather Gelu LayerNormalization Less MatMul Mul Range ReduceSum
Reshape Shape Sin Softmax Split Squeeze Sub Transpose Unsqueeze Where
```

`Identity`, `Neg` and `Sqrt` are allowed but unused. The test of the small encoder counts 190 nodes and 75
initialisers.

The protobuf is written by hand, fields in tag order, so the bytes equal those of a generated encoder. A schema
compiler is not a dependency.

## Three checks

| Check | What it holds | Runs |
| --- | --- | --- |
| `the_formats::onnx::check` | every value is defined once and before it is read, every operator is known, every shape is inferred through the graph with named dynamic axes, and the output's declared shape agrees | when the file is written, and in every CI run |
| `tract` against the Flex forward | the numbers: the graph, run in `tract-onnx`, against the model's own forward on Flex | the `onnx-run` test |
| `onnx.checker` and onnxruntime | an independent reader accepts the file and gives the same numbers | by hand with the `formats` group of `tools/reference`; not a required test |

`tract-onnx` is a test-only dependency behind the `onnx-run` feature of `the-nn`. It never ships.

## What the second check printed

```sh
cargo test -p the-nn --features onnx-run --test onnx -- --nocapture
```

```text
tile of 4 windows x 145 samples, 2 readings x 2 slots: largest |tract - flex| = 8.940696716308594e-7, values up to 0.6530117988586426
tile of 5 windows x 341 samples, 3 readings x 3 slots: largest |tract - flex| = 1.2814998626708984e-6, values up to 0.7650388479232788
default encoder, z-score fit: largest |tract - flex| = 1.2814998626708984e-6, values up to 0.7650388479232788
tile of 4 windows x 145 samples, 2 readings x 2 slots: largest |tract - flex| = 9.834766387939453e-7, values up to 0.39200323820114136
tile of 5 windows x 341 samples, 3 readings x 3 slots: largest |tract - flex| = 4.3213367462158203e-7, values up to 0.5241597890853882
small encoder, Euclidean alignment: largest |tract - flex| = 9.834766387939453e-7, values up to 0.5241597890853882
```

One `tract` plan ran two tiles of different shapes, a padding window and padding words included. The largest
difference from the Flex forward is of the order of 1e-6 against values up to 0.77, for the default encoder (105
channels, z-score fit) and for a small one (Euclidean alignment). The test holds it below 1e-5 absolute
(`tract_computes_what_the_flex_forward_does_on_two_tile_shapes_through_one_plan`). So the whole graph is checked against the
model, not one block of it.

## Limits

- Inference only. No training graph, and no way back into a trainable module.
- The fit and the training montage are baked in. To change either, export again.
- One tile per call. Padding is the caller's job.
- The encoder only.

## Not built: reading an ONNX graph as a model

`burn-onnx` can generate Burn code from a graph, at build time. It adds many build crates and slow builds, and its
generated code embeds an absolute path. It is the route for a frozen language model in a later phase, behind a
feature. `the weights inspect FILE.onnx` is all the reading there is today: the graph's inputs, outputs, operators and
metadata.
