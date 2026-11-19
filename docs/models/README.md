# Models

Three kinds of model meet in a run. Two are trained here, and one is frozen.

| Model | What it does | Trained? | Built in |
| --- | --- | --- | --- |
| The thought encoder | brain windows aligned to words -> one vector per reading | yes | `crates/the-nn/src/encoder/mod.rs` |
| The legacy arm | the Python system's model, ported so its checkpoints load | yes | `crates/the-nn/src/legacy/mod.rs` |
| A text encoder | a sentence -> its target vector, the thing the brain vector is trained towards | no, frozen | `crates/the-text/src/encoder/mod.rs` |

A recipe picks the first two by `model.kind` (`encoder` or `legacy`) and the third by name from the
[model registry](../hub/README.md). Print the parts a recipe can name, with their sizes and defaults:

```sh
the parts show model.encoder
```

```text
model.encoder (version 1)
The thought encoder: a harmonic montage basis, a temporal stack per window, a word stack per reading
needs: montage.positions
  degree                 u32            default 6          The highest degree of the spherical-harmonic basis
  filters                u32            default 32         Spatial filters made from the basis
  temporal               StackConfig    default { width = 64, heads = 8, layers = 2, kernel = 25, stride = 4 } ...
  words                  StackConfig    default { width = 256, heads = 8, layers = 4 } ...
  head                   HeadConfig     default { kind = "plain", hidden = 512 } ...
  dropout                f64            default 0.1        The dropout rate of every site
  max_tokens             u32            default 256        The most tokens a window may have; a longer one is refused and counted
```

## How they fit

```mermaid
flowchart LR
  eeg["EEG windows<br/>one per word"] --> enc["thought encoder<br/>or legacy arm"]
  enc --> v["a reading's vector<br/>width d_e"]
  txt["the reading's sentence"] --> te["text encoder<br/>(frozen)"]
  te --> t["a target vector<br/>width d_e"]
  v --- loss["contrastive loss"]
  t --- loss
```

The encoder's head maps into the text encoder's width `d_e`, so the two vectors share a space. E5 base has
`d_e = 768` (`the models show e5-base-v2` prints its `dim`).

## Rules every model keeps

- **Parameters are f32 masters.** Activations are cast to the compute dtype where they meet a parameter
  ([Precision](../compute/precision.md)).
- **Every random value is a pure function of integers.** Initial weights and dropout masks come from the counter in
  `the-compute`, so no generator state needs saving ([Determinism](../training/determinism.md)).
- **A weight is named by its path.** A parameter's id is a function of its path in the module, so an optimiser state
  follows the weights into any container ([Weights](../weights/README.md)).
- **A closed form per module.** Parameters and multiply-adds are written as formulas and held to the built modules
  and to a plain-Rust oracle ([Cost](cost.md)).

## Pages

| Page | What it covers |
| --- | --- |
| [The encoder](encoder.md) | The thought encoder, stage by stage. |
| [Cost](cost.md) | Parameter counts and FLOPs, and the closed form behind each. |
| [The legacy arm](legacy.md) | The Python-equivalent arm, and how it differs from the encoder. |
| [Text targets](text.md) | The text models and the targets built from them. |
