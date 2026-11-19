# Parts

A [part](../glossary.md#training-part) is one kind in one [slot](../glossary.md#slot-recipe) of a recipe: a typed
table with defaults, a version and the dataset capabilities it needs. The one listing every reader uses is
`PARTS` in `crates/the-train/src/parts/mod.rs`. The command line, Python and the dashboard's Library page read it.

On this page:

- [The parts built today](#the-parts-built-today)
- [Reserved parts](#reserved-parts)
- [Swapping a part](#swapping-a-part)
- [Versions](#versions)

## The parts built today

`the parts ls` prints this table (`the parts ls --json` prints it as data; `the parts show SLOT.KIND` prints one
part's fields with their defaults):

| Slot | Kind | Version | Needs from the dataset | What it does |
| ---- | ---- | ------- | ---------------------- | ------------ |
| `eval` | `verdict` | 1 | nothing | Held-out galleries, floors and probes, in Verdict's own vocabulary |
| `fit` | `euclidean` | 1 | nothing | Euclidean alignment per subject; only under the enrollment protocol |
| `fit` | `none` | 1 | nothing | No fitted transform |
| `fit` | `zscore` | 1 | nothing | Per channel z-score, fitted on the training role only |
| `loss` | `info_nce` | 1 | `text.sentence\|text.label` | Symmetric multi-positive InfoNCE with per-anchor length bands |
| `model` | `encoder` | 1 | `montage.positions` | The thought encoder: a harmonic montage basis, a temporal stack per window, a word stack per reading |
| `model` | `legacy` | 1 | `montage.positions` | The Python architecture: fixed channels and one fixed window per word slot |
| `optim` | `adamw` | 1 | nothing | AdamW with global-norm clipping and accumulation |
| `program` | `contrastive` | 1 | `subjects.multi`, `stimuli.shared` | Contrastive training of the thought encoder against frozen text vectors |
| `sampler` | `length_bands` | 1 | nothing | Batches of one task and a narrow run of lengths |
| `sampler` | `uniform` | 1 | nothing | Batches of one task, drawn without regard to length |
| `schedule` | `constant` | 1 | nothing | The peak learning rate throughout |
| `schedule` | `warmup_cosine` | 1 | nothing | A linear warm-up, then a cosine down to a floor |
| `select` | `rank_percentile` | 1 | nothing | The best validation rank percentile on one gallery |
| `text` | `registry` | 1 | `text.sentence\|text.label` | A model of the text registry, by name |
| `view` | `fixation` | 1 | `neural.fixation` | One epoch per fixated word of a sentence: the words that have EEG |
| `view` | `trial` | 1 | `neural.trial\|neural.sentence` | One epoch per unit event, its own extent: a trial, or a sentence as one span |

"Needs" are [capabilities](../glossary.md#capability) of THE-IR. `a|b` means either. A plan asks the built dataset
for what is missing and refuses before anything trains ([The catalogue](catalogue.md#a-plan)).

## Reserved parts

A kind a later phase builds is **reserved**. Parsing it is an error that names the phase, so a recipe that asks for
it fails at once instead of training something else.

| Slot | Kind | Built in |
| ---- | ---- | -------- |
| `loss` | `consensus` | phase 5 |
| `loss` | `masked_latent` | phase 5 (stage-0 pretraining) |
| `model` | `deep_convnet` | phase 5 (baselines) |
| `model` | `eegnet` | phase 5 (baselines) |
| `program` | `bridge` | phase 6 (decoder fine-tuning) |
| `program` | `policy` | a later phase (reinforcement learning) |
| `sampler` | `hard_negatives` | phase 5 |
| `view` | `onset` | phase 5 (the onset view, with overlap-aware deconvolution) |

## Swapping a part

Change `kind` and the part's table resets to that kind's defaults:

```sh
the parts show sampler.uniform                     # its fields
the train run --recipe experiments/recipes/demo.toml --scratch --dataset demo --held-out S1 \
  --set sampler.kind=uniform
```

`cargo run -p the-train --features testing --example swap_a_part` shows which keys move for one change at a time.
In Python, [`swap_a_part.py`](../guide/examples.md#python) does it with `recipe.replace`.

Default taken, owner to confirm: `optim.decay` is `all` or `matrices` (weight matrices only), and each reserved kind
names the phase listed above.

## Versions

Each part has a `version`. It is bumped by hand when what the part computes changes, and it is in the run key, so
every run that reads the part moves. The feed has its own version (`FEED_VERSION` in
`crates/the-train/src/keys/mod.rs`), bumped when the batches a recipe yields change.
