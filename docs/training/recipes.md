# Recipes

A [recipe](../glossary.md#training-recipe) says everything that decides what a run learns. It is one TOML file, read
into one typed value (`crates/the-train/src/recipe/mod.rs`, `Recipe`). The real one is
`experiments/recipes/berger.toml`.

On this page:

- [What a recipe holds](#what-a-recipe-holds)
- [How its key is made](#how-its-key-is-made)
- [Changing one field](#changing-one-field)
- [Scratch recipes](#scratch-recipes)

## What a recipe holds

![The slots of a recipe: eleven keyed slots, each a kind and its fields; four keyed plain fields; and the exec table,
which is never keyed.](../img/training-slots.svg)

A recipe has one [slot](../glossary.md#slot-recipe) for each decision. Each slot holds one
[part](../glossary.md#training-part): a `kind` and that kind's fields. [Parts](parts.md) lists them all.

| Field                                         | Meaning                                                       |
| --------------------------------------------- | ------------------------------------------------------------- |
| `schema`                                      | the recipe schema this build reads (1)                        |
| `program`                                     | what a run does with its updates, a string: `"contrastive"`   |
| `precision`                                   | the precision a model runs at; keyed, since it moves numbers  |
| `replicate`                                   | a keyed label that gives one recipe a second key on purpose   |
| `view`, `fit`, `model`, `text`                | what is read, how it is aligned, what learns, what it learns towards |
| `sampler`, `loss`, `optim`, `schedule`        | which readings share a batch, and how a step is taken         |
| `budget`, `select`, `eval`                    | how long it trains, which state is kept, how it is scored     |
| `exec`                                        | how to run it: never keyed                                    |

A table you leave out takes its defaults. A table with a field no part has is a parse error that names the field,
so a typo never trains a different recipe silently.

## How its key is made

The key is taken on the **typed value**, not on the text (`Recipe::keyed`). The file is parsed, defaults are filled,
`[exec]` is dropped, and the rest is written as the store's canonical JSON. So:

- another order of tables, a default written out, or `1e-3` written `0.001` give the same key;
- `[exec]` never enters it: the device, the feed, the checkpoint cadence and the log rate are not what the run
  learns;
- a recipe is not a run: a run's key adds the place in the matrix, the inputs and the numerics epoch
  ([Determinism](determinism.md), the figure below).

![What moves a run key. The keyed recipe, the place in the matrix, the fold and seed, the text spec, the inputs by
content or by key and the versions are in; the exec table and the machine are out. One change at a time in the demo
recipe: loss.band and model.filters move the key and no input, view.window moves the epochs, the fit and the masks,
fit.kind moves the fit, exec.log_every moves nothing.](../img/training-keys.svg)

The rows of the figure come from `cargo run -p the-train --features testing --example swap_a_part`. It prints, for
each change, whether the run key moved and which input artifacts moved with it.

## Changing one field

Two arms of an experiment, or two runs you compare, differ by a dotted path:

```sh
the train run --recipe experiments/recipes/demo.toml --scratch --dataset demo --held-out S1 --set loss.band=2
```

| Where                 | How                                                                          |
| --------------------- | ---------------------------------------------------------------------------- |
| a catalogue arm       | `set = { "loss.band" = 2 }` in `experiments/catalog.toml`                    |
| the command line      | `--set PATH=VALUE`; a catalogue run accepts only `exec.*`                    |
| Rust                  | `Recipe::with("loss.band", json!(2))`, and `Recipe::diff` lists differences  |
| Python                | `recipe.replace({'loss.band': 2})`                                           |

Setting a slot's `kind` resets that table to the new part's defaults. `model.kind = "legacy"` gets the Python
architecture's sizes, not the encoder's sizes carried over.

`the runs diff A B` prints the paths at which two runs differ (`crates/the-runs/src/diff.rs`):

```text
/arm: "base" -> "band2"
/recipe/loss/band: 1 -> 2
```

## Scratch recipes

A recipe file outside the catalogue runs only with `--scratch`. Its run is a
[scratch recipe](../glossary.md#scratch-recipe) run: the card and every number made from it carry `scratch: true`,
the dashboard marks it, and no matrix or summary takes it. Scratch runs have their own seed 0 by default.
`the runs prune --scratch` forgets them ([Retention](../runs/retention.md)).
