# Training

Training (`crates/the-train`) turns a [recipe](../glossary.md#training-recipe) into a trained
[run](../glossary.md#run). It learns the [thought encoder](../glossary.md#thought-encoder) towards the vectors of a
frozen text encoder, and it never lets the held-out subject reach training, the fit or
[model selection](../glossary.md#model-selection).

Training knows no dataset. A recipe names [parts](../glossary.md#training-part), and each part says which
[capabilities](../glossary.md#capability) of the dataset it needs. A [plan](../glossary.md#plan) asks the built dataset
whether it has them.

| Page                            | Answers                                                   |
| ------------------------------- | --------------------------------------------------------- |
| [Recipes](recipes.md)           | what a recipe holds, and how its key is made              |
| [Parts](parts.md)               | the parts of a recipe, and how one is swapped             |
| [The catalogue](catalogue.md)   | the experiments that are run, and how a plan is made      |
| [The sampler](sampler.md)       | how batches are drawn, and the properties they keep       |
| [The loss](loss.md)             | the contrastive loss, its negatives and its bands         |
| [Model selection](selection.md) | how the best state is chosen without the held-out subject |
| [Determinism](determinism.md)   | what makes two runs equal, and what a resume must keep    |

On this page:

- [The life of a run](#the-life-of-a-run)
- [One crate, many parts](#one-crate-many-parts)
- [The honesty rules](#the-honesty-rules)
- [Run it](#run-it)

## The life of a run

![The life of a run. A start looks for the record, then the lock, then walks the chain. The run prepares and warms,
then loops in slices; a pause parks, a stop leaves, a crash leaves the lock free. At the end the run publishes its end
state, freezes selection, publishes the record, moves its pins and removes its live folder; the held-out report comes
after.](../img/training-lifecycle.svg)

One loop drives every program. The loop knows units, a budget, a selection boundary, a snapshot and events. It never
sees a batch, a loss or a tensor. That is why a reinforcement-learning program can use it without change:
`crates/the-train/examples/bandit.rs` runs a two-armed bandit through the same loop.

The loop is in `crates/the-train/src/lifecycle/mod.rs` (`Outcome`, `FinishedRun`). A run ends in one of these ways:

| Ending      | Meaning                                                           | Exit status of `the train run`    |
| ----------- | ----------------------------------------------------------------- | --------------------------------- |
| finished    | the record exists                                                 | 0                                 |
| stopped     | a request or the first Ctrl-C left after a state was published   | 3 for a request, 130 for a signal |
| failed      | an error ended the run; the segment before it is intact           | 1                                 |
| usage error | the command line was wrong                                        | 2                                 |

[Pause and resume](../runs/pause-resume.md) says what each ending keeps.

## One crate, many parts

| Folder in `crates/the-train/src` | Holds                                                                       |
| -------------------------------- | --------------------------------------------------------------------------- |
| `recipe`, `parts`                | the typed recipe and its parts ([Recipes](recipes.md), [Parts](parts.md))   |
| `catalog`, `plan`, `matrix`      | experiments, plans, workers ([The catalogue](catalogue.md))                 |
| `keys`                           | a run's key and its [bill of inputs](../glossary.md#bill-of-inputs)         |
| `guard`                          | the frames that keep the held-out subject out                               |
| `sampler`, `feed`                | which readings share a batch, and how batches reach the device              |
| `objective`, `optim`             | the loss, the stepper, clipping, accumulation, `GradCache`                  |
| `contrastive`                    | the one program built today                                                 |
| `lifecycle`                      | the loop, states, segments, selection, the record                           |
| `evaluate`, `export`             | the held-out report, embeddings, weights export                             |

## The honesty rules

- **The held-out subject is out by type.** Training reads a `TrainFrame`, which has no way to yield a held-out
  row. See [Model selection](selection.md#the-guard).
- **A number is never alone.** The held-out report is Verdict's own scorecard, with its basis, chance level and
  floors. A [scratch recipe](../glossary.md#scratch-recipe) is marked in its card and in every number made from it.
- **Everything expensive is a store artifact.** Inputs, states, segments, the record and the report are artifacts
  found by key, so a rerun finds finished work and skips it ([Determinism](determinism.md#what-a-rerun-skips)).

## Run it

```sh
cargo run -p the-train --features testing --example scratch_run
cargo run -p the-train --features testing --example swap_a_part
cargo run -p the-train --features testing --example pause_resume
```

All three work on synthetic data and need no download. [First run](../guide/first-run.md) does the same with the
commands. [Examples](../guide/examples.md#the-trainer) lists every one.
