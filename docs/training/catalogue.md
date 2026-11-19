# The catalogue

The catalogue is `experiments/catalog.toml`. It lists the experiments that are run, the protocols they are scored
under, and the datasets they are scheduled on. Only what is listed there is run. A recipe outside it runs only as a
[scratch recipe](../glossary.md#scratch-recipe).

On this page:

- [What it holds](#what-it-holds)
- [Protocols](#protocols)
- [A plan](#a-plan)
- [The matrix and its workers](#the-matrix-and-its-workers)
- [The summary](#the-summary)

## What it holds

The code is `crates/the-train/src/catalog/mod.rs` (`Catalog`). The file is at schema 3:

| Table                    | Holds                                                                                          |
| ------------------------ | ---------------------------------------------------------------------------------------------- |
| `[[protocol]]`           | a way to split and score: `name`, `scope`, `requires`, `min_subjects`, `validation`, `split_seed` |
| `[[experiment]]`         | a recipe file, what it `requires`, its `protocols`, `datasets`, per-dataset `tasks` and `seeds` |
| `[[experiment.arm]]`     | one variant of the recipe: a `name` and a `set` of dotted paths                                |
| `[[experiment.evidence]]`| one measured number, with its basis, its chance level and the dataset it was measured on       |

- An **arm** is the base recipe with its `set` applied (`Recipe::with`). `extends` copies another experiment's
  recipe, arms, seeds and tasks and applies its own `set`. These are the only ways a recipe varies, so what differs
  between two runs is the catalogue's own text.
- An experiment's `requires` equals the union of the needs of its recipe's parts. A recipe names no dataset: the
  catalogue says where it is scheduled.
- The catalogue reads no dataset registry. A plan asks the **built** dataset what it lacks.

Today `experiments/catalog.toml` holds the protocol `loso` and two experiments on `zuco1`: `berger` (arms `base` and
`fixed`, seeds 42, 43 and 44) and `berger-legacy`, which extends it with `model.kind = "legacy"`.

## Protocols

A protocol says how a fold is made. `loso` is leave one subject out: train on the others, select on two of them
(`validation = 2`), score the one left out. `split_seed` seeds the protocol's own choices, such as which two validate.
It is never the training seed, so changing the seed does not change who is held out.

## A plan

A plan is one experiment on one dataset under one protocol, expanded into `arms x folds x seeds` runs
(`crates/the-train/src/plan.rs`, `Plan`, `PlannedRun`). Each run has its spec, its key and its bill of inputs.

```sh
the train plan demo --dataset demo --arms base --seeds 1
```

```text
plan demo/demo/loso: 6 run(s)
state      arm    held out      seed  key               name
pending    base   S1               1  5dfce7e5074d6206  demo/base/demo/loso/S1/1
pending    base   S2               1  a584de0dd737bc57  demo/base/demo/loso/S2/1
...
plan key: 89a068145b13cbb9322182ce096406a12facb1db57cff31c7705a2b068a9ac26
```

(Printed by the command above in the [demo workspace](../glossary.md#demo-workspace); [First run](../guide/first-run.md)
builds it.)

Planning does the work that can be shared before anything trains:

1. It asks the built dataset for the capabilities the parts need, and refuses with the missing ones named.
2. It builds, or finds, every run's inputs: views, the fit and the text targets. Runs that share an input share the
   artifact.
3. It computes every run's key and publishes the plan as a `train.plan` artifact, pinned as
   `plan.<experiment>.<dataset>.<protocol>`.

The plan holds everything a worker on another machine needs. With `--remote`, the plan lists the inputs the tier lacks;
`--push-inputs` also uploads them.

## The matrix and its workers

```sh
the train matrix demo --dataset demo --devices flex
```

`matrix` starts one `the train worker` process per device. Each worker reads the plan with `Plan::read` and walks it
(`crates/the-train/src/matrix/mod.rs`, `work`, `matrix`):

- it skips runs whose record exists;
- it takes a local lock, and a claim on the tier when `--remote` is given;
- it trains the run through the lifecycle, one after another, or `--slots N` at a time.

**Correctness never rests on a claim or on the order of the walk.** A run's record is published once, and the first
copy wins. A worker that loses a race for a segment stops that run as superseded and moves on. A claim is advice
that avoids two machines doing the same work.

A worker shares one resident [arena](../glossary.md#arena) for each fold between the runs it trains (the seeds of
one fold), built once even when two slots start the fold at once. It holds at most `slots` arenas, keeps one between
runs while there is room, and drops them all when it ends. Two folds never share one: an arena holds only the fold's
training and validation epochs, and sharing across folds would put the held-out epochs on the device. A single
`the train run` builds its own arena. Default taken, owner to confirm: a worker does not prefer a run whose arena is
already resident.

Before it starts, `matrix` estimates the disk the runs need and refuses when the free space is below it unless
`--force` is given. Default taken, owner to confirm: the estimate uses the mean wall time of the plan's finished
runs, or one checkpoint interval when none has finished, so it is a floor until a run finishes.

## The summary

```sh
the runs summary --plan PLAN --label text
```

`summary` reads the plan's reports and prints Verdict's leave-one-subject-out summary, per arm and per seed: the mean
over folds, the spread, the chance level, and in how many folds the arm clears its floor
(`crates/the-train/src/matrix/mod.rs`, `summary`). The label names the gallery. Nothing is computed outside Verdict.
A run with no report is listed as missing, with its reason.
