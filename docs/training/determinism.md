# Determinism

A run is equal to another run when they have the same key. This page says what the key promises, what a resume must
keep for it to hold, and where it stops.

On this page:

- [Nothing random is stored](#nothing-random-is-stored)
- [What a resume restores](#what-a-resume-restores)
- [What a rerun skips](#what-a-rerun-skips)
- [The numerics epoch](#the-numerics-epoch)
- [Where the promise stops](#where-the-promise-stops)

## Nothing random is stored

Everything random after a model is built is a pure function of integers a checkpoint already holds
(`crates/the-compute/src/counter.rs`, `draw`). There is no generator state to save and no order of evaluation to
keep. Each use has its own stream number, so two uses under one seed never share a value:

| Stream         | Draws                         |
| -------------- | ----------------------------- |
| `INIT`         | the initial weights           |
| `SAMPLER`      | the batch plan                |
| `DROPOUT`      | dropout masks                 |
| `DROPOUT_SITE` | the seed of each dropout site |

A dropout row key is `draw(draw(seed, DROPOUT_SITE, site), DROPOUT, update * 2^32 + row)`, so neighbouring seeds do
not share masks across sites (`crates/the-nn/src/dropout/mod.rs`, `site_seed`).

So the batch plan of epoch 7 is the same plan whether the run reached it in one go or after three resumes, and on one
thread or many ([The sampler](sampler.md#a-resume-checks-the-plan)).

## What a resume restores

A full state holds the model, the optimiser and the program's **cursor**: where in its plan the run stood. A resume
restores the newest state that verifies and continues from its cursor.

`cargo run -p the-train --features testing --example pause_resume` shows the promise. It pauses a run at its third
update, resumes it, and compares it with the same run uninterrupted in a second store:

```text
the paused run's record counts 1 pause(s)
same run key: true
same selection history: true
same selected weights: true
```

A pause loses nothing. After a crash the run restores its last state and does the updates since again. Those lines
stay in the log as [lost work](../glossary.md#lost-work) ([Pause and resume](../runs/pause-resume.md)).

## What a rerun skips

Every expensive step is a store artifact found by key (`Store::get_or_create`). So a second call does no work:

| Step                       | Artifact          | A rerun                                  |
| -------------------------- | ----------------- | ---------------------------------------- |
| views, fit, text targets   | their own kinds   | finds them by key                        |
| the bill of inputs         | `train.inputs`    | finds it                                 |
| a finished run             | `train.run`       | is a hit: nothing trains                 |
| the held-out report        | `train.report`    | is a hit                                 |

`scratch_run` ends by calling the run and the evaluation again and printing `the run is a hit: true; the report is
Hit`. A plan is the same: every run's inputs are built or found while it is planned, so a second plan of the same
experiment builds nothing.

## The numerics epoch

A trained artifact is keyed by the [numerics epoch](../glossary.md#numerics-epoch), not by the lock file. Its value is
`NUMERICS_EPOCH` in `crates/the-compute/src/numerics.rs` (today `burn-0.22+cubecl-0.11`). A patch release of
any package under Burn moves nothing. A minor release of Burn or CubeCL changes kernels, so the epoch is bumped by
hand, and every run key moves. A test holds the epoch to the locked minor versions.

A run started under another epoch is listed as **foreign**: it is shown, and it is not one of the current epoch's runs.

## Where the promise stops

- **Bytes are not promised across machines.** Training is not bit-reproducible between devices. So each input of a
  run is named in the key by its **content hash** when it is exact (epochs, samples, masks, splits, the fit, piece
  counts) and by its **key** when it is not (text targets). Two machines that hold different bytes under one key
  still compute one run key ([Recipes](recipes.md#how-its-key-is-made)).
- **On Flex two trainings are bit-equal.** The tests that train twice and compare weights pass on Flex: a resident
  feed against a streamed one, and two slots in one worker against one.
- **On Metal, today, they are not.** Training twice on Metal on one machine gave different selected weights. This is
  an open question for the owner, not a result. Nothing in CI trains on a GPU.
- **The replay class is not recorded.** The run page can show how exactly a run can be replayed, but the trainer does
  not write that field yet, and the page says "not recorded" ([Dashboard pages](../dashboard/pages.md#run)).
