# Retention

A run leaves many artifacts. Nothing deletes one when a run ends: **a collection** does, later, and only what no pin
reaches. This page says what keeps a run, what forgets it and what a collection frees.

On this page:

- [What keeps a run](#what-keeps-a-run)
- [Keeping states](#keeping-states)
- [Forgetting a run](#forgetting-a-run)
- [Pruning](#pruning)
- [The collection](#the-collection)

## What keeps a run

[Pins](layout.md#the-pins) keep a run. Garbage collection follows recipe inputs from pins, so one `head` pin keeps a
live run's whole chain. When a run finishes, its `head`, `best` and `last` pins are cleared and its record pin is set.
A finished run keeps its record, its bill and its report.

To keep any artifact on purpose:

```sh
the runs pin RUN --as baseline        # keep.baseline
the runs unpin baseline
```

## Keeping states

`exec.checkpoint.keep` says which states a finished run keeps pinned:

| Value  | Keeps                                  |
| ------ | -------------------------------------- |
| `best` | the best by the selection metric (the default) |
| `last` | the last                               |
| `all`  | every state, as `run.<id>.s<unit>`     |

`exec.checkpoint.secs` (600 by default) is how often a state is written. A state costs disk: four bytes a parameter
for a weights state and about three times that for a full one. The matrix estimates this before it starts
([The catalogue](../training/catalogue.md#the-matrix-and-its-workers)).

## Forgetting a run

```sh
the runs rm RUN            # one run
the runs rm --plan PLAN    # a plan's pin
```

`rm` forgets a run: its pins and its live folder. **The artifacts stay until a collection.** So `rm` on an unfinished
run, followed by the same command, finds the chain again by its keys and continues it. After a collection that removed
the first segments, the run starts from the beginning.

## Pruning

`the runs prune` forgets many runs at once. It only reports unless `--apply` is given.

| Flag                | Forgets                                                              |
| ------------------- | -------------------------------------------------------------------- |
| `--scratch`         | [scratch](../glossary.md#scratch-recipe) runs                        |
| `--failed`          | failed runs                                                          |
| `--older-than AGE`  | limits the two above to runs whose last update is older than AGE     |
| `--local`           | also old tuning folders and partial downloads                        |

`prune --apply` leaves a run that went live after the listing, and says so in its log.

It also removes stale live folders: a folder whose run is finished or unknown, older than 7 days. With `--local`,
a tuning folder no device of this machine reports goes after 30 days and a partial download after 7
(`crates/the-runs/src/pins/prune.rs`, `STALE_AFTER`, `TUNING_AFTER`, `DOWNLOADS_AFTER`). It then says what a
collection would free.

```text
$ the runs prune --scratch
would forget scratch/base/demo/loso/S1/0 (finished, 90c317b77d4a745f)
would forget scratch/base/demo/loso/S2/1 (finished, 004c3351fbb36518)
local/compute: 0 B
local/live: 0 B
nothing changed: pass --apply
```

## The collection

```sh
the store gc            # reports
the store gc --apply    # deletes
```

A collection removes the artifacts no pin reaches. The default only reports. It spares any artifact younger than an
hour, so a result made moments ago is safe before it is pinned, and it spares one whose key is locked. It removes
staging folders older than 24 hours (`--staging-hours`). An orphan state of a crashed attempt, and the segments of a
forgotten run, go with it.

On a remote tier, the uploader pushes states and segments in the background, and a claim names which machine
continues a run ([Pause and resume](pause-resume.md#what-is-lost)).
