# Layout

![What a run is on disk. A live folder on one machine holds the lock, open.json, status.json, control.json and the open
stretch of the journal. The store holds a chain of segments, each naming the one before it, and the artifacts of the
run: the bill, states, segments, the record, the report and the embeddings. Pins name the newest of each.](../img/runs-on-disk.svg)

A run lives in two places. The **live folder** is on one machine and exists while a trainer lives. Everything else
is a store artifact, found by key.

On this page:

- [The live folder](#the-live-folder)
- [The chain](#the-chain)
- [The artifacts](#the-artifacts)
- [The pins](#the-pins)

## The live folder

It is at `local/live/<run key>/` under the store root, one folder per run
(`crates/the-runs/src/live/mod.rs`, `Live`). An OS file lock on `lock` says a trainer is alive. If the lock is free,
no trainer is: the run is finished, stopped or [stale](../glossary.md#stale-run).

| File                   | Holds                                                                      |
| ---------------------- | -------------------------------------------------------------------------- |
| `lock`                 | the OS lock; it records who took it                                        |
| `open.json`            | written once per attempt: the content of the `open` event                  |
| `status.json`          | the heartbeat: state, units done, rewritten whole through a temporary file |
| `control.json`         | a request with a rising id, written by a client                            |
| `control.lock`         | held by a client from sending a request until it is answered               |
| `events-000012.jsonl`  | the open stretch of the [journal](../glossary.md#journal): events since segment 11 |
| `system-000012.jsonl`  | device samples since segment 11                                            |

The live folder is machine-local on purpose: another machine never reads it. It is removed when the run ends.

## The chain

Each [state](../glossary.md#state) is published, then the [segment](../glossary.md#segment-run) that names it. A
segment closes one stretch of the journal (`crates/the-runs/src/segment/mod.rs`):

| File                         | Holds                                                                      |
| ---------------------------- | -------------------------------------------------------------------------- |
| `segment.json`               | ordinal, attempt, sequence numbers, units, the state and best state, the segment before |
| `events.jsonl.zst`           | the journal stretch it closes                                              |
| `system.jsonl.zst`           | device samples of the same span                                            |
| `lost/attempt-N.jsonl.zst`   | the journal tail of an earlier attempt, kept as [lost work](../glossary.md#lost-work) |

Segment keys are pure functions: the first is `key(run, 0, none)` and the next is `key(run, i + 1, key of segment i)`.
A reader walks the [chain](../glossary.md#chain) by key alone, asking the local store and the tier for each key until
neither has one. It trusts no pin and no claim. Two attempts that seal after the same segment compute the same next
key, so a collision is how a second writer is found.

## The artifacts

| Kind               | Holds                                                              | Keyed by                          |
| ------------------ | ------------------------------------------------------------------ | --------------------------------- |
| `train.inputs`     | the [bill of inputs](../glossary.md#bill-of-inputs), `bill.json`   | the lines; exact and cheap        |
| `train.state`      | a full state (model, optimiser, cursor) or weights alone           | the run, the unit and the attempt  |
| `train.segment`    | one segment of the chain                                           | the run, the ordinal, the segment before |
| `train.run`        | the [record](../glossary.md#record): `card.json`, `selected/model.bpk` | the run                       |
| `train.report`     | the held-out [report](../glossary.md#report)                       | the record is its one input       |
| `train.embeddings` | the held-out embeddings                                            | the record is its one input       |

A state's key holds its attempt, so no two attempts, on one machine or two, ever share a state key. A state is found
only through the segment that names it. An orphan state of a crashed attempt sits under its own attempt's key, where
no later attempt meets it, until a collection removes it. The kinds are constants in
`crates/the-runs/src/artifacts/keys.rs`.

## The pins

A pin keeps an artifact through garbage collection. `<id>` is the first 16 hex digits of the run key
(`crates/the-runs/src/pins/mod.rs`, `Pin`):

| Pin                        | Points at                               |
| -------------------------- | --------------------------------------- |
| `run.<id>`                 | the record                              |
| `run.<id>.inputs`          | the bill                                |
| `run.<id>.head`            | the newest segment, while the run lives |
| `run.<id>.best`            | the newest weights state                |
| `run.<id>.last`            | the newest full state                   |
| `run.<id>.report`          | the held-out report                     |
| `run.<id>.s<unit>`         | a full state kept with `keep = "all"`   |
| `plan.<experiment>.<dataset>.<protocol>` | a plan                    |
| `keep.<name>`              | anything you chose to keep              |

Collection follows recipe inputs from pins, so one head pin keeps a live run's whole chain. A finished run keeps
its record, its bill and its report.

`the runs show RUN` prints a run's pins and its chain:

```text
state finished, attempt 1, 12 update(s) done, on flex:0 ()
pin run.5dfce7e5074d6206 -> 5dfce7e5074d620681442455984d6174c1c2b0e468e6367e535e860b8128912e
pin run.5dfce7e5074d6206.inputs -> 2cd9183892fe96005213e7a521d5d1bb619288a1df06c233bb20552bfd240993
pin run.5dfce7e5074d6206.report -> be5af288f8beed9e616d89c490ec2663c68c50601c66e6e7c97404a1e207017e
segment 0 b2341bddce21ce94 attempt 1 updates 0..12
27 line(s), 0 fork(s), 0 losing local cop(ies)
```

A **fork** is two segments at one ordinal that disagree. `0 fork(s)` is the answer you want.
