# Events

A run writes its history as **events**: one JSON object per line, in a stream whose schema is `the.run.events/1`
(`crates/the-runs/src/event/mod.rs`, `Event`). Every line has its kind `k`, a sequence number `seq`, a time `t` and the
units done `u`.

On this page:

- [The kinds](#the-kinds)
- [Scalars](#scalars)
- [What is not in the stream](#what-is-not-in-the-stream)
- [One reader](#one-reader)
- [Where a line came from](#where-a-line-came-from)
- [Reading them](#reading-them)

## The kinds

A line of a kind this version does not know is skipped, so an older reader reads a newer stream. An attempt after the
first writes its `open` line and then its `resume` line, so a run's log always names its recipe. A journal that drops
device samples (its queue was full) writes the counter `system/dropped`.

| Kind        | Written when                                                                              |
| ----------- | ----------------------------------------------------------------------------------------- |
| `open`      | an attempt opens: who, what, the recipe, the exec, the build, the device, the numerics, the text encoder |
| `phase`     | the run enters `prepare`, `warm`, `train`, `evaluate` or `finish`                         |
| `scalars`   | training diagnostics at a unit, by name                                                   |
| `counter`   | counts since the run started                                                              |
| `score`     | a validation scorecard, with its key beside it                                            |
| `selection` | selection read a card: the value, the card's key, whether it is the new best              |
| `state`     | a state was published: key, output hash, weights digest, unit, part, size, why            |
| `sealed`    | a segment was sealed: ordinal, last sequence number, key, output hash                     |
| `control`   | a request was answered                                                                    |
| `resume`    | a new attempt joined the chain: after which segment, what it restored, the units done again |
| `frozen`    | selection was frozen: the best state and the packed counts before selection               |
| `warn`      | something a reader should know, by a short stable code                                    |
| `note`      | a free note                                                                               |
| `episode`   | one aggregated line of a program with many small steps (a bandit's rewards)               |
| `end`       | the run ended: how, the record's key, an error if it failed                               |

A state is published for one of six reasons (`Why`): the cadence passed, someone asked, the run paused, the run
stopped, the run ended, or a new best (weights only, always followed by the full state it rode with).

## Scalars

A scalar's name is one of a closed set: `lr`, `scale`, or a name under `loss/`, `grad/`, `time/` or `batch/`
(`crates/the-runs/src/event/scalar.rs`, `ScalarName`). A retrieval number such as `rank_percentile` is refused. So a
score can never leak into the stream as a loose number. A value that is not finite is written as `null` and read back
as NaN. [The loss](../training/loss.md#what-a-step-logs) lists the names a step writes.

## What is not in the stream

The stream is honest by type:

- `score` is the only kind that holds a scorecard. It holds Verdict's JSON as the bytes Verdict wrote, with the
  scorecard's key beside it. The journal writes it only through one function (`EventSink::score`).
- A score's role has one value: **validation**. Held-out numbers are never in a run's stream. They are in the
  held-out report, once.
- A line may not be longer than 8 MiB (`LINE_LIMIT`).

Read lines with `Line::parse`, never with `serde_json` alone: a card is kept as the bytes Verdict wrote, which only
`Line::parse` hands back.

## One reader

`RunReader` (`crates/the-runs/src/reader/mod.rs`) is the one way to read a run's events. It merges the sealed
segments (found by the chain, or by the record once there is one) with the live stretch, by sequence number. It holds
no lock and may run while a trainer is live on the same store. Because the record keeps the lost tails its segments
kept, a run reads the same before its record is published and after.

The command line, the dashboard, the exports and Python all use it. So they cannot disagree about a run.

A live run is read again cheaply. `RunReader::refresh` reads only what is new: the links sealed since and the journal's
new whole lines. `RunFollower` follows a live run (`poll` never sleeps; `wait(limit, cancel)` waits for new lines up to
`limit`, and stops early when the cancel flag is set). A whole journal line that is
not an event is skipped with a warning, by the reader and by the next start.

## Where a line came from

Every line says where it came from and whether its work was done again. `read_events` writes a small run whose first
attempt crashes after its first segment, starts it again, and prints this
(`cargo run -p the-runs --example read_events`):

```text
seq  source    attempt  u  kind       lost
  0  566d83e2        1  0  open
  1  566d83e2        1  1  scalars
  2  566d83e2        1  2  scalars
  3  566d83e2        1  3  scalars
  4  566d83e2        1  3  note
  5  96df3f94        1  3  sealed     lost
  5  96df3f94        2  3  resume
  6  96df3f94        1  4  scalars    lost
  6  96df3f94        2  4  scalars
  7  96df3f94        1  5  scalars    lost
  7  96df3f94        2  5  scalars
  8  96df3f94        2  5  note
  9  journal         2  5  sealed
chain: 2 segments; lost units: [3, 4, 5]
```

`source` is the first 8 hex digits of the segment that holds the line, or `journal` for the open stretch. Sequence
numbers 5, 6 and 7 appear twice: once as `lost` lines of attempt 1, once as the redone work of attempt 2. Nothing is
removed from the history.

## Reading them

```sh
the runs events RUN                       # every line, in order
the runs events RUN --kinds scalars,score # only these kinds
the runs events RUN --follow              # wait for more while the run is live
```

From Python: `run.events(kinds=['scalars'], follow=True)` yields `Event` objects with `.kind`, `.seq`, `.u`,
`.attempt`, `.source`, `.lost` and `.data` ([Training from Python](../guide/python-training.md)). The dashboard reads the same lines
([Pages](../dashboard/pages.md)).
