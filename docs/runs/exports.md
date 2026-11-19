# Exports

A run's events can leave the store as three files. Each one is written through the one reader
([Events](events.md#one-reader)), so an export shows what a dashboard page shows. None of them strips a score's basis.

| Format     | Holds                                                                                           | Opens in                  |
| ---------- | ----------------------------------------------------------------------------------------------- | ------------------------- |
| `csv`      | scalars, counters and episode values, one row each; a score as one row per metric                | a spreadsheet, pandas     |
| `tfevents` | training scalars and episode values only, as TensorBoard reads them                              | `tensorboard --logdir`    |
| `json`     | the card, every event as it was written (scorecards byte for byte), the chain                    | any JSON reader           |

The code is `crates/the-runs/src/export/mod.rs` (`Format`).

On this page:

- [Writing one](#writing-one)
- [The CSV](#the-csv)
- [The TensorBoard file](#the-tensorboard-file)
- [The JSON](#the-json)

## Writing one

```sh
the runs export RUN --format tfevents --out base-s1.tfevents
the runs export RUN --format csv --out base-s1.csv
the runs export RUN --format json --out base-s1.json.zst
```

A name ending in `.zst` is written compressed. An export is written to `<name>.partial` and renamed onto the target
when whole, so a failed export never leaves a cut file. From Python: `run.export(path, format='tfevents')`. The example
`bindings/python/examples/log_to_tensorboard.py` writes all three from a demo run, and
`cargo run -p the-runs --example read_events` shows the reader they share.

## The CSV

Long form: one row for each value. The columns are, in order:

```text
run, seq, t, u, name, value, source, attempt, lost, label, purpose, scorecard,
chance, ci_low, ci_high, ci_level, p, gallery, gallery_key, denominator, floors, basis
```

- A scalar is a row with `name` and `value`.
- A score is one row for each metric, with its `chance`, its interval, its `floors`, its `gallery_key` and its
  `basis` as columns. Nothing is a bare number.
- `lost` is `true` for a line whose work a later attempt did again, so redone work can be filtered out, or kept.

## The TensorBoard file

Written by hand, with no TensorFlow dependency: two protobuf messages, an `Event` and a `Summary`, in the record
framing with a masked CRC-32C on each length and each record. TensorBoard needs no plug-in to read it.

- It holds training scalars and episode values, not scores: TensorBoard has no way to show a scorecard's basis.
- A lost line's values are tagged `lost/<tag>`, or `lost/attempt-N/<tag>` where two attempts' lost values meet at
  one step. So redone work is its own series and never draws over the curve that replaced it.

## The JSON

```text
{ "schema": "the.run.export/1", "run": KEY, "record": KEY | null, "card": {...} | null,
  "chain": [ { "ordinal", "key", "output", "attempt" } ], "forks": [ ordinal ], "losers": [ ordinal ],
  "events": [ { "attempt", "lost", "source", "line": { the line as written } } ] }
```

It is the complete history. Use it to move a run into another tool, or to read it without this code.

The dashboard's Checkpoints tab shows the three commands for the run you are looking at, with a Copy button
([Pages](../dashboard/pages.md#run)).
