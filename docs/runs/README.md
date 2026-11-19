# Runs

A [run](../glossary.md#run) is one training. This part says what a run is on disk: the files it writes while it
trains, the artifacts it publishes, how it stops and continues, and what is kept. The code is
`crates/the-runs`. It reaches no tensor library, so the dashboard and the command line read runs without Burn.

| Page                                | Answers                                                    |
| ----------------------------------- | ---------------------------------------------------------- |
| [Layout](layout.md)                 | the folders, files, artifacts and pins of a run            |
| [Pause and resume](pause-resume.md) | how a run stops, parks and continues, and what can be lost |
| [Events](events.md)                 | what a run writes, and the one reader of it                |
| [Retention](retention.md)           | what a run keeps, and what a collection removes            |
| [Exports](exports.md)               | the TensorBoard file, the CSV and the JSON of a run        |

On this page:

- [The commands](#the-commands)
- [The states of a run](#the-states-of-a-run)
- [Run it](#run-it)

## The commands

`the runs` has one verb for each thing you do to a run:

| Command                                                  | Does                                                       |
| -------------------------------------------------------- | ---------------------------------------------------------- |
| `the runs ls`                                            | lists the runs of the store, newest first                  |
| `the runs show RUN`                                      | one run: summary, pins, chain                              |
| `the runs events RUN [--follow] [--kinds K,..]`          | its events in order                                        |
| `the runs diff A B`                                      | the paths at which two runs differ                         |
| `the runs summary --plan P --label L`                    | Verdict's summary of a plan                                |
| `the runs verify RUN`                                    | checks the run's lineage and its held-out guard            |
| `the runs pause`, `resume`, `stop`, `seal`               | steer a live run ([Pause and resume](pause-resume.md))     |
| `the runs export RUN --format F --out FILE`              | CSV, TensorBoard or JSON ([Exports](exports.md))           |
| `the runs pin`, `unpin`, `rm`, `prune`                   | keep and forget ([Retention](retention.md))                |

A run is named by its key, by the first 16 hex digits of it (its id), by a unique prefix, or by its name
`experiment/arm/dataset/protocol/held-out/seed`.

## The states of a run

`the runs ls` shows one of these in its first column (`crates/the-runs/src/live/status.rs`, `State`):

| State        | Means                                                                                      |
| ------------ | ------------------------------------------------------------------------------------------ |
| `pending`    | planned, not started                                                                       |
| `claimed`    | a worker has claimed it on the tier                                                        |
| `preparing`  | its inputs are being prepared                                                              |
| `running`    | training                                                                                   |
| `paused`     | parked by a request: the process and its device memory stay                                |
| `stopped`    | left after a stop; resumable                                                               |
| `finishing`  | writing its record                                                                         |
| `finished`   | its record exists                                                                          |
| `failed`     | it ended on an error                                                                       |
| `stale`      | its lock is free and it neither stopped, finished nor failed: it crashed                   |
| `foreign`    | started under another [numerics epoch](../glossary.md#numerics-epoch)                      |

A [stale](../glossary.md#stale-run) run resumes from its last segment, the same way a stopped one does.

## Run it

```sh
cargo run -p the-runs --example read_events
```

It writes a small synthetic run whose first attempt crashes after its first segment, starts it again and reads the
events back. [Events](events.md) shows its output.
