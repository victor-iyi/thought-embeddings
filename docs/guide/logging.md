# Logging, debugging and stopping a run

What to switch on when something is wrong, and what Ctrl-C does. The rest of the commands are in [Usage](usage.md).

- [Logging and debugging](#logging-and-debugging)
- [Stopping a run](#stopping-a-run)

## Logging and debugging

```sh
the -v ingest build                          # debug logs; -vv for trace; -q for warnings only
THE_LOG=the_ingest=trace the ingest build    # a filter; it wins over -v and -q
the ingest build --log-json res/logs/build.jsonl --trace-chrome res/logs/build.json
RUST_BACKTRACE=1 cargo run -p the-cli -- ingest status
```

- `--log-json` and `--trace-chrome` create the folders their paths need.
- The two files have a level of their own: debug and above (trace with `-vv`), or what `THE_LOG` says. So a quiet
  console still leaves a detailed log.
- When the run ends, every queued log line is written before the process exits
  (`crates/the/src/telemetry/log_writer.rs`, `LogGuard`).

In Python, `the.init_logging()` sends the same events to the `logging` module.

## Stopping a run

| You press                | What happens                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------ |
| Ctrl-C once (or SIGTERM) | the run stops at its next safe point and exits with status 130                       |
| Ctrl-C a second time     | the process exits at once, after flushing the log files (it waits at most 2 seconds) |

A training run's safe point is the end of the update in flight: it publishes a state and a segment, then leaves, and the
same command continues it ([Pause and resume](../runs/pause-resume.md)). A second Ctrl-C loses at most one checkpoint
interval of work.

The two-second limit is `LAST_FLUSH` in `crates/the-cli/src/host.rs`. A run that ends normally has no limit: it
waits for every log line.

The safe points:

| Command            | Stops                                                              |
| ------------------ | ------------------------------------------------------------------ |
| `the ingest ...`   | at its next checkpoint. Finished files stay; a rerun does the rest |
| `the store verify` | before the next artifact. The rows it finished are printed         |
| `the store gc`     | before the next removal. What was removed stays removed            |
| `the bench`        | after the suite that is running. No further suite starts           |
| `the train ...`    | after the update in flight, with a state kept; the same command continues |

Other commands are short: they run to their end, then exit with status 130.

A hangup (SIGHUP) is not handled. A run started under `nohup` survives it. Without `nohup`, a hangup ends the
process at once; a rerun then does only the rest. The rules are in the module docs of `crates/the-cli/src/main.rs`
and in `crates/the-cli/src/host.rs` (`install_interrupt`).
