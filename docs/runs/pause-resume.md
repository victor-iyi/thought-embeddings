# Pause and resume

![A run through a pause, a crash and a resume. The run pauses at the end of an update, with nothing lost. After a
crash the updates since the last state are lost, shown as a dashed ghost; the next attempt restores the last state and
does them again.](../img/runs-pause-resume.svg)

An **update** (one optimiser step, with all its `GradCache` chunks) is atomic. Nothing stops inside one. "At any
point" means at any boundary between two updates: the update in flight is finished, which is cheaper than throwing it
away.

On this page:

- [Four words](#four-words)
- [What is lost](#what-is-lost)
- [Work that is done again is kept and marked](#work-that-is-done-again-is-kept-and-marked)
- [Attempts](#attempts)
- [In code](#in-code)

## Four words

| Word        | What it means                                                                                         | How to ask                                                    | What it costs                                                                  |
| ----------- | ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| **Pause**   | Finish the update, publish a state and a segment, then [park](../glossary.md#parked). The process and its device memory stay | the dashboard; `the runs pause RUN`; `run.pause()`            | nothing. Resuming is immediate. A crash while parked loses nothing              |
| **Resume**  | A parked run continues. A stopped or stale run starts as a new attempt that joins its chain          | the dashboard; `the runs resume RUN`; `run.resume()`; or the same command again | a stopped run reloads its weights and pays the process warm-up |
| **Stop**    | Finish the update, publish a state and a segment, leave. The device is free; the state is `stopped`  | the dashboard; `the runs stop RUN`; the first Ctrl-C or SIGTERM | nothing                                                                       |
| **Seal now**| Publish a state and a segment and go on                                                              | `the runs seal RUN`                                           | one state write                                                                |

A client writes the request and waits for the trainer to answer in `status.json`:

```text
$ the runs pause 004c3351fbb36518
Pause of run 004c3351fbb36518: answered, the run is paused
$ the runs resume 004c3351fbb36518
Resume of run 004c3351fbb36518: answered, the run is running
$ the runs stop 004c3351fbb36518
Stop of run 004c3351fbb36518: answered, the run is stopped
```

Clients of one run take turns: a client holds `control.lock` in the live folder from sending its request until the
trainer answers it. A client that waits its whole `wait` for its turn gets "not acknowledged" with request 0.

A stopped run has no process, so `the runs resume` cannot reach it (it says no process holds the lock). Start it
again with `the train resume RUN`, or run the same `the train run` command again. Either one joins the chain as a new
attempt. [First run](../guide/first-run.md) does all of this in the demo workspace.

`the runs ls` shows the state and the updates done while you do:

```text
state     attempt          done  id                scratch   name
paused          1      832/1600  004c3351fbb36518  scratch   scratch/base/demo/loso/S2/1
stopped         1     1024/1600  004c3351fbb36518  scratch   scratch/base/demo/loso/S2/1
finished        -     1600/1600  004c3351fbb36518  scratch   scratch/base/demo/loso/S2/1
```

The first interrupt (Ctrl-C or SIGTERM) sets the process's `Cancel`, and the lifecycle treats a set `Cancel` as a
stop. No new signal handler is installed anywhere. Exit statuses of the training commands: 0 finished; 130
interrupted by a signal, after the state was published; 3 stopped by a request; 1 failed; 2 usage error.

## What is lost

| What goes wrong                                                    | What is lost                                                                  | What is kept                                                  |
| ------------------------------------------------------------------ | ----------------------------------------------------------------------------- | ------------------------------------------------------------- |
| a second Ctrl-C (the binary leaves within 2 s)                     | the updates since the last state: at most `exec.checkpoint.secs`, 600 s by default | every segment; the journal's tail                        |
| `kill -9`, a device out-of-memory crash, power                     | the same, plus at most the last second of events                              | the same                                                      |
| the disk fills during a state                                      | the same; the store removes the staging folder; the run ends `failed`         | every earlier segment                                         |
| a crash between a state and its segment                            | the same as a kill                                                            | the orphan state sits under its own attempt's key; a collection removes it |
| the machine dies for good                                          | whatever the uploader had not pushed. With the default `exec.tier_every = 0` that is the work since the last stop or pause: another machine starts from the beginning, as a new attempt that seals after the dead worker's last segment | every segment on the tier, and each stop, pause or cadence state that was pushed |
| another worker sealed the ordinal first, or a claim was lost       | the loser's work since its last pushed segment; nothing wrong is published: the loser stops as `superseded` | the winner's chain; the loser's next attempt joins it |
| `the runs rm RUN` on an unfinished run, then the same command      | nothing                                                                       | the pins and live folder are gone, the artifacts stay until a collection, so the new attempt finds the chain by its keys and continues it |

A start that finds the run held by another process, or superseded, is refused with the words "run it again to join its
chain". The command line and Python both say it.

Default taken, owner to confirm: while a run is parked, its claim on a tier is not renewed. A pause longer than the
claim's lifetime (120 s) lets the claim lapse.

## Work that is done again is kept and marked

An attempt can restore a state older than the newest work, in two ways:

- The journal may hold events past the head (a crash). That tail is moved into the attempt's first segment as
  `lost/attempt-N.jsonl.zst`.
- The chain may hold segments past the one whose state was restored, because their states never reached this
  machine. Those segments stay where they are, and the reader marks their lines `lost`.

The dashboard draws both as a faint dashed ghost behind the curve that replaced them, and the record counts
`lost_units`. An honest history shows redone work. `cargo run -p the-runs --example read_events` prints this: the
lines of attempt 1 after the crash are marked `lost`, and the same sequence numbers appear again under attempt 2
([Events](events.md#where-a-line-came-from)).

## Attempts

Every start of a run is an **attempt**, numbered in its chain. An attempt:

1. looks for the record (a hit: nothing to do) and for the lock (held: busy);
2. walks the chain by key, lets the tier win where it holds more, restores the newest state that verifies;
3. writes a `resume` line saying which segment it seals after, what it restored, and which units will be done again;
4. joins the chain after the head and goes on.

`the runs verify RUN` checks the chain afterwards: every link, every state's hash, every attempt's restore, and the
held-out guard.

## In code

The control file and its poll are in `crates/the-runs/src/control.rs`:

```rust
pub enum Request { Pause, Resume, Stop, Seal }

impl Control {
  pub fn poll(&mut self) -> Option<Request>;   // one clock read; the file at most every 100 ms
  pub fn park(&mut self) -> Request;           // blocks while parked, until Resume or Stop
}

pub fn request(store: &Store, run: &Key, request: Request, wait: Duration) -> Result<Acknowledged, RunsError>;
```

`cargo run -p the-train --features testing --example pause_resume` pauses a run from another thread, resumes it, and
shows it ends on the same weights as an uninterrupted run
([Determinism](../training/determinism.md#what-a-resume-restores)).
