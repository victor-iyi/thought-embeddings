# Model selection

Training saves many states. Selection picks the one that is the run's result. It reads **validation** subjects, named
training subjects set aside for this, and never the held-out subject.

On this page:

- [The guard](#the-guard)
- [The rule](#the-rule)
- [Freezing, then one held-out report](#freezing-then-one-held-out-report)
- [Early stopping](#early-stopping)

## The guard

![Who may read which subject. The fold gives each unit one of four roles. Train and validation units are read through
a TrainFrame; test and calibration units, the held-out subject's, only through a HeldOutFrame, which can be made
only from a finished run.](../img/training-guard.svg)

A fold gives every unit one of four roles (`crates/the-view/src/splits/spec.rs`, `Role`):

| Role          | Whose units                                           | Used for                         |
| ------------- | ----------------------------------------------------- | -------------------------------- |
| `train`       | the training subjects                                 | fitting the model                |
| `validation`  | named training subjects (2 under `loso`)              | selection                        |
| `test`        | the held-out subject                                  | the one held-out score           |
| `calibration` | the held-out subject's units that are never scored    | a label-free calibration         |

The code enforces the table with two types (`crates/the-train/src/guard/mod.rs`):

- `TrainFrame` holds train and validation units and has no accessor that yields anything else. The sampler, the feed,
  the fit and selection take it.
- `HeldOutFrame` holds every unit, and can only be made from a `FinishedRun`, which only the lifecycle makes once a
  run's record is published. Two `compile_fail` doctests in `crates/the-train/src/guard/heldout.rs` hold both
  doors shut.

The `loso` protocol picks the validation subjects and the held-out one from the split seed, never from the training
seed ([The catalogue](catalogue.md#protocols)).

## The rule

The part is `select.rank_percentile` (`crates/the-train/src/lifecycle/selection.rs`, `Selection`):

- Every `select.every` epochs (default 1) the run scores its validation readings through Verdict, on the gallery
  `select.gallery` (by default a text gallery with a length band of 1).
- The selection value is the rank percentile of that scorecard. Higher is better.
- **A tie keeps the earlier state.** A value that is not finite never wins.
- Every evaluation is written to the journal as a `score` line and a `selection` line that names the scorecard's key,
  so the choice can be audited from the log alone ([Events](../runs/events.md)).

`scratch_run` prints this as it happens:

```text
  update   4: validation rank percentile 0.4875 (scorecard ada36a39...)
  update   8: validation rank percentile 0.4125 (scorecard dd89662a...)
  update  12: validation rank percentile 0.4250 (scorecard dcb9dd77...)
  selected: update 4 at 0.4875
```

The best state is published as a `weights` state, so it stays small, and the full state of the last update keeps
the optimiser and the cursor. `exec.checkpoint.keep` says which of them stay pinned (`best`, `last` or `all`).

## Freezing, then one held-out report

When the budget is spent, the lifecycle **freezes** selection: it writes a `frozen` line that names the chosen state
and the packed counts per role before selection. Only then is the record published. After it, and only on a finished
run, the held-out evaluation embeds every reading of the fold with the selected weights and scores them
(`crates/the-train/src/evaluate/mod.rs`, `evaluate`).

A run that validates on its own held-out subject is refused by name before anything is built
(`ContrastiveError::HeldOutValidates` in `crates/the-train/src/contrastive/mod.rs`).

That report is Verdict's own: one scorecard per gallery of `eval.galleries`, every default floor, the probes, and
each number with its basis and chance level. When a floor cannot be made, the report says so instead of leaving it out. A run with a gaze route whose fold has fewer
training readings with a text than gaze features lists no features-to-text floor, and its `floors_missing` names why.
It is evaluated **once**. It appears nowhere in the run's event stream,
and no curve ever shows a held-out number ([Events](../runs/events.md#what-is-not-in-the-stream)).

## Early stopping

`budget.patience` is the number of evaluations without improvement before the run stops early. The default 0 never
stops early. A stop for patience ends the run as finished, with the best state selected so far.
