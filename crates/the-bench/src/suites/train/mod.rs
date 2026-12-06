//! The `train` suite: that mixing and matching parts is free: a step, `GradCache`, slots, resume and evaluation.
//!
//! | Benchmarks | What one iteration does | The rate counts |
//! |---|---|---|
//! | `step/direct` | trains one epoch with a hand-written loop over modules built before the clock: feed, model, loss, optimiser | updates |
//! | `step/composed` | trains the same epoch from the same seed through the recipe, the parts, the program and the lifecycle, to a published record | updates |
//! | `gradcache/off` | the gradients of one step in one forward and backward pass | readings |
//! | `gradcache/64` | the same gradients in chunks of 64 readings, the loss's gradient cached between two passes | readings |
//! | `sustained/10min` | updates one after another for ten minutes; the median update of each minute is printed | - |
//! | `slots/{1,2,4}` | one worker call over four seeds of one fold with that many runs at once; `slots/1` is the pooled call, its runs sharing one resident arena | runs |
//! | `worker/resident/one-fold-4-seeds/no-pool` | the same four runs one at a time, each building its own arena | runs |
//! | `resume/max-difference` | trains a short run twice, once stopped half way and resumed, and prints the largest difference of weights | - |
//! | `state/write` | reads a trained model, objective and optimiser to the host and publishes them as a state | bytes |
//! | `state/restore` | reads that state back into a model, an objective and an optimiser that were never trained | bytes |
//! | `step/flex` | one steady step of the hand-written loop, then the wait for the device | updates |
//! | `drain/sync-points-per-100` | 100 steps with a scalar logged after each | updates |
//! | `drain/sync-points-per-100/lagged` | 100 steps at a lag of 2, a lagged drain after each tenth, then one full drain | updates |
//! | `read/older-entry-stall` | a few heavy steps, then the older queued read and the newest resolved; its note says whether an issued read was done at its first poll | none: time |
//! | `seal/state-reads` | a trained contrastive program's own full-state read: its model, objective and moments read in one transaction and encoded, not published; its count is the device reads the program makes | states |
//! | `seal/flex` | one cadence seal of a trained contrastive program: its full state read once through the program and published with its cursor; set-up makes the update before it | states |
//! | `evaluate/reads-hidden` | the held-out evaluation of a finished run, which embeds every reading of its fold | none: time |
//! | `start/cold` | a run from its spec to its first finished update, then stopped | none: time |
//! | `start/program` | a run's program built on inputs prepared before the clock: its scorer, text table and model | none: time |
//! | `plan/16-runs/warm` | a plan of one fold's sixteen seeds, made again on a store that holds every input | runs |
//! | `plan/16-runs/slow-tier/remote` | the same plan pushed to a slow tier and asked what the tier lacks; its count is the tier calls | runs |
//! | `matrix/2-runs/slots-1` | a worker call over two planned runs on one slot | runs |
//! | `matrix/2-runs/slots-1/evaluated` | the same call over two other runs, each evaluated, the worker's default overlap (tail and prepare); a note gives the device's idle share between runs | runs |
//! | `matrix/2-runs/slots-1/serial` | the same evaluated call with every overlap off: each step of a run after the one before | runs |
//! | `matrix/2-runs/slots-1/uploads` | the default overlap with the next run's model built while the last held-out read is queued | runs |
//! | `matrix/prescan/16-runs/slow-tier` | a worker call over sixteen runs that are finished and only on the tier | runs |
//! | `matrix/prescan/16-runs/slow-tier/launcher` | the launcher's call over the same runs: one pre-scan, no worker started | runs |
//! | `evaluate/validation` | one validation scoring of the recipe's selection gallery at a real fold's query count, beside its default floors, the gaze floor among them | queries |
//!
//! # Is composing free?
//!
//! `step/direct` and `step/composed` train the same updates from the same seed (each composed run under an arm of its
//! own, so it is a new run and not a hit). Before either is timed they are run once and must end with the same
//! weights, bit for bit on Flex, and so must every timed composed run. The composed row times the whole run, which also
//! finds its inputs in the store, scores the validation readings, publishes states, a segment and the record, and
//! moves the pins. So the like-for-like figure is read from each run's log: from the program's start to the scalars of
//! its last update, against the loop's updates. A note prints both ratios; each of the suite's equality checks is also
//! a unit test of its own.
//!
//! # Long rows
//!
//! `sustained/10min`, `slots/*`, `worker/*` and `resume/max-difference` run once: they take minutes or cannot repeat
//! from the same state, so each is one run, with no spread, no heap figure and no max RSS (a child process per row
//! would run each twice and lose the notes it prints). `sustained/10min`, `slots/*` and `worker/*` run in a full run
//! only; a unit test runs one pooled worker call. `resume/max-difference` runs in a quick run too, as small as the
//! rest.
//!
//! # The dataset
//!
//! The one of the `feed` suite: synthetic readers sized so that an epoch is about eight steps, the recipe's default
//! encoder (the demo's tiny one in a quick run), text vectors from the test helper `HashedText`. A run here is one
//! epoch long. Real lengths and a real text encoder are the owner's to run. `evaluate/validation` scores a made-up fold
//! of its own, sized as a real one.

mod baseline;
mod cache;
mod composed;
mod direct;
mod matrix;
mod resume;
mod state;
mod steps;
mod sync;
mod validation;
pub(crate) mod workers;

use the::train::FinishedRun;

use crate::error::BenchError;
use crate::suite::Suite;
use crate::suites::compute::device;
use crate::suites::feed::rig::LazyRig;

/// What the benchmarks of the suite share: the rig, one finished run and the notes to print.
pub(super) struct Shared {
  /// The dataset, fold and recipe, made by whichever benchmark runs first.
  pub(super) rig: LazyRig,
  /// A finished run of the rig's recipe at its first seed, once one has been made.
  pub(super) finished: Option<FinishedRun>,
  /// The lines to print under the table, in the order the benchmarks ran.
  pub(super) notes: Vec<String>,
}

/// Runs the train suite.
///
/// # Errors
///
/// [`BenchError::Other`] when the device does not resolve or the dataset cannot be made, [`BenchError::Benchmark`] if a
/// benchmark fails, or if the hand-written loop and the stack, or an interrupted run and an uninterrupted one, end
/// with different weights on Flex.
///
/// # Examples
///
/// ```
/// use the_bench::{BenchError, Options};
///
/// // Only the gradients of one step, whole and in chunks, on the quick dataset.
/// let options = Options { filters: vec!["gradcache/".to_owned()], ..Options::quick() };
/// let run = the_bench::run("train", the_bench::suites::train, &options)?;
///
/// let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();
/// assert_eq!(names, ["gradcache/off", "gradcache/64"]);
/// # Ok::<(), BenchError>(())
/// ```
pub fn train(suite: &mut Suite) -> Result<(), BenchError> {
  let compute = device::shared(suite)?;
  let mut shared = Shared {
    rig: LazyRig::new(compute, suite.quick()),
    finished: None,
    notes: Vec::new(),
  };

  steps::benchmarks(suite, &mut shared)?;
  cache::benchmarks(suite, &mut shared)?;
  state::benchmarks(suite, &mut shared)?;
  resume::benchmarks(suite, &mut shared)?;
  validation::benchmarks(suite, &mut shared)?;
  workers::benchmarks(suite, &mut shared)?;
  baseline::benchmarks(suite, &mut shared)?;
  sync::benchmarks(suite, &mut shared)?;
  steps::sustained(suite, &mut shared)?;

  for line in std::mem::take(&mut shared.notes) {
    suite.note(line);
  }

  if let Some(rig) = shared.rig.built() {
    if !suite.options().corpus.is_empty() {
      suite.note("train: --corpus is not read here; the runs train on a synthetic dataset");
    }

    suite.note(device::describe(compute));
    suite.note(format!(
      "train: {} subjects of {} sentences in two tasks, {} channels, an epoch of {} updates; the recipe is {}",
      rig.shape.subjects,
      rig.shape.sentences,
      rig.shape.channels,
      rig.updates()?,
      if rig.quick {
        "the demo's, at its tiny sizes"
      } else {
        "the default"
      }
    ));
  }

  Ok(())
}
