//! The run matrix and its workers: [`work`] is one long-lived worker on one device, which walks a published plan,
//! skips finished runs and trains the others one after another (or `slots` at a time); [`matrix`] starts one worker
//! process per device and waits for them; [`summary`] reads a plan's reports as Verdict's summary, and [`summaries`]
//! does it for several gallery labels with each report read once.
//!
//! Correctness never rests on a claim or on the walk's order: a run's record is published once (the first copy
//! wins), and a worker that loses a race for a segment stops that run as superseded and moves on.
//!
//! | Piece | What it does |
//! | --- | --- |
//! | [`Plan::read`](crate::plan::Plan::read) | the plan a worker is given, read from the store or its tier by key |
//! | [`work`] | one device: a walk, local locks, tier claims, the bill check, the lifecycle, the allocator's cleanup |
//! | [`Arenas`] | the resident arenas a worker shares between the runs of one fold, at most one per slot |
//! | [`matrix`] | one `the train worker` child per device, the disk bound, the first interrupt forwarded, a listing |
//! | [`summary`] | Verdict's per-arm and per-seed leave-one-subject-out summary over the plan's cells |
//! | [`summaries`] | that summary for several gallery labels, each cell's report read once |
//!
//! What this machine cannot test: two GPUs (every test trains on Flex), a second machine (the tests share a folder
//! between two stores of one machine), and the semantics of a network or synced mount (a publish shown late, a
//! claim file that exists before it reads).

mod arenas;
mod bound;
mod fleet;
mod inputs;
#[cfg(all(test, feature = "testing"))]
pub(crate) mod logged;
mod read;
mod walk;
mod work;

use the_runs::plan::cells;
use the_store::{Cancel, Key, Store};
use the_verdict::{PlanCell, PlanSummary, plan_summaries, plan_summary};

pub use arenas::{ArenaTally, Arenas};
pub use bound::{Bound, StateSizes, bound};
pub use fleet::{Fleet, MatrixOutcome, WorkerExit, matrix};
pub use walk::order;
pub(crate) use work::SlotParts;
pub use work::{Configure, WorkOptions, WorkOutcome, work};
#[cfg(feature = "testing")]
pub use work::{Overlap, Steer, work_overlapped, work_with};

use crate::error::TrainError;
use crate::plan::Plan;

/// The errors of the `matrix` module.
///
/// # Examples
///
/// ```
/// use the_train::matrix::MatrixError;
///
/// let error = MatrixError::Worker { device: "cuda:1".into(), reason: "cannot wait for it".into() };
///
/// assert_eq!(error.to_string(), "the worker for device cuda:1 failed: cannot wait for it");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum MatrixError {
  /// Inputs a run reads are neither in this store nor on its tier.
  #[error(
    "run {} reads {count} input(s) neither this store nor its tier holds ({first}, ...): run `the train plan \
     --remote --push-inputs` on the machine that planned it, then start this worker again",
    the_runs::pins::id(.run),
    count = .missing.len(),
    first = .missing.first().map_or_else(String::new, ToString::to_string)
  )]
  Missing {
    /// The run.
    run: Key,
    /// The inputs neither side holds.
    missing: Vec<Key>,
  },

  /// The dataset's index the plan names is neither in this store nor on its tier.
  #[error(
    "the plan's dataset index {index} is neither in this store nor on its tier: run `the train plan --remote \
     --push-inputs` on the machine that planned it, then start this worker again"
  )]
  NoIndex {
    /// The index.
    index: Key,
  },

  /// This machine computes another key for a planned run than the plan holds: it is not the code, or not the
  /// inputs, the plan was made with.
  #[error(
    "the plan names key {planned} for run {name}, but this machine computes {computed}: its code or its inputs \
     are not the plan's"
  )]
  KeyDiffers {
    /// The run's name.
    name: String,
    /// The plan's key.
    planned: Key,
    /// This machine's.
    computed: Key,
  },

  /// The plan does not read as a plan this crate wrote.
  #[error("plan {key} does not read: {reason}")]
  Plan {
    /// The plan's key.
    key: Key,
    /// What is wrong.
    reason: String,
  },

  /// Another run's build of the resident arena this run shares failed.
  #[error("the resident arena this run shares with another run of its fold could not be built: {reason}")]
  SharedArena {
    /// Why the build failed.
    reason: String,
  },

  /// A worker asked to work through a tier was given a store without one.
  #[error("a worker that works through a tier needs a store opened with one; open the store with its remote tier")]
  NoTier,

  /// The states a matrix may leave on disk do not fit the free space of the store's disk.
  #[error(
    "the matrix may leave {need} bytes of states for {runs} pending run(s), and the store's disk has {free} bytes \
     free: free space (`the store gc --apply`), or start with --force"
  )]
  Disk {
    /// The bound, in bytes.
    need: u64,
    /// The free bytes.
    free: u64,
    /// The pending runs it counts.
    runs: usize,
  },

  /// A worker process could not be started or waited for.
  #[error("the worker for device {device} failed: {reason}")]
  Worker {
    /// The device it was started for.
    device: String,
    /// What went wrong.
    reason: String,
  },
}

/// Verdict's leave-one-subject-out summary of `plan` for the gallery `label`: one group per arm and seed, every cell
/// without a report counted as missing.
///
/// # Errors
///
/// The errors of reading the plan's cells and of Verdict.
///
/// # Examples
///
/// ```no_run
/// use the_store::{Cancel, Store};
///
/// /// Prints the summary of a plan on the text gallery.
/// fn show(store: &Store, plan: &the_train::Plan) -> Result<(), the_train::error::TrainError> {
///   println!("{:?}", the_train::summary(store, plan, "text", &Cancel::new())?);
///
///   Ok(())
/// }
/// ```
pub fn summary(store: &Store, plan: &Plan, label: &str, cancel: &Cancel) -> Result<PlanSummary, TrainError> {
  Ok(plan_summary(store, &plan_cells(store, plan)?, label, cancel)?)
}

/// [`summary`] of `plan` for each gallery label of `labels`, in the order given, with each cell's report read once.
///
/// Asking [`summary`] for `n` labels reads every report `n` times; this reads each once.
///
/// # Errors
///
/// As [`summary`].
///
/// # Examples
///
/// ```no_run
/// use the_store::{Cancel, Store};
///
/// /// Prints the summaries of a plan on two galleries.
/// fn show(store: &Store, plan: &the_train::Plan) -> Result<(), the_train::error::TrainError> {
///   let labels = ["text".to_owned(), "cross_reader".to_owned()];
///
///   println!("{:?}", the_train::summaries(store, plan, &labels, &Cancel::new())?);
///
///   Ok(())
/// }
/// ```
pub fn summaries(
  store: &Store,
  plan: &Plan,
  labels: &[String],
  cancel: &Cancel,
) -> Result<Vec<PlanSummary>, TrainError> {
  let read = |report: &Key| tracing::debug!(%report, "reading a plan cell's report");

  Ok(plan_summaries(store, &plan_cells(store, plan)?, labels, &read, cancel)?)
}

/// The cells of `plan` as Verdict summarises them, in the plan's cell order.
fn plan_cells(store: &Store, plan: &Plan) -> Result<Vec<PlanCell>, TrainError> {
  Ok(
    cells(store, &plan.key)?
      .into_iter()
      .map(|cell| PlanCell {
        arm: cell.arm,
        seed: cell.seed,
        held_out: cell.held_out,
        report: cell.report,
      })
      .collect(),
  )
}
