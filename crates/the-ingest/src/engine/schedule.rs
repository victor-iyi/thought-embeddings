//! A build that runs while its files arrive: each unit starts once its own files are in place, the largest ready
//! units first, and the build settles, publishes and pins as a build of files already in place does.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use rayon::ThreadPool;
use the_adapter::{Adapter, IngestError, Unit};
use the_store::Store;
use tracing::field::Empty;
use tracing::{Span, info, info_span};
use tracing_indicatif::span_ext::IndicatifSpanExt as _;

use super::TARGET;
use super::build::{Done, build_present, discover, finish, previous_source, run_unit};
use super::ready::{Ready, refuse_waiting_here};
use super::summary::BuildSummary;
use crate::index::SourceIndex;
use crate::jobs::{Options, Results};

/// Builds a dataset while its files arrive: as [`build`](crate::build), with each unit started once the files it
/// reads ([`Adapter::unit_sources`]) are marked in `ready`.
///
/// With `ready` already closed it is [`build`](crate::build): the units are found once and run largest first on
/// the rayon pool this is called on, and it never waits. With `ready` open, this thread schedules: it looks for
/// units each time `ready` changes or a unit finishes, starts the largest ready ones while fewer than
/// `options.jobs` run (on rayon's global pool), and waits in between. A unit whose adapter names no files waits for
/// the close. Once `ready` is closed, the units are found one last time and the rest start; the summary, the
/// indexes and the pins are the ones [`build`](crate::build) gives, whatever order the units started in.
///
/// # Errors
///
/// - As [`build`](crate::build).
/// - [`IngestError::Cancelled`] if `ready` is abandoned or `options.cancel` fires: the running units finish and keep
///   their artifacts, and nothing is pinned.
/// - [`IngestError::Unrecognised`] if a unit started early is gone from the folder, or reads other files, once
///   `ready` is closed.
/// - [`IngestError::WrongThread`] with `ready` open on a rayon worker or a thread of the async runtime, which must
///   not wait for a fetch.
///
/// # Examples
///
/// The files are in place and the set is marked by hand, as a fetch would mark it:
///
/// ```
/// use the_ingest::testing::Demo;
/// use the_ingest::{Options, Ready, build_as_ready};
/// use the_store::Store;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let work = tempfile::tempdir()?;
/// let root = work.path().join("demo");
/// std::fs::create_dir_all(&root)?;
/// std::fs::write(root.join("S1.csv"), "The cat sat.;1 2 3 4\n")?;
///
/// let store = Store::open(work.path().join("store"))?;
/// let ready = Ready::new();
/// ready.mark("S1.csv");
/// ready.close();
///
/// let built = build_as_ready(&store, &Demo::default(), &root, &Options::default(), &ready)?;
/// assert_eq!(built.lowered(), 1);
/// # Ok(())
/// # }
/// ```
pub fn build_as_ready(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
  ready: &Ready,
) -> Result<BuildSummary, IngestError> {
  if ready.is_closed() {
    return build_present(store, adapter, root, options);
  }

  schedule(store, adapter, root, options, ready, None)
}

/// What the scheduler shares with the unit jobs it starts.
struct Shared<'a> {
  /// The store the units are built in.
  store: &'a Store,
  /// The dataset's adapter.
  adapter: &'a dyn Adapter,
  /// The source folder.
  root: &'a Path,
  /// The build's options.
  options: &'a Options,
  /// The files in place; poked by each unit that finishes.
  ready: &'a Ready,
  /// The last pinned source index, read once.
  previous: Option<SourceIndex>,
  /// The build's progress bar.
  overall: Span,
  /// Each finished unit's result, by name.
  results: Mutex<Vec<(String, Result<Done, IngestError>)>>,
  /// Units started and not yet finished.
  running: AtomicUsize,
}

/// The scheduler's own record: what it has seen and started.
#[derive(Default)]
struct Plan {
  /// Units found and accepted (ready or started), by name.
  known: BTreeSet<String>,
  /// Units ready and not started.
  pending: Vec<Unit>,
  /// Units started, by name, as they were found.
  started: BTreeMap<String, Unit>,
}

/// [`build_as_ready`] with `ready` open, its units on `pool` (rayon's global pool for `None`).
///
/// It schedules on this thread, which must be a plain one: never a rayon worker, never a thread of the runtime.
/// Units go to the pool through an in-place scope, so this thread's waits never run on a worker.
///
/// # Errors
///
/// As [`build_as_ready`].
pub(crate) fn schedule(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
  ready: &Ready,
  pool: Option<&ThreadPool>,
) -> Result<BuildSummary, IngestError> {
  refuse_waiting_here()?;

  let started = Instant::now();
  let dataset = adapter.id().as_str();
  let swept = store.sweep_staging()?;

  info!(target: TARGET, dataset, jobs = options.jobs, "building as the files arrive");

  let shared = Shared {
    store,
    adapter,
    root,
    options,
    ready,
    previous: previous_source(store, dataset)?,
    overall: info_span!(target: TARGET, "build", dataset, indicatif.pb_show = Empty),
    results: Mutex::new(Vec::new()),
    running: AtomicUsize::new(0),
  };

  let entered = shared.overall.enter();

  let outcome = match pool {
    Some(pool) => pool.in_place_scope(|scope| run_as_ready(scope, &shared)),
    None => rayon::in_place_scope(|scope| run_as_ready(scope, &shared)),
  };

  drop(entered);

  let units = outcome?;

  // Largest first, as a build of files in place orders them, so failures are reported in the same order.
  let mut order: Vec<&Unit> = units.iter().collect();
  order.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));

  let at: BTreeMap<&str, usize> = order
    .iter()
    .enumerate()
    .map(|(index, unit)| (unit.name.as_str(), index))
    .collect();

  let mut results: Results<Done> = shared
    .results
    .into_inner()
    .unwrap_or_else(PoisonError::into_inner)
    .into_iter()
    .filter_map(|(name, result)| at.get(name.as_str()).map(|&index| (index, result)))
    .collect();

  results.sort_unstable_by_key(|(index, _)| *index);

  finish(store, adapter, &order, results, options, started, swept)
}

/// The scheduler's loop, inside the scope its units run in: starts units as their files arrive, then the rest once
/// every file is in place, and returns the final units once all of them have finished.
///
/// # Errors
///
/// [`IngestError::Cancelled`] after an abandon or a cancel (the scope then waits for the running units), the errors
/// of the final discovery, and [`IngestError::Unrecognised`] for a unit started early that the final discovery finds
/// changed.
fn run_as_ready<'scope, 'a: 'scope>(
  scope: &rayon::Scope<'scope>,
  shared: &'scope Shared<'a>,
) -> Result<Vec<Unit>, IngestError> {
  let (adapter, ready, cancel) = (shared.adapter, shared.ready, &shared.options.cancel);
  let mut plan = Plan::default();
  let mut discovered = None;

  // While files arrive: a discovery that fails or finds nothing only means "not yet".
  loop {
    let (generation, changes) = (ready.generation(), ready.changes());

    if cancel.is_cancelled() || ready.is_abandoned() {
      return Err(IngestError::Cancelled);
    }

    if ready.is_closed() {
      break;
    }

    // A discovery walks the whole folder. A poke (a unit finished) brings no new file, so only a mark since the last
    // discovery is worth another walk; the count is read before the walk, so a mark during it causes one more.
    if discovered != Some(changes) {
      discovered = Some(changes);

      for unit in adapter.discover(shared.root).unwrap_or_default() {
        if plan.known.contains(&unit.name) {
          continue;
        }

        let sources = adapter.unit_sources(&unit);

        if !sources.is_empty() && sources.iter().all(|source| ready.is_marked(source)) {
          plan.known.insert(unit.name.clone());
          plan.pending.push(unit);
        }
      }
    }

    start_ready(scope, shared, &mut plan);
    ready.wait(generation, cancel)?;
  }

  // Every file is in place: the units are found once more, with a build's checks, and the rest start.
  let units = discover(adapter, shared.root)?;
  let found: BTreeMap<&str, &Unit> = units.iter().map(|unit| (unit.name.as_str(), unit)).collect();

  for (name, early) in &plan.started {
    if found.get(name.as_str()).is_none_or(|unit| unit.files != early.files) {
      return Err(IngestError::Unrecognised {
        path: shared.root.to_path_buf(),
        reason: format!("unit {name:?} started before the fetch ended, and is now gone or reads other files"),
      });
    }
  }

  plan.pending = units
    .iter()
    .filter(|unit| !plan.started.contains_key(&unit.name))
    .cloned()
    .collect();

  loop {
    let generation = ready.generation();

    if cancel.is_cancelled() || ready.is_abandoned() {
      return Err(IngestError::Cancelled);
    }

    start_ready(scope, shared, &mut plan);

    if plan.pending.is_empty() && shared.running.load(Ordering::Acquire) == 0 {
      return Ok(units);
    }

    ready.wait(generation, cancel)?;
  }
}

/// Starts the largest pending units while fewer than `options.jobs` run.
///
/// Each runs as a job of `scope`, which runs the unit start to finish, records its result and pokes `ready`; it
/// waits for nothing but its own work.
fn start_ready<'scope, 'a: 'scope>(scope: &rayon::Scope<'scope>, shared: &'scope Shared<'a>, plan: &mut Plan) {
  // Largest first, so the longest unit does not start last.
  plan
    .pending
    .sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));

  let jobs = shared.options.jobs.max(1);

  while shared.running.load(Ordering::Acquire) < jobs && !plan.pending.is_empty() {
    let unit = plan.pending.remove(0);

    shared.running.fetch_add(1, Ordering::AcqRel);
    shared.overall.pb_inc_length(unit.bytes);
    plan.started.insert(unit.name.clone(), unit.clone());

    scope.spawn(move |_| {
      let _finished = Finished(shared);
      let carried = shared.previous.as_ref().and_then(|index| index.unit(&unit.name));

      let result = run_unit(
        shared.store,
        shared.adapter,
        shared.root,
        &unit,
        carried,
        shared.options,
        &shared.overall,
      );

      shared
        .results
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push((unit.name, result));
    });
  }
}

// Dropped also when a unit panics, so the scheduler is never left waiting for a unit that will not finish; the
// scope then reports the panic once the scheduler returns.
/// Counts a unit job out and wakes the scheduler when the job ends.
struct Finished<'scope, 'a>(&'scope Shared<'a>);

impl Drop for Finished<'_, '_> {
  fn drop(&mut self) {
    self.0.running.fetch_sub(1, Ordering::AcqRel);
    self.0.ready.poke();
  }
}

#[cfg(test)]
mod tests;
