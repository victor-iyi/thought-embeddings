//! [`work`]: one long-lived worker on one device. It walks a published plan once, skips the runs that are finished
//! here or on the tier, claims the next free one on the tier, checks its inputs against the plan's bill and trains
//! it; `slots` runs at a time, each on its own thread, with the device's allocator cleaned up once no slot is busy.
//! It opens the plan's dataset once per task set and shares each fold's resident arena between the runs it starts.

mod options;
mod run;
mod settle;

use std::sync::{Arc, Mutex, PoisonError};

use the_compute::{Compute, NUMERICS_EPOCH};
use the_runs::artifacts::report_recipe;
use the_runs::claims::{Claimer, LIFETIME, Note, Taken};
use the_runs::list::State;
use the_store::{Cancel, Store, Tier};
use the_verdict::artifacts::text::TextProvider;
use the_view::View;

#[cfg(feature = "testing")]
pub use options::Steer;
pub use options::{Configure, WorkOptions, WorkOutcome};

use super::read::pin;
use super::walk::Walk;
use super::{Arenas, MatrixError};
use crate::contrastive::on_tasks;
use crate::error::TrainError;
use crate::lifecycle::find_finished;
use crate::plan::{Plan, PlannedRun};
use options::Steering;
use settle::settle;

/// One worker: walks `plan` once and trains every run that is neither finished nor taken, on `compute`, `slots` at a
/// time, until the walk ends or `cancel` stops it.
///
/// `plan` is the one published under its key ([`Plan::read`]), never one planned again here: every machine names a
/// run by the planner's key. The dataset is opened by the plan's index key, so the worker needs no locally built
/// dataset, and every input it reads comes from the tier by key the first time. With claims a worker walks in plan
/// order; where the tier keeps none it walks an order of its own, seeded by its name. A run is started at most once
/// per call: one that ends failed or superseded is not taken again.
///
/// A finished run's record that its uploader could not push is pushed again before the claim is given back; one
/// still not on the tier is listed in [`WorkOutcome::unpushed`].
///
/// The worker opens the plan's dataset once for each set of tasks its runs read, and every run on those tasks reads
/// that one view. In resident mode the runs of one fold share one arena on the device ([`Arenas`]): it is built and
/// uploaded once, by the first run that needs it, and a run that starts while another builds it waits for that build.
/// The worker holds at most `slots` arenas, as many as its slots would hold at once each with its own; an arena
/// stays between runs while there is room (the next seed of its fold reads it), one no run holds makes room for
/// another fold's, and every arena is dropped when the worker ends, before a last clean-up of the allocator. A run
/// trained on a shared arena ends bit for bit as one trained on its own; [`WorkOutcome::arenas`] counts the builds.
///
/// Not verifiable on this machine: several devices, a second machine, and a mount that shows a publish late.
///
/// # Errors
///
/// [`MatrixError::NoTier`] for `remote` without a tier, [`MatrixError::NoIndex`] and [`MatrixError::Missing`] when
/// inputs are on neither side, [`MatrixError::KeyDiffers`] or the store's `Nondeterministic` error when this machine's
/// inputs are not the plan's, and the errors of the store and the claims.
///
/// # Examples
///
/// ```no_run
/// use the_compute::Compute;
/// use the_store::{Cancel, Key, Store};
/// use the_train::matrix::{WorkOptions, work};
/// use the_verdict::artifacts::text::TextProvider;
///
/// /// Works through the plan published under `key` with one slot.
/// fn worker(store: &Store, key: &Key, compute: &Compute, provider: &dyn TextProvider) -> Result<(), the_train::error::TrainError> {
///   let plan = the_train::Plan::read(store, key)?;
///   let outcome = work(store, &plan, compute, &WorkOptions::new("this-machine"), provider, &Cancel::new())?;
///
///   println!("{} finished, {} hits", outcome.finished.len(), outcome.hits.len());
///
///   Ok(())
/// }
/// ```
pub fn work(
  store: &Store,
  plan: &Plan,
  compute: &Compute,
  options: &WorkOptions,
  provider: &dyn TextProvider,
  cancel: &Cancel,
) -> Result<WorkOutcome, TrainError> {
  let steering = Steering {
    lifetime: LIFETIME,
    configure: None,
  };

  Worker::new(store, plan, compute, options, provider, cancel, steering)?.work()
}

/// [`work`], steered by a test: claims of another lifetime, and each run's lifecycle set up further.
///
/// # Errors
///
/// As [`work`].
#[cfg(feature = "testing")]
pub fn work_with(
  store: &Store,
  plan: &Plan,
  compute: &Compute,
  options: &WorkOptions,
  provider: &dyn TextProvider,
  cancel: &Cancel,
  steer: &Steer<'_>,
) -> Result<WorkOutcome, TrainError> {
  let steering = Steering {
    lifetime: steer.lifetime,
    configure: Some(steer.configure),
  };

  Worker::new(store, plan, compute, options, provider, cancel, steering)?.work()
}

/// What the slots share: the walk, the outcome so far, and why the walk ended early.
struct Shared {
  /// The runs still to visit.
  walk: Walk,
  /// What was done so far.
  outcome: WorkOutcome,
  /// Set once a stop or an error ends the walk for every slot.
  ended: bool,
  /// The first error that ended it.
  error: Option<TrainError>,
  /// Slots training a run now: the device's allocator is cleaned up only when none is.
  busy: usize,
}

/// One worker's call: what it reads and what its slots share.
struct Worker<'w> {
  /// The store reads and publishes go through: with its tier when the worker works through one.
  reading: Store,
  /// The plan.
  plan: &'w Plan,
  /// The device.
  compute: &'w Compute,
  /// The worker's options.
  options: &'w WorkOptions,
  /// The text provider.
  provider: &'w dyn TextProvider,
  /// The process's interrupt.
  cancel: &'w Cancel,
  /// How a test steers it.
  steering: Steering<'w>,
  /// The tier claims are made on, when the worker works through one.
  tier: Option<&'w dyn Tier>,
  /// What the slots share.
  shared: Mutex<Shared>,
  /// The resident arenas the runs share, at most one per slot.
  arenas: Arc<Arenas>,
  /// The plan's dataset, opened once for each set of tasks a run reads.
  views: Mutex<Vec<(Vec<String>, ViewCell)>>,
}

/// The plan's dataset on one task set: empty until a run opens it, and locked while it opens, so two slots never open
/// the same one while a slot that reads other tasks does not wait.
type ViewCell = Arc<Mutex<Option<Arc<View>>>>;

/// A run picked from the walk, with its claim when the tier keeps claims.
#[derive(Clone, Copy)]
struct Pick<'w> {
  /// The run.
  run: &'w PlannedRun,
  /// Its claim.
  claimer: Option<Claimer<'w>>,
}

impl<'w> Worker<'w> {
  /// A worker for one call.
  ///
  /// # Errors
  ///
  /// [`MatrixError::NoTier`] for `remote` on a store without a tier, and
  /// [`MatrixError::NoIndex`] when the plan's dataset index is held on neither side.
  fn new(
    store: &'w Store,
    plan: &'w Plan,
    compute: &'w Compute,
    options: &'w WorkOptions,
    provider: &'w dyn TextProvider,
    cancel: &'w Cancel,
    steering: Steering<'w>,
  ) -> Result<Self, TrainError> {
    // The claims go to the very tier the store fetches from and publishes to: the store's own.
    let tier = if options.remote {
      match store.remote() {
        Some(tier) => Some(&**tier),
        None => return Err(MatrixError::NoTier.into()),
      }
    } else {
      None
    };
    let reading = if options.remote {
      store.clone()
    } else {
      store.without_tier()
    };

    if reading.manifest(&plan.index)?.is_none() {
      return Err(MatrixError::NoIndex { index: plan.index }.into());
    }

    pin(store, plan)?;

    Ok(Self {
      reading,
      plan,
      compute,
      options,
      provider,
      cancel,
      steering,
      tier,
      shared: Mutex::new(Shared {
        walk: Walk::new(plan.runs.len()),
        outcome: WorkOutcome::default(),
        ended: false,
        error: None,
        busy: 0,
      }),
      arenas: Arc::new(Arenas::new(options.slots.max(1))),
      views: Mutex::new(Vec::new()),
    })
  }

  /// Walks the plan with every slot, then says what was done.
  ///
  /// # Errors
  ///
  /// The first error that ended the walk.
  fn work(self) -> Result<WorkOutcome, TrainError> {
    let slots = self.options.slots.max(1);

    tracing::info!(
      plan = %self.plan.key,
      owner = %self.options.owner,
      slots,
      runs = self.plan.runs.len(),
      remote = self.options.remote,
      "worker started"
    );

    // One slot runs on the caller's thread, on the caller's pool; more each get a thread of their own.
    if slots == 1 {
      self.slot();
    } else {
      std::thread::scope(|scope| {
        for _ in 0..slots {
          scope.spawn(|| self.slot());
        }
      });
    }

    // Every slot is idle: the arenas go, then the allocator gives back what they held.
    if self.arenas.clear() > 0 {
      the_compute::measure::cleanup(self.compute);
    }

    let arenas = self.arenas.tally();
    let mut shared = self.shared.into_inner().unwrap_or_else(PoisonError::into_inner);
    shared.outcome.arenas = arenas;

    tracing::info!(
      built = arenas.built,
      shared = arenas.shared,
      unshared = arenas.unshared,
      most_held = arenas.most_held,
      "worker ended"
    );

    match shared.error {
      Some(error) => Err(error),
      None => Ok(shared.outcome),
    }
  }

  /// The shared state, whoever panicked while holding it.
  fn shared(&self) -> std::sync::MutexGuard<'_, Shared> {
    self.shared.lock().unwrap_or_else(PoisonError::into_inner)
  }

  /// The plan's dataset on `tasks`, opened by its index key the first time a run reads those tasks.
  ///
  /// # Errors
  ///
  /// The view's errors: an index neither side holds or that does not read, a task the dataset does not have.
  fn view(&self, tasks: &[String]) -> Result<Arc<View>, TrainError> {
    let mut wanted = tasks.to_vec();
    wanted.sort();
    wanted.dedup();

    // The list's lock is held only to find or add the task set's cell; the list is bounded by the plan's task sets.
    let cell = {
      let mut views = self.views.lock().unwrap_or_else(PoisonError::into_inner);

      if let Some((_, cell)) = views.iter().find(|(held, _)| *held == wanted) {
        Arc::clone(cell)
      } else {
        let cell = ViewCell::default();
        views.push((wanted.clone(), Arc::clone(&cell)));

        cell
      }
    };

    // Held while this task set's view opens; an open that failed leaves the cell empty, so the next run tries again.
    let mut slot = cell.lock().unwrap_or_else(PoisonError::into_inner);

    if let Some(view) = slot.as_ref() {
      return Ok(Arc::clone(view));
    }

    let view = Arc::new(on_tasks(
      View::of_index(&self.reading, self.plan.index)?,
      &wanted,
      self.cancel,
    )?);
    *slot = Some(Arc::clone(&view));

    Ok(view)
  }

  /// One slot: picks runs and trains them until the walk ends.
  fn slot(&self) {
    loop {
      let picked = match self.pick() {
        Ok(Some(pick)) => pick,
        Ok(None) => return,
        Err(error) => return self.end(Some(error)),
      };

      if let Err(error) = self.train(picked) {
        return self.end(Some(error));
      }
    }
  }

  /// Ends the walk for every slot, keeping the first error.
  fn end(&self, error: Option<TrainError>) {
    let mut shared = self.shared();

    shared.ended = true;

    if shared.error.is_none() {
      shared.error = error;
    }
  }

  /// The next run to train: finished ones are counted as hits, claimed ones as busy; `None` when the walk is over.
  ///
  /// # Errors
  ///
  /// The store's errors, and the claims' for a caller's own mistake.
  fn pick(&self) -> Result<Option<Pick<'w>>, TrainError> {
    loop {
      let index = {
        let mut shared = self.shared();

        if shared.ended || self.cancel.is_cancelled() {
          return Ok(None);
        }

        let Some(index) = shared.walk.next() else {
          return Ok(None);
        };

        index
      };
      let run = &self.plan.runs[index];

      if self.reading.manifest(&run.key)?.is_some() {
        self.hit(run)?;
        continue;
      }

      let Some(tier) = self.tier else {
        return Ok(Some(self.busy(Pick { run, claimer: None })));
      };

      let claimer = Claimer::new(tier, run.key, &self.options.owner).with_lifetime(self.steering.lifetime);
      let note = Note {
        status: Some(State::Claimed),
        ..Note::default()
      };

      match claimer.claim(&note)? {
        Taken::Mine | Taken::TakenOver { .. } => {
          return Ok(Some(self.busy(Pick {
            run,
            claimer: Some(claimer),
          })));
        }
        Taken::Theirs(holder) => {
          tracing::info!(run = %run.name, holder = %holder.who(), host = %holder.host, "run claimed by another worker");
          self.shared().outcome.skipped_busy.push(run.key);
        }
        Taken::Unsupported => {
          if self
            .shared()
            .walk
            .permute(index, &self.options.owner, self.plan.runs.len())
          {
            tracing::info!(
              owner = %self.options.owner,
              "the tier keeps no claims: this worker walks the plan in an order of its own, seeded by its name"
            );
            continue;
          }

          return Ok(Some(self.busy(Pick { run, claimer: None })));
        }
      }
    }
  }

  /// Counts one more slot as busy with `pick`.
  fn busy(&self, pick: Pick<'w>) -> Pick<'w> {
    self.shared().busy += 1;

    pick
  }

  /// Counts one slot as no longer busy, and cleans the device's allocator up when no other slot is. Under the lock,
  /// so no slot starts on the device while the pool is given back; a slot still working keeps its allocations warm.
  pub(super) fn idle(&self) {
    let mut shared = self.shared();
    shared.busy = shared.busy.saturating_sub(1);

    if shared.busy == 0 {
      the_compute::measure::cleanup(self.compute);
    }
  }

  /// Counts `run` as a hit, evaluating it first when the options ask and no held-out report exists yet; a record
  /// this store holds and the tier lacks is pushed.
  ///
  /// # Errors
  ///
  /// The store's errors.
  fn hit(&self, run: &PlannedRun) -> Result<(), TrainError> {
    // The report's key alone answers whether there is work: the record, maybe the tier's, is fetched only for it.
    if self.options.evaluate
      && self
        .reading
        .manifest(&report_recipe(&run.key, NUMERICS_EPOCH)?.key())?
        .is_none()
      && let Some(done) = find_finished(&self.reading, &run.key)?
    {
      // The evaluation embeds on the device, so it counts as busy: no other slot cleans the allocator under it.
      self.shared().busy += 1;
      self.evaluated(&done);
      self.idle();
    }

    if self.tier.is_some() && self.reading.without_tier().manifest(&run.key)?.is_some() {
      self.pushed(run);
    }

    self.shared().outcome.hits.push(run.key);

    Ok(())
  }

  /// Puts `run`'s record on the tier when it is not there yet, or lists it as unpushed.
  fn pushed(&self, run: &PlannedRun) {
    if !settle(&self.reading, &run.key) {
      tracing::warn!(run = %run.name, "the record is not on the tier: other machines will not see the run finished");
      self.shared().outcome.unpushed.push(run.key);
    }
  }

  /// Evaluates a finished run on its held-out subject; a failure is counted against the run, never the walk.
  fn evaluated(&self, done: &crate::lifecycle::FinishedRun) {
    if let Err(error) = crate::evaluate(&self.reading, done, self.compute, self.cancel) {
      tracing::warn!(run = %done.key(), %error, "the held-out evaluation failed");
      self
        .shared()
        .outcome
        .failed
        .push((done.key(), format!("evaluation: {error}")));
    }
  }
}
