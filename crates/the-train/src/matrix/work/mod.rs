//! [`work`]: one long-lived worker on one device. It walks a published plan once, skips the runs that are finished
//! here or on the tier, claims the next free one on the tier, checks its inputs against the plan's bill and trains
//! it; `slots` runs at a time (with `auto`, one until the first run's peak shows how many fit), each on its own
//! thread, with the device's allocator cleaned up once no slot is busy and its fold ends. It opens the plan's dataset once per task set and shares each fold's resident arena between the
//! runs it starts. Each slot hands a trained run's scoring, uploads and claim to a tail thread of its own
//! ([`Overlap`]), and with one slot prepares the next run's host work while one trains.

mod early;
mod options;
mod pick;
mod prepare;
mod run;
mod settle;
mod slots;
mod tail;
#[cfg(all(test, feature = "testing"))]
mod tests;

use std::sync::{Arc, Mutex, PoisonError};
use std::thread::Scope;

use rayon::{ThreadPool, ThreadPoolBuilder};
use the_compute::Compute;
use the_runs::claims::{Claimer, LIFETIME};
use the_store::{Cancel, Publisher, Store, Tier};
use the_verdict::artifacts::text::TextProvider;
use the_view::View;

pub(crate) use options::SlotParts;
#[cfg(feature = "testing")]
pub use options::Steer;
pub use options::{Configure, Overlap, WorkOptions, WorkOutcome};

use super::read::pin;
use super::walk::Walk;
use super::{Arenas, MatrixError};
use crate::contrastive::on_tasks;
use crate::error::TrainError;
use crate::feed::FeedOptions;
use crate::plan::{Plan, PlannedRun};
use early::{Early, Ready};
use options::Steering;
use prepare::Ahead;
use slots::Sizing;
use tail::{Entry, Tail};

/// One worker: walks `plan` once and trains every run that is neither finished nor taken, on `compute`, `slots` at a
/// time, until the walk ends or `cancel` stops it.
///
/// The slots are [`WorkOptions::slots`] when above 0, else the recipe's `exec.slots`. Its `auto` starts with one
/// slot; once the first run this worker trains has finished, the reserved device memory is read before any cleanup,
/// and the slots are raised to as many runs of that peak as the device's free memory holds
/// ([`Slots::count`](crate::recipe::Slots::count)), never past [`MAX_AUTO_SLOTS`](crate::recipe::MAX_AUTO_SLOTS). A
/// device that reports no memory (Flex) keeps one slot. Each run trains alone on its slot, so every count gives the
/// same results; [`WorkOutcome::slots`] says how many it reached.
///
/// `plan` is the one published under its key ([`Plan::read`]), never one planned again here: every machine names a
/// run by the planner's key. The dataset is opened by the plan's index key, so the worker needs no locally built
/// dataset, and every input it reads comes from the tier by key the first time. With claims a worker walks in plan
/// order; where the tier keeps none it walks an order of its own, seeded by its name. A run is started at most once
/// per call: one that ends failed or superseded is not taken again.
///
/// A finished run's record that its uploader could not push is pushed again before the claim is given back; one
/// still not on the tier is listed in [`WorkOutcome::unpushed`]. Working through a tier, the worker's store uploads
/// what it makes in the background ([`Publisher`]); a run's claim is given back only after its uploader drained, its
/// record reached the tier and the store's uploads were flushed, and the worker flushes them once more before it
/// returns.
///
/// Each slot trains and embeds on its own thread; scoring, the report, the run's uploads and its claim follow on a
/// tail thread while the slot starts the next run, and with one slot the next run's inputs, recordings and scorer are
/// prepared while one trains. The outcome lists every run in the order the walk took it, as one thread would.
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
    overlap: Overlap::default(),
  };

  Worker::new(store, plan, compute, options, provider, cancel, steering)?.work()
}

/// [`work`], its runs overlapped as `overlap` says: a test's way to compare every setting with every other.
///
/// # Errors
///
/// As [`work`].
#[cfg(feature = "testing")]
pub fn work_overlapped(
  store: &Store,
  plan: &Plan,
  compute: &Compute,
  options: &WorkOptions,
  provider: &dyn TextProvider,
  cancel: &Cancel,
  overlap: Overlap,
) -> Result<WorkOutcome, TrainError> {
  let steering = Steering {
    lifetime: LIFETIME,
    configure: None,
    overlap,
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
    overlap: Overlap::default(),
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
  /// Slots started so far: the sizing's first count, raised once by `auto`.
  slots: usize,
  /// The peak of the first run this worker trained, once `auto` has measured it.
  peak: Option<u64>,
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
  /// How many slots it trains at once.
  sizing: Sizing,
}

/// The plan's dataset on one task set: empty until a run opens it, and locked while it opens, so two slots never open
/// the same one while a slot that reads other tasks does not wait.
type ViewCell = Arc<Mutex<Option<Arc<View>>>>;

/// A run picked from the walk, with its claim when the tier keeps claims.
#[derive(Clone, Copy)]
struct Pick<'w> {
  /// The run's index in the plan.
  index: usize,
  /// The run.
  run: &'w PlannedRun,
  /// Its claim.
  claimer: Option<Claimer<'w>>,
}

/// What one slot keeps between the runs it trains.
struct SlotState<'s, 'w> {
  /// Its tail: the thread, or the slot itself, that finishes each run it trains.
  tail: Tail<'s, 'w>,
  /// The next run, prepared while this one trains.
  ahead: Option<Ahead<'s>>,
  /// The feed pool every run of the slot starts its feed on.
  pool: Option<Arc<ThreadPool>>,
  /// The next pick, taken while the last run read its last held-out batch.
  early: Option<Early<'w>>,
  /// That pick's run, checked, loaded and built before its turn.
  ready: Option<Ready>,
  /// What the walk found since the last run handed to the tail (hits, runs claimed by another worker): recorded
  /// before that run's entries, in pick order.
  pending: Vec<Entry>,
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
    // Through a tier, what the worker makes reaches it in the background, and every slot waits for its own uploads
    // before it gives a claim back.
    let reading = if options.remote {
      store.clone().with_publisher(Publisher::default())
    } else {
      store.without_tier()
    };

    if reading.manifest(&plan.index)?.is_none() {
      return Err(MatrixError::NoIndex { index: plan.index }.into());
    }

    pin(store, plan)?;

    let sizing = Sizing::new(options.slots, options.exec.slots, compute);
    let slots = sizing.first();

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
        slots,
        peak: None,
      }),
      arenas: Arc::new(Arenas::new(slots)),
      views: Mutex::new(Vec::new()),
      sizing,
    })
  }

  /// Walks the plan with every slot, then says what was done.
  ///
  /// # Errors
  ///
  /// The first error that ended the walk.
  fn work(self) -> Result<WorkOutcome, TrainError> {
    let slots = self.shared().slots;

    tracing::info!(
      plan = %self.plan.key,
      owner = %self.options.owner,
      slots,
      runs = self.plan.runs.len(),
      remote = self.options.remote,
      "worker started"
    );

    // One slot runs on the caller's thread, on the caller's pool; more each get a thread of their own, as do the
    // slots `auto` adds later. A slot's tail and its prepared run live in the same scope, so none outlives the call.
    std::thread::scope(|scope| {
      if slots == 1 {
        self.slot(scope, 0);
      } else {
        for index in 0..slots {
          let worker = &self;

          scope.spawn(move || worker.slot(scope, index));
        }
      }
    });

    // Every slot is idle: the arenas go, then the allocator gives back what they held.
    if self.arenas.clear() > 0 {
      the_compute::measure::cleanup(self.compute);
    }

    if let Err(error) = self.reading.flush_uploads(self.cancel) {
      tracing::warn!(%error, "the worker's last uploads did not all reach the tier; `the store push` sends them");
    }

    let arenas = self.arenas.tally();
    let mut shared = self.shared.into_inner().unwrap_or_else(PoisonError::into_inner);
    shared.outcome.arenas = arenas;
    shared.outcome.slots = shared.slots;

    tracing::info!(
      built = arenas.built,
      shared = arenas.shared,
      unshared = arenas.unshared,
      most_held = arenas.most_held,
      slots = shared.slots,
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

  /// The slots started so far: whether the one-slot overlaps (the run prepared ahead, its build) still apply.
  fn running(&self) -> usize {
    self.shared().slots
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

  /// One slot: picks runs and trains them until the walk ends, its tail joined on every way out.
  fn slot<'s>(&'s self, scope: &'s Scope<'s, '_>, index: usize) {
    let mut slot = SlotState {
      tail: Tail::start(self, scope, index),
      ahead: None,
      pool: self.feed_pool(index),
      early: None,
      ready: None,
      pending: Vec::new(),
    };

    // An error ends the walk for every slot at once; this slot's tail still finishes what it holds.
    loop {
      let next = match slot.early.take() {
        Some(early) => {
          slot.pending.extend(early.found);
          early.pick
        }
        None => self.pick(&mut slot.pending),
      };
      let picked = match next {
        Ok(Some(pick)) => pick,
        Ok(None) => break,
        Err(error) => break self.end(Some(error)),
      };

      if let Err(error) = self.train(picked, &mut slot, scope) {
        break self.end(Some(error));
      }
    }

    // A pick taken early that the walk's end left untrained gives its claim back through the tail, in its place.
    if let Some(early) = slot.early.take() {
      slot.pending.extend(early.found);

      if let Ok(Some(pick)) = early.pick {
        self.idle(pick.run);
        slot.tail.hand(tail::TailJob {
          run: pick.run,
          claimer: pick.claimer,
          before: std::mem::take(&mut slot.pending),
          ended: tail::Ended::Nothing,
          uploads: None,
        });
      }
    }

    drop(slot.ready.take());

    if let Some(ahead) = slot.ahead.take() {
      ahead.drop_unused();
    }

    slot.tail.close(std::mem::take(&mut slot.pending));
  }

  /// The feed pool of slot `index`, shared by every run it trains; `None` when it cannot be built (each feed then
  /// builds its own).
  fn feed_pool(&self, index: usize) -> Option<Arc<ThreadPool>> {
    let threads = FeedOptions {
      threads: self.options.exec.feed_threads,
      ..FeedOptions::default()
    }
    .pool_threads();

    match ThreadPoolBuilder::new()
      .num_threads(threads)
      .thread_name(move |thread| format!("feed-{index}-{thread}"))
      .build()
    {
      Ok(pool) => Some(Arc::new(pool)),
      Err(error) => {
        tracing::warn!(%error, "the slot's feed pool could not be built; each run's feed builds its own");
        None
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
}
