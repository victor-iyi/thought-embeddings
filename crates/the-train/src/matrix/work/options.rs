//! What a worker is told and what it reports: [`WorkOptions`], [`WorkOutcome`], how it overlaps its runs
//! ([`Overlap`]), and the steering a test hands in.

use std::time::Duration;

use std::sync::Arc;

use rayon::ThreadPool;
use serde::{Deserialize, Serialize};
use the_store::Key;

use crate::contrastive::{ContrastiveFit, Scorer};
use crate::lifecycle::Lifecycle;
use crate::matrix::{ArenaTally, Arenas};
use crate::recipe::Exec;

/// How one worker works.
#[derive(Clone, Debug)]
pub struct WorkOptions {
  /// Runs trained at once, each on its own thread, in place of `exec.slots`; 0 follows `exec.slots`, whose `auto`
  /// starts at one run and adds slots once, from the device reading taken after the first run trained here.
  pub slots: usize,
  /// Whether the worker works through the tier its store was opened with ([`Store::remote`]): finished runs and
  /// inputs are looked for there, runs are claimed there, and segments, states and records are pushed there.
  ///
  /// [`Store::remote`]: the_store::Store::remote
  pub remote: bool,
  /// The worker's name on the tier: its claims' owner, and the seed of its own walk where the tier keeps no
  /// claims. Never empty.
  pub owner: String,
  /// How each run executes; never part of a key.
  pub exec: Exec,
  /// Whether each finished run is evaluated on its held-out subject at once.
  pub evaluate: bool,
}

impl WorkOptions {
  /// The recipe's slots, the local store only, the default exec settings, no evaluation, working as `owner`.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::matrix::WorkOptions;
  /// use the_train::recipe::Slots;
  ///
  /// let options = WorkOptions::new("this-machine");
  ///
  /// assert_eq!(options.slots, 0, "no count in place of the recipe's");
  /// assert_eq!(options.exec.slots, Slots::Auto);
  /// ```
  #[must_use]
  pub fn new(owner: impl Into<String>) -> Self {
    Self {
      slots: 0,
      remote: false,
      owner: owner.into(),
      exec: Exec::default(),
      evaluate: false,
    }
  }
}

/// What one worker did with each run of its walk.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkOutcome {
  /// Runs it trained to their record.
  pub finished: Vec<Key>,
  /// Runs whose record existed here or on the tier: no work.
  pub hits: Vec<Key>,
  /// Runs another process held (a local lock) or another worker claimed (a live claim on the tier).
  pub skipped_busy: Vec<Key>,
  /// Runs another worker sealed or finished first: this worker stopped them and moved on.
  pub superseded: Vec<Key>,
  /// The run a stop ended the walk at.
  pub stopped: Option<Key>,
  /// Runs that ended failed, with why: never started again by the same call.
  pub failed: Vec<(Key, String)>,
  /// Runs refused before any work because this store's copy of an inexact input is not the plan's, with why.
  pub refused: Vec<(Key, String)>,
  /// Finished runs whose record is in this store but could not be pushed to the tier: other machines do not see
  /// them finished until a worker started on this store again pushes them.
  #[serde(default)]
  pub unpushed: Vec<Key>,
  /// How the runs' resident arenas were had: built, shared between runs of one fold, or built for one run alone.
  #[serde(default)]
  pub arenas: ArenaTally,
  /// The slots it started: the first count, raised once by `auto`. Not how many runs trained at once: a slot that
  /// found nothing left to pick trained none.
  #[serde(default)]
  pub slots: usize,
}

/// How a worker overlaps the runs it trains; never part of a key, and every setting gives the same results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Overlap {
  /// Scoring, the report, the uploader's drain, the record's push, the flush and the claim release run on a tail
  /// thread per slot.
  pub tail: bool,
  /// With one slot, the next run's host work is prepared on a thread of its own while this one trains.
  pub prepare: bool,
  /// With one slot, the slot builds the next run's model and leases its arena while this run's last held-out read is
  /// queued.
  pub uploads: bool,
  /// How long the tail sleeps before each job: zero, except in a test that slows the tail down.
  delay: Duration,
}

impl Default for Overlap {
  /// The tail and the run prepared one ahead on; the next run's uploads from the slot thread off.
  fn default() -> Self {
    Self {
      tail: true,
      prepare: true,
      uploads: false,
      delay: Duration::ZERO,
    }
  }
}

impl Overlap {
  /// How long the tail sleeps before each job.
  pub(super) const fn tail_delay(&self) -> Duration {
    self.delay
  }
}

#[cfg(feature = "testing")]
impl Overlap {
  /// Every overlap off: a worker that runs each step of a run after the one before it, on its slot's thread.
  #[must_use]
  pub const fn none() -> Self {
    Self {
      tail: false,
      prepare: false,
      uploads: false,
      delay: Duration::ZERO,
    }
  }

  /// The same overlap, its tail sleeping `delay` before each job: a slow tail, for a test.
  #[must_use]
  pub const fn with_tail_delay(self, delay: Duration) -> Self {
    Self { delay, ..self }
  }
}

/// Sets up each run's lifecycle further; only a test build hands one in.
pub type Configure = dyn for<'x> Fn(Lifecycle<'x>) -> Lifecycle<'x> + Sync;

/// How a test steps into a worker: claims that live `lifetime`, and each run's lifecycle set up by `configure`.
#[cfg(feature = "testing")]
pub struct Steer<'s> {
  /// How long the worker's claims live unless renewed.
  pub lifetime: Duration,
  /// Sets up each run's lifecycle further (a cadence in units, a hook).
  pub configure: &'s Configure,
}

/// What a worker is steered by: the claims' lifetime, an optional set-up of each lifecycle, and its overlap.
#[derive(Clone, Copy)]
pub(super) struct Steering<'s> {
  /// How long a claim lives unless renewed.
  pub(super) lifetime: Duration,
  /// The set-up a test hands in.
  pub(super) configure: Option<&'s Configure>,
  /// How the worker overlaps its runs.
  pub(super) overlap: Overlap,
}

/// What a worker's slot hands a planned run beside its inputs: the worker's arenas, the slot's feed pool, and the
/// run's scorer when it was loaded ahead.
pub(crate) struct SlotParts<'p> {
  /// The worker's pool of resident arenas.
  pub(crate) arenas: &'p Arc<Arenas>,
  /// The slot's feed pool, shared by every run it trains; `None` gives each feed a pool of its own.
  pub(crate) pool: Option<&'p Arc<ThreadPool>>,
  /// The run's scorer, loaded while the run before it trained; `None` loads it when the program is built.
  pub(crate) scorer: Option<Scorer>,
  /// The run's program, built while the run before it read its last held-out batch; `None` builds it in the
  /// lifecycle.
  pub(crate) program: Option<ContrastiveFit>,
}
