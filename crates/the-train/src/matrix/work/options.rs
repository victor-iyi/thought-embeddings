//! What a worker is told and what it reports: [`WorkOptions`], [`WorkOutcome`], and the steering a test hands in.

#[cfg(feature = "testing")]
use std::time::Duration;

use serde::{Deserialize, Serialize};
use the_store::Key;

use crate::lifecycle::Lifecycle;
use crate::matrix::ArenaTally;
use crate::recipe::Exec;

/// How one worker works.
#[derive(Clone, Debug)]
pub struct WorkOptions {
  /// Runs trained at once, each on its own thread; 0 is taken as 1.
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
  /// One slot, the local store only, the default exec settings, no evaluation, working as `owner`.
  #[must_use]
  pub fn new(owner: impl Into<String>) -> Self {
    Self {
      slots: 1,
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

/// What a worker is steered by: the claims' lifetime and an optional set-up of each lifecycle.
#[derive(Clone, Copy)]
pub(super) struct Steering<'s> {
  /// How long a claim lives unless renewed.
  pub(super) lifetime: std::time::Duration,
  /// The set-up a test hands in.
  pub(super) configure: Option<&'s Configure>,
}
