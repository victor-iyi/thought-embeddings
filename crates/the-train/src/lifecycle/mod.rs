//! A run's lifecycle: one loop, the same for every program, that drives a [`Program`] from its first unit to its
//! record, or to a pause, a stop or a crash, and joins the run's chain again on the next start.
//!
//! The lifecycle knows units, a budget, a boundary, a snapshot, events and one selection value per card. It never
//! sees a batch, a loss, a model, an optimiser or a tensor. It runs outside any store producer: it publishes a state,
//! then the segment that names it, each in the moment its write takes.
//!
//! | Step | What it does |
//! | --- | --- |
//! | Start | the record exists: [`Outcome::Hit`]; the lock is held: [`Outcome::Busy`]; else reconcile the chain, restore the newest state that verifies, join after the head |
//! | Loop | `advance` in slices of at most 250 ms; evaluate at a selection boundary; publish a state and seal a segment on the cadence, on a request, on pause and stop |
//! | End | publish the end state with the best riding along, freeze selection, publish `train.run`, move the pins, remove the live folder |

mod attempt;
mod drive;
mod probe;
mod program;
mod record;
mod seal;
mod selection;
#[cfg(test)]
mod tests;
mod uploads;

use std::time::Duration;

use the_compute::Compute;
use the_runs::artifacts::RUN_KIND;
use the_runs::claims::Claimer;
use the_runs::event::{Open, Origin, Why};
use the_runs::live::Holder;
use the_runs::probe::Probe;
use the_store::{Artifact, Cancel, Key, Recipe, Store};

pub use program::{Best, Boundary, Budget, Program, ProgramInfo, Progress, RunCx, Scored, Snapshot, StatePart, Unit};
pub use selection::{Selection, SelectionRule};
pub use uploads::OpenUploads;

use crate::error::TrainError;
use crate::recipe::Exec;

/// The longest slice: control answers within one slice plus one unit.
pub const SLICE: Duration = Duration::from_millis(250);

/// How long a run waits at its end for the uploader to push what it was handed, before it reads whether it lost.
pub const LAST_UPLOAD: Duration = Duration::from_secs(30);

/// The field of every state's card that says whether the host evaluates the finished run on its held-out subject.
///
/// # Examples
///
/// ```
/// use the_train::lifecycle::EVALUATE_FIELD;
///
/// let card = serde_json::json!({ "unit": 3, EVALUATE_FIELD: false });
///
/// assert_eq!(card[EVALUATE_FIELD], false, "this run's start asked for no held-out evaluation");
/// ```
pub const EVALUATE_FIELD: &str = "evaluate";

/// The errors of the `lifecycle` module.
///
/// # Examples
///
/// ```
/// use the_train::lifecycle::LifecycleError;
///
/// let error = LifecycleError::WentBack { before: 5, after: 3 };
///
/// assert_eq!(error.to_string(), "the program went back from unit 5 to unit 3; units done never go down");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum LifecycleError {
  /// A cursor's selection does not read or does not serialise.
  #[error("the cursor of a state holds a selection that does not read: {0}")]
  Cursor(String),
  /// The program restored a state but counts another unit than the state holds.
  #[error("the program restored the state of unit {state}, but says it has done {program} units")]
  Restored {
    /// The unit the state holds.
    state: u64,
    /// The unit the program says it is at.
    program: u64,
  },
  /// The program went back: a slice reported fewer units done than before it.
  #[error("the program went back from unit {before} to unit {after}; units done never go down")]
  WentBack {
    /// Units done before the slice.
    before: u64,
    /// Units done after it.
    after: u64,
  },
  /// The run's recipe cannot be written as `recipe.toml`.
  #[error("the run's recipe cannot be written as TOML: {0}")]
  RecipeToml(String),
  /// A state the record needs cannot be had from the store.
  #[error("state {0}, which the run's record needs, is not in this store")]
  MissingState(Key),
  /// A segment of the chain cannot be had from the store.
  #[error("segment {0} of the run's chain is not in this store")]
  MissingSegment(Key),
  /// The loop asked for the program before it was built.
  #[error("the program was asked for before it was built")]
  Unbuilt,
  /// A program cannot read a state it is handed.
  #[error("the program cannot read state {key}: {reason}")]
  Unreadable {
    /// The state.
    key: Key,
    /// What is wrong.
    reason: String,
  },
  /// A best the program said it kept on its device was not handed back at the seal.
  #[error("the best of unit {unit} was kept on the device, but the program did not hand it back at the seal")]
  BestLost {
    /// The unit the best was found at.
    unit: u64,
  },
  /// The artifact under a run's key is not a run's record.
  #[error("artifact {key} is a `{kind}`, not a run's record")]
  NotARecord {
    /// The key asked for.
    key: Key,
    /// The kind the artifact is.
    kind: String,
  },
}

/// Who and what a run is, as its caller computed it before anything existed.
#[derive(Clone, Debug)]
pub struct RunIdentity {
  /// The run's keyed recipe: its key is the run's key, `K_run`.
  pub recipe: Recipe,
  /// The bill of inputs, published.
  pub bill: Key,
  /// The `open` event's content; the lifecycle fills in the run's key, the attempt's number and id, and its pid.
  pub open: Open,
  /// What every state's card and the record's card start from: run, experiment, arm, dataset, build, device.
  pub card: serde_json::Value,
  /// The numerics epoch the run is keyed under.
  pub epoch: &'static str,
  /// How the run selects.
  pub selection: SelectionRule,
}

impl RunIdentity {
  /// The run's key.
  #[must_use]
  pub fn key(&self) -> Key {
    self.recipe.key()
  }
}

/// A finished, published run; the only thing a held-out evaluation accepts.
///
/// Only the lifecycle makes one, from a record it published or found:
///
/// ```compile_fail,E0451
/// fn forge(key: the_store::Key, artifact: the_store::Artifact) -> the_train::lifecycle::FinishedRun {
///   the_train::lifecycle::FinishedRun { key, artifact }
/// }
/// ```
#[derive(Clone, Debug)]
pub struct FinishedRun {
  /// The run's key.
  key: Key,
  /// The record.
  artifact: Artifact,
}

impl FinishedRun {
  /// The run's key, which is the record's.
  #[must_use]
  pub fn key(&self) -> Key {
    self.key
  }

  /// The record.
  #[must_use]
  pub fn artifact(&self) -> &Artifact {
    &self.artifact
  }
}

/// Why an attempt stopped as superseded: another writer holds what it would have written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Supersession {
  /// The uploader found another output on the tier for a segment or the record.
  Uploaded(the_runs::upload::Superseded),
  /// Another writer sealed this ordinal after the same segment in this store.
  Sealed {
    /// The ordinal both sealed.
    ordinal: u64,
    /// The segment's key.
    key: Key,
    /// The output the other writer published.
    theirs: Key,
  },
  /// The run's claim on the tier is someone else's now.
  ClaimLost {
    /// Who holds it, when the tier says.
    holder: Option<String>,
  },
}

/// How a call to [`Lifecycle::run`] (or [`Lifecycle::run_deferred`]) ended.
#[derive(Clone, Debug)]
pub enum Outcome {
  /// The record existed: no work was done.
  Hit(FinishedRun),
  /// Another process on this machine holds the run.
  Busy(Holder),
  /// The run finished and its record is published.
  Finished(FinishedRun),
  /// A stop was asked (a request, or the first interrupt) and the process left. The same call continues it.
  Stopped {
    /// The units done: the unit of the state this attempt kept, or of the state it began from when it kept none.
    unit: u64,
    /// Who asked.
    from: Origin,
    /// Whether this attempt published a state and a segment at `unit`. False for an interrupt while the run
    /// prepared, before this attempt's first update: nothing new was kept, and at `unit` 0 nothing at all.
    kept: bool,
  },
  /// Another writer won a race this attempt lost; nothing wrong was published. The same call joins the winner's
  /// chain.
  Superseded(Supersession),
}

impl Outcome {
  /// Why a host refuses this outcome of `run`, in words: another process holds the run, or another writer won;
  /// `None` for an outcome that is not a refusal.
  #[must_use]
  pub fn refusal(&self, run: &Key) -> Option<String> {
    match self {
      Self::Busy(holder) => Some(format!(
        "run {run} is held by another process (pid {:?} on {:?}): it is training now",
        holder.pid, holder.host
      )),
      Self::Superseded(why) => Some(format!(
        "run {run} was superseded ({why:?}): another writer published first and nothing of this attempt was kept; \
         run it again to join its chain"
      )),
      Self::Hit(_) | Self::Finished(_) | Self::Stopped { .. } => None,
    }
  }
}

/// A place in the loop where a test can step in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Point {
  /// The attempt joined its chain and restored what it could; nothing has been done yet.
  Started,
  /// A best's `Weights` state was published; the full state it rides with is not.
  BestPublished {
    /// The unit the best holds.
    unit: u64,
  },
  /// A full state was published; the segment that names it is not.
  StatePublished {
    /// The unit it holds.
    unit: u64,
    /// Why it was published.
    why: Why,
  },
  /// A segment was published and the pins moved.
  Sealed {
    /// Its ordinal.
    ordinal: u64,
  },
}

/// What a test runs at each [`Point`]; an error ends the run there, as a failure would.
pub type Hook<'a> = Box<dyn FnMut(Point) -> Result<(), TrainError> + Send + 'a>;

/// What a host runs once, with the run's key, when an attempt has opened the run: from then on the run reads by that
/// key.
pub type OnOpen<'a> = Box<dyn FnOnce(&Key) + Send + 'a>;

/// Drives one program to the end, or to a stop. Knows units, states and events; never a batch, a loss or a tensor.
pub struct Lifecycle<'a> {
  /// The store, without its tier: every publish goes here.
  store: Store,
  /// The store with its tier, which walks, fetches and uploads, and the owner the run is worked for.
  remote: Option<(&'a Store, String)>,
  /// The run's claim on the tier, renewed between slices.
  claimer: Option<Claimer<'a>>,
  /// How the run executes.
  exec: &'a Exec,
  /// The device, for a program that uses one.
  compute: Option<&'a Compute>,
  /// The process's interrupt: a set `Cancel` is a stop.
  cancel: &'a Cancel,
  /// The device probe, sampled once a second.
  probe: Option<Box<dyn Probe>>,
  /// How often a state is published.
  cadence: Duration,
  /// Units between two cadence states, beside the time; only a test build sets it.
  cadence_units: Option<u64>,
  /// What a test runs at each point; only a test build can set one.
  hook: Option<Hook<'a>>,
  /// What runs once the attempt has opened the run.
  on_open: Option<OnOpen<'a>>,
  /// Whether the host evaluates the finished run on its held-out subject, as every state records it.
  evaluate: bool,
}

impl std::fmt::Debug for Lifecycle<'_> {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Lifecycle")
      .field("store", &self.store.root())
      .field("remote", &self.remote.as_ref().map(|(_, owner)| owner))
      .field("cadence", &self.cadence)
      .field("probe", &self.probe.is_some())
      .field("evaluate", &self.evaluate)
      .finish_non_exhaustive()
  }
}

impl<'a> Lifecycle<'a> {
  /// A lifecycle that publishes into `store` (its tier, if any, is left alone), executes as `exec` says and stops
  /// when `cancel` is set.
  #[must_use]
  pub fn new(store: &'a Store, exec: &'a Exec, cancel: &'a Cancel) -> Self {
    Self {
      store: store.without_tier(),
      remote: None,
      claimer: None,
      exec,
      compute: None,
      cancel,
      probe: None,
      cadence: Duration::from_secs(exec.checkpoint.secs),
      cadence_units: None,
      hook: None,
      on_open: None,
      evaluate: true,
    }
  }

  /// Samples `probe` once a second into the run's system stream.
  #[must_use]
  pub fn with_probe(mut self, probe: Box<dyn Probe>) -> Self {
    self.probe = Some(probe);

    self
  }

  /// Walks and fetches through `remote`, a store with a tier, and hands every segment and the states the exec
  /// settings name to an uploader that pushes them there, working for `owner`.
  #[must_use]
  pub fn with_remote(mut self, remote: &'a Store, owner: &str) -> Self {
    self.remote = Some((remote, owner.to_owned()));

    self
  }

  /// Renews the run's claim between slices: a lost claim stops the run as superseded, and a request left on the
  /// tier is answered as a local one.
  #[must_use]
  pub fn with_claim(mut self, claimer: Claimer<'a>) -> Self {
    self.claimer = Some(claimer);

    self
  }

  /// Hands `compute` to the program through [`RunCx::compute`].
  #[must_use]
  pub fn with_compute(mut self, compute: &'a Compute) -> Self {
    self.compute = Some(compute);

    self
  }

  /// Publishes a state this often, in place of `exec.checkpoint.secs`.
  #[must_use]
  pub fn with_cadence(mut self, cadence: Duration) -> Self {
    self.cadence = cadence;

    self
  }

  /// Also publishes a state every `units` units, so a test's segments fall at the same units on any machine.
  #[cfg(feature = "testing")]
  #[must_use]
  pub fn with_unit_cadence(mut self, units: u64) -> Self {
    self.cadence_units = Some(units.max(1));

    self
  }

  /// Runs `on_open` once an attempt has opened the run (its lock, its pins and its journal written), before anything
  /// trains; a run the store already holds, or that another process holds, opens no attempt and never calls it.
  #[must_use]
  pub fn with_on_open(mut self, on_open: OnOpen<'a>) -> Self {
    self.on_open = Some(on_open);

    self
  }

  /// Records in every state this attempt publishes whether the host evaluates the finished run on its held-out
  /// subject (true unless set), so a later start from a state does as this one does.
  ///
  /// The lifecycle never evaluates: the choice is the host's, read back with [`crate::host::resumable`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Cancel, Store};
  /// use the_train::Exec;
  /// use the_train::lifecycle::Lifecycle;
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let (exec, cancel) = (Exec::default(), Cancel::new());
  ///
  /// // A start given `--no-eval`: every state it seals records the skip, so a resume skips it too.
  /// let lifecycle = Lifecycle::new(&store, &exec, &cancel).with_evaluate(false);
  ///
  /// assert!(format!("{lifecycle:?}").contains("evaluate: false"));
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn with_evaluate(mut self, evaluate: bool) -> Self {
    self.evaluate = evaluate;

    self
  }

  /// Runs `hook` at every [`Point`] of the loop.
  #[cfg(feature = "testing")]
  #[must_use]
  pub fn with_hook(mut self, hook: Hook<'a>) -> Self {
    self.hook = Some(hook);

    self
  }

  /// Runs `build`'s program under `run`'s key: the one path for a first start, a resume, a start after `the runs
  /// rm` and a takeover.
  ///
  /// # Errors
  ///
  /// The errors of the store, the run's writers and the program. A failure after the attempt started is written as
  /// an `end` line in state `failed` first; the same call continues the run from its last segment.
  pub fn run(
    self,
    run: RunIdentity,
    build: impl FnOnce(&mut RunCx<'_>) -> Result<Box<dyn Program>, TrainError>,
  ) -> Result<Outcome, TrainError> {
    let (outcome, uploads) = self.run_deferred(run, build)?;

    if let Some(uploads) = uploads {
      uploads.close_now();
    }

    Ok(outcome)
  }

  /// As [`run`](Self::run), but the run's uploader comes back unclosed beside the outcome, for the caller to drain:
  /// everything else an attempt does at its end (the record's last wait for the tier, the journal, the live folder)
  /// is done before it returns. A caller releases the run's claim only after [`OpenUploads::close`].
  ///
  /// # Errors
  ///
  /// As [`run`](Self::run); on an error the uploader is closed before it returns.
  pub fn run_deferred(
    self,
    run: RunIdentity,
    build: impl FnOnce(&mut RunCx<'_>) -> Result<Box<dyn Program>, TrainError>,
  ) -> Result<(Outcome, Option<OpenUploads>), TrainError> {
    let (outcome, uploader) = attempt::run(self, run, build, true)?;

    Ok((outcome, uploader.map(OpenUploads::new)))
  }

  /// Runs the hook at `point`, when there is one.
  ///
  /// # Errors
  ///
  /// The hook's own.
  fn at(&mut self, point: Point) -> Result<(), TrainError> {
    match self.hook.as_mut() {
      Some(hook) => hook(point),
      None => Ok(()),
    }
  }

  /// The store reads go through: the one with the tier when there is one.
  fn reading(&self) -> Store {
    self
      .remote
      .as_ref()
      .map_or_else(|| self.store.clone(), |(remote, _)| (*remote).clone())
  }
}

/// A finished run made from its record.
pub(crate) fn finished(key: Key, artifact: Artifact) -> FinishedRun {
  FinishedRun { key, artifact }
}

/// The finished run whose key is `key`, when `store` (or its tier) holds its record: the test a run's start makes
/// before it does any work, so a run this finds is one a start would answer as a hit.
///
/// `None` when the store holds nothing under `key`.
///
/// # Errors
///
/// [`LifecycleError::NotARecord`] when the artifact under `key` is not a run's record, and the store's errors.
///
/// # Examples
///
/// ```
/// use the_store::{Key, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let key: Key = "0".repeat(64).parse()?;
///
/// assert!(the_train::lifecycle::find_finished(&store, &key)?.is_none(), "an empty store holds no run");
/// # Ok(())
/// # }
/// ```
pub fn find_finished(store: &Store, key: &Key) -> Result<Option<FinishedRun>, TrainError> {
  let Some(record) = store.get(key)? else {
    return Ok(None);
  };

  if record.manifest.recipe.kind != RUN_KIND {
    return Err(
      LifecycleError::NotARecord {
        key: *key,
        kind: record.manifest.recipe.kind.clone(),
      }
      .into(),
    );
  }

  Ok(Some(finished(*key, record)))
}
