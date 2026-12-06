//! One attempt: the record or the lock decide whether there is work; then the chain is reconciled, the newest state
//! that verifies is restored, and the attempt joins after the head. Every start takes this one path.

use std::time::Instant;

use serde_json::Value;
use the_runs::artifacts::{CURSOR, read_json};
use the_runs::attempt::{self as protocol, Begun};
use the_runs::control::{Control, Request};
use the_runs::event::{Event, Open, Origin, Phase};
use the_runs::journal::EventSink;
use the_runs::live::{Live, Opened, State};
use the_runs::pins;
use the_runs::segment::chain::{Chain, Joined, Restore};
use the_runs::upload::Uploader;
use the_store::{Artifact, Key, Store};

use super::drive::Ended;
use super::probe::Sampler;
use super::{
  Best, FinishedRun, Lifecycle, LifecycleError, Outcome, Program, RunCx, RunIdentity, Selection, Supersession,
  find_finished,
};
use crate::error::TrainError;

/// A segment this attempt sealed, as the record's lineage names it.
#[derive(Clone, Debug)]
pub(super) struct Sealed {
  /// Its ordinal.
  pub(super) ordinal: u64,
  /// Its key.
  pub(super) key: Key,
  /// Its output hash.
  pub(super) output: Key,
  /// The full state it names: key, output, unit.
  pub(super) state: (Key, Key, u64),
  /// The best state that rode along: key, output, unit.
  pub(super) best: Option<(Key, Key, u64)>,
  /// Why it was sealed.
  pub(super) why: the_runs::event::Why,
  /// The attempts whose lost tails it keeps.
  pub(super) lost: Vec<u32>,
}

/// An attempt in progress: everything the loop reads and moves.
pub(super) struct Attempt<'a> {
  /// The lifecycle's settings.
  pub(super) life: Lifecycle<'a>,
  /// Who the run is.
  pub(super) id: RunIdentity,
  /// The run's key.
  pub(super) key: Key,
  /// The store reads go through (with the tier, when there is one).
  pub(super) reading: Store,
  /// The run's lock.
  pub(super) live: Live,
  /// Where the attempt joined, and the next ordinal.
  pub(super) joined: Joined,
  /// The chain as the start found it, after reconciling.
  pub(super) chain: Chain,
  /// The state restored, if any.
  pub(super) restore: Option<Restore>,
  /// The journal.
  pub(super) sink: EventSink,
  /// Pushes to the tier.
  pub(super) uploader: Uploader,
  /// Pause, stop and seal requests.
  pub(super) control: Control,
  /// The device probe's thread.
  pub(super) sampler: Option<Sampler>,
  /// The program, once built.
  pub(super) program: Option<Box<dyn Program>>,
  /// Selection bookkeeping.
  pub(super) selection: Selection,
  /// Units done.
  pub(super) unit: u64,
  /// Units planned.
  pub(super) total: Option<u64>,
  /// A best not yet published: its unit, and its weights snapshot or the program's word that it keeps it.
  pub(super) pending_best: Option<(u64, Best)>,
  /// The newest full state.
  pub(super) last_state: Option<Artifact>,
  /// The segments this attempt sealed.
  pub(super) sealed: Vec<Sealed>,
  /// When the cadence was last met, and at which unit.
  pub(super) cadence_from: (Instant, u64),
  /// When the attempt started, and at which unit.
  pub(super) started: (Instant, u64),
  /// When the attempt started, milliseconds since the Unix epoch.
  pub(super) started_unix_ms: u64,
  /// The last control request answered.
  pub(super) ack: u64,
  /// When the heartbeat was last written.
  pub(super) beat_at: Option<Instant>,
  /// When the claim was last renewed.
  pub(super) renewed_at: Instant,
  /// A request the tier handed back with a renewal.
  pub(super) tier_request: Option<(the_runs::control::Request, the_runs::event::Origin)>,
  /// The claim's loss, once a renewal found it.
  pub(super) claim_lost: Option<Supersession>,
  /// Why the run stopped before its total, when patience ended it.
  pub(super) early: Option<Value>,
}

/// Runs one attempt of `id`'s run, or answers without one; with `defer`, the attempt's uploader comes back unclosed.
///
/// # Errors
///
/// As [`Lifecycle::run`].
pub(super) fn run(
  lifecycle: Lifecycle<'_>,
  id: RunIdentity,
  build: impl FnOnce(&mut RunCx<'_>) -> Result<Box<dyn Program>, TrainError>,
  defer: bool,
) -> Result<(Outcome, Option<Uploader>), TrainError> {
  let key = id.key();

  if let Some(found) = had(&lifecycle, &key)? {
    return Ok((Outcome::Hit(found), None));
  }

  let live = match Live::open(&lifecycle.store, &key)? {
    Opened::Mine(live) => live,
    Opened::Busy(holder) => return Ok((Outcome::Busy(holder), None)),
  };

  // The holder before may have finished between the look and the lock: its record is the answer.
  if let Some(found) = had(&lifecycle, &key)? {
    live.remove()?;

    return Ok((Outcome::Hit(found), None));
  }

  let mut attempt = Attempt::start(lifecycle, id, key, live)?;

  // An interrupt that lands while the program is built stops the run as any interrupt does. Once the token is set,
  // whatever ended the preparation is the interrupt's doing or moot: the next start prepares again from the same
  // chain and meets a real failure there.
  let ended = match attempt.prepare(build) {
    Ok(()) => attempt.drive(),
    Err(error) if attempt.life.cancel.is_cancelled() => attempt.stopped_unprepared(&error),
    Err(error) => Err(error),
  };

  attempt.end(ended, defer)
}

/// The run's record, when this store or its tier has it.
///
/// # Errors
///
/// The store's errors.
fn had(life: &Lifecycle<'_>, key: &Key) -> Result<Option<FinishedRun>, TrainError> {
  find_finished(&life.reading(), key)
}

impl<'a> Attempt<'a> {
  /// Joins the run's chain under the lock `live` proves, as every attempt does ([`protocol::begin`]: reconcile,
  /// restore, join, follow the pins, `open.json`, the journal and its `open` or `resume` lines); then hands the
  /// unpushed segments to the uploader and starts the control and the sampler.
  ///
  /// # Errors
  ///
  /// The errors of the chain, the pins, the live folder and the journal.
  fn start(mut lifecycle: Lifecycle<'a>, id: RunIdentity, key: Key, live: Live) -> Result<Self, TrainError> {
    let local = lifecycle.store.clone();
    let reading = lifecycle.reading();

    pins::opened(&local, &key, &id.bill)?;

    let open = |_: &Joined| Open {
      inputs: id.bill,
      pid: std::process::id(),
      ..id.open.clone()
    };
    let Begun {
      chain,
      restore,
      joined,
      sink,
      unit,
    } = protocol::begin(&reading, &local, &live, id.epoch, open)?;

    let uploader = Uploader::start(&reading, lifecycle.exec.tier_every);
    uploader.backlog(&chain.unpushed);

    let control = Control::new(&live, lifecycle.cancel.clone())?;
    let sampler = lifecycle.probe.take().and_then(Sampler::start);
    let selection = Selection::new(id.selection.clone());

    tracing::info!(
      run = %key,
      attempt = joined.attempt.number,
      restored = ?joined.attempt.restored.map(|parent| parent.unit),
      owner = ?lifecycle.remote.as_ref().map(|(_, owner)| owner),
      "train run started"
    );

    if let Some(on_open) = lifecycle.on_open.take() {
      on_open(&key);
    }

    Ok(Self {
      life: lifecycle,
      id,
      key,
      reading,
      live,
      joined,
      chain,
      restore,
      sink,
      uploader,
      control,
      sampler,
      program: None,
      selection,
      unit,
      total: None,
      pending_best: None,
      last_state: None,
      sealed: Vec::new(),
      cadence_from: (Instant::now(), unit),
      started: (Instant::now(), unit),
      started_unix_ms: the_store::now_unix_ms(),
      ack: 0,
      beat_at: None,
      renewed_at: Instant::now(),
      tier_request: None,
      claim_lost: None,
      early: None,
    })
  }

  /// Builds the program, puts back the restored state with the selection its cursor holds, and has the program get
  /// ready for its first slice.
  ///
  /// # Errors
  ///
  /// The program's errors, [`LifecycleError::Restored`] when it counts another unit than the state holds, and
  /// [`LifecycleError::Cursor`] for a cursor whose selection does not read.
  fn prepare(
    &mut self,
    build: impl FnOnce(&mut RunCx<'_>) -> Result<Box<dyn Program>, TrainError>,
  ) -> Result<(), TrainError> {
    let mut cx = RunCx {
      compute: self.life.compute,
      cancel: self.life.cancel,
      events: &mut self.sink,
      store: &self.life.store,
    };
    let mut program = build(&mut cx)?;

    if let Some(restore) = &self.restore {
      program.restore(&restore.state)?;

      let cursor: Value = read_json(&restore.state, CURSOR)?;

      if let Some(selection) = cursor.get("selection") {
        self.selection = Selection::from_cursor(self.id.selection.clone(), selection)?;
      }

      self.last_state = Some(restore.state.clone());
    }

    let info = program.info();

    if info.done != self.unit {
      return Err(
        LifecycleError::Restored {
          state: self.unit,
          program: info.done,
        }
        .into(),
      );
    }

    let mut cx = RunCx {
      compute: self.life.compute,
      cancel: self.life.cancel,
      events: &mut self.sink,
      store: &self.life.store,
    };
    program.ready(&mut cx)?;

    self.total = info.total;
    self.program = Some(program);
    self.sink.emit(
      self.unit,
      Event::Phase {
        phase: Phase::Train,
        detail: serde_json::Map::new(),
      },
    )?;

    Ok(())
  }

  /// Answers an interrupt that ended [`Attempt::prepare`]: a `control` line and a note saying nothing was trained,
  /// and the heartbeat in state `stopped`. No state or segment is sealed, since no update was made.
  ///
  /// # Errors
  ///
  /// The errors of the journal and the heartbeat.
  fn stopped_unprepared(&mut self, error: &TrainError) -> Result<Ended, TrainError> {
    tracing::info!(run = %self.key, %error, "interrupted while the run prepared: stopped before the first update");

    let from = Origin::Signal;

    self.sink.emit(
      self.unit,
      Event::Control {
        request: Request::Stop,
        from,
        state: State::Stopped,
      },
    )?;
    self.sink.emit(
      self.unit,
      Event::Note {
        text: "stopped while the run prepared, before this attempt's first update: nothing new was kept".to_owned(),
      },
    )?;
    self.heartbeat(State::Stopped, true)?;

    Ok(Ended::Stopped { from, kept: false })
  }

  /// The program, once built.
  ///
  /// # Errors
  ///
  /// [`LifecycleError::Unbuilt`] before [`Attempt::prepare`] built it.
  pub(super) fn program(&mut self) -> Result<&mut Box<dyn Program>, LifecycleError> {
    self.program.as_mut().ok_or(LifecycleError::Unbuilt)
  }
}
