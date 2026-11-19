//! One attempt of a synthetic run, begun and sealed through [`crate::attempt`] as a trainer's are; units of work,
//! scores and states through the crate's own writers.
//!
//! [`Attempting`] is what [`run`](super::run) drives; [`Attempt`] is the same attempt handed to a test that plays a
//! trainer: it works, seals, answers control requests and writes its heartbeat while a reader watches.

use std::collections::BTreeMap;

use serde_json::json;
use serde_json::value::RawValue;
use the_store::{Artifact, Key, Store};

use super::{Ending, Synthetic, card, scorecard};
use crate::artifacts::{CURSOR, StatePart, publish_state};
use crate::attempt::{self, Seal};
use crate::control::Request;
use crate::error::RunsError;
use crate::event::{Event, Fold, Host, Open, Origin, Purpose, SCHEMA, ScalarName, Why};
use crate::journal::EventSink;
use crate::live::{Live, Opened, State, Status, host_name, now_unix_ms};
use crate::probe::SystemSample;
use crate::segment::Joined;

/// The device every synthetic run names.
pub(super) const DEVICE: &str = "synthetic:0";

/// The text encoder a spec with `unverified_text` names; its `parity` is `null`: the gate has not passed.
const TEXT_ENCODER: &str = "synthetic-text";

/// An attempt in progress.
pub(super) struct Attempting {
  /// The store, with no tier.
  store: Store,
  /// What the run is.
  spec: Synthetic,
  /// The run's key.
  pub(super) run: Key,
  /// The run's lock.
  pub(super) live: Live,
  /// Where it joined, and the next ordinal.
  pub(super) joined: Joined,
  /// Its journal.
  pub(super) sink: EventSink,
  /// Units done.
  pub(super) unit: u64,
  /// The newest full state.
  pub(super) state: Option<Artifact>,
  /// The newest segment.
  pub(super) segment: Option<Artifact>,
  /// When the attempt started.
  pub(super) started_unix_ms: u64,
}

impl Attempting {
  /// Starts an attempt of `run`, whose bill is `bill`, in `store` (with no tier).
  ///
  /// # Errors
  ///
  /// [`RunsError::LiveRun`] when the run is held, and the errors of the chain, the pins, the live folder and the
  /// journal.
  pub(super) fn start(store: Store, spec: Synthetic, run: Key, bill: Key) -> Result<Self, RunsError> {
    let Opened::Mine(live) = Live::open(&store, &run)? else {
      return Err(RunsError::LiveRun { run });
    };

    // The reader numbers the live journal's lines by `open.json`'s attempt: every start names its own.
    let begun = attempt::begin(&store, &store, &live, &spec.epoch, |joined| {
      open(&spec, run, bill, joined)
    })?;

    Ok(Self {
      store,
      spec,
      run,
      live,
      joined: begun.joined,
      sink: begun.sink,
      unit: begun.unit,
      state: begun.restore.map(|restore| restore.state),
      segment: None,
      started_unix_ms: now_unix_ms(),
    })
  }

  /// Works up to unit `to`: one scalars line per unit.
  ///
  /// # Errors
  ///
  /// The journal's errors.
  #[expect(
    clippy::cast_precision_loss,
    reason = "the units of a synthetic run are far below 2^52"
  )]
  pub(super) fn work(&mut self, to: u64) -> Result<(), RunsError> {
    let loss = ScalarName::new("loss/total")?;
    let lr = ScalarName::new("lr")?;

    for unit in self.unit + 1..=to {
      let values = BTreeMap::from([(loss.clone(), 1.0 / (unit as f64 + 1.0)), (lr.clone(), 1e-3)]);
      self.sink.emit(unit, Event::Scalars { epoch: None, v: values })?;
    }

    self.unit = self.unit.max(to);

    Ok(())
  }

  /// Writes the run's one score, with the committed card, and the selection it fed, naming the metric it read.
  ///
  /// # Errors
  ///
  /// The journal's errors, and [`RunsError::Card`] for a card that does not read.
  pub(super) fn score(&mut self) -> Result<(), RunsError> {
    let card = RawValue::from_string(card().to_owned()).map_err(|error| RunsError::Card(error.to_string()))?;
    let scorecard = scorecard();

    let of = self
      .sink
      .score(self.unit, Purpose::Selection, "synthetic", scorecard, card)?;
    self.sink.emit(
      self.unit,
      Event::Selection {
        of,
        scorecard,
        value: super::SELECTION_VALUE,
        best: true,
        metric: Some(json!({ "metric": super::SELECTION_METRIC })),
      },
    )?;

    Ok(())
  }

  /// Seals the open stretch, `why`, after a full state at the current unit when `with_state`.
  ///
  /// # Errors
  ///
  /// The errors of the writers and the pins.
  pub(super) fn seal(&mut self, why: Why, with_state: bool) -> Result<(), RunsError> {
    let state = if with_state {
      let unit = self.unit;
      let files = vec![
        ("model.bpk".to_owned(), unit.to_le_bytes().to_vec()),
        ("optim.bpk".to_owned(), (unit * 2).to_le_bytes().to_vec()),
        (
          CURSOR.to_owned(),
          json!({ "units": { "done": unit } }).to_string().into_bytes(),
        ),
      ];
      let card = json!({ "run": self.run, "unit": unit, "attempt": self.joined.attempt });
      let (state, _) = publish_state(
        &self.store,
        &self.run,
        unit,
        &self.joined.attempt,
        StatePart::Full,
        &self.spec.epoch,
        files,
        &card,
      )?;

      self.sink.emit(
        unit,
        Event::State {
          state: state.manifest.key,
          output: state.manifest.output,
          weights: state.manifest.output,
          unit,
          part: StatePart::Full,
          bytes: state.manifest.total_bytes(),
          wall_ms: 0,
          why,
        },
      )?;

      Some(state)
    } else {
      None
    };

    let seal = Seal {
      why,
      unit: self.unit,
      state: state.as_ref(),
      best: None,
      keep: self.spec.keep,
    };
    let sealed = attempt::seal(&self.store, &mut self.joined, &mut self.sink, &self.spec.epoch, &seal)?;
    let segment = sealed.segment;

    self.segment = Some(segment);

    if state.is_some() {
      self.state = state;
    }

    Ok(())
  }

  /// The heartbeat of this attempt in `state`, acknowledging no request.
  #[expect(
    clippy::cast_precision_loss,
    reason = "the units of a synthetic run are far below 2^52"
  )]
  pub(super) fn status(&self, state: State) -> Status {
    Status {
      state,
      units: self.unit,
      total: Some(self.spec.total()),
      rate: Some(1.0),
      eta_s: Some(self.spec.total().saturating_sub(self.unit) as f64),
      heartbeat: now_unix_ms(),
      segment: self.segment.as_ref().map(|segment| segment.manifest.key),
      state_key: self.state.as_ref().map(|state| state.manifest.key),
      control_ack: 0,
      pid: std::process::id(),
      host: host_name().to_owned(),
      device: Some(DEVICE.to_owned()),
    }
  }

  /// What `spec` describes, as this attempt holds it.
  pub(super) fn spec(&self) -> &Synthetic {
    &self.spec
  }
}

/// A live attempt of a synthetic run, for a test that plays the trainer while a reader or a server watches.
///
/// [`Attempt::start`] writes the run as one that crashed, then starts a new attempt of it, as `the train resume`
/// would: the same lock, reconcile, restore, join, pin moves and `open.json` as every start. Every line it writes is
/// flushed before the call returns, so a reader sees it at once. The lock is held until the attempt is dropped.
///
/// # Examples
///
/// ```
/// use the_runs::event::Why;
/// use the_runs::live::State;
/// use the_runs::testing::{Attempt, Synthetic};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
///
/// let mut attempt = Attempt::start(&store, &Synthetic::default())?;
/// attempt.work(3)?;
/// attempt.seal(Why::Cadence)?;
/// attempt.live().write_status(&attempt.status(State::Running))?;
///
/// let listed = the_runs::list(&store)?;
///
/// assert_eq!((listed[0].key, listed[0].state), (attempt.run(), State::Running));
/// # Ok(())
/// # }
/// ```
pub struct Attempt {
  /// The attempt.
  inner: Attempting,
}

impl Attempt {
  /// Writes `spec` as a run that crashed (its ending is ignored), then starts a new attempt of it.
  ///
  /// # Errors
  ///
  /// [`RunsError::LiveRun`] when the run is held, and the errors of the crate's writers.
  pub fn start(store: &Store, spec: &Synthetic) -> Result<Self, RunsError> {
    let crashed = Synthetic {
      ending: Ending::Stale,
      ..spec.clone()
    };
    let run = super::run(store, &crashed)?;
    let local = store.without_tier();
    let bill = super::bill(&local, spec)?;

    let inner = Attempting::start(local, crashed, run, bill)?;
    inner.sink.flush()?;

    Ok(Self { inner })
  }

  /// Starts one more attempt of `spec`'s run, written already (by [`Attempt::start`], say) and left by an attempt
  /// that crashed: nothing is written before the new attempt begins.
  ///
  /// # Errors
  ///
  /// [`RunsError::LiveRun`] when the run is held, and the errors of the crate's writers.
  pub fn resume(store: &Store, spec: &Synthetic) -> Result<Self, RunsError> {
    let crashed = Synthetic {
      ending: Ending::Stale,
      ..spec.clone()
    };
    let run = super::key(spec)?;
    let local = store.without_tier();
    let bill = super::bill(&local, spec)?;

    let inner = Attempting::start(local, crashed, run, bill)?;
    inner.sink.flush()?;

    Ok(Self { inner })
  }

  /// Finishes the run as a synthetic run finishes: an `end` line, the last segment sealed with a full state, the
  /// record from the chain's segments, the pins, the live folder removed and the report. Returns the run's key.
  ///
  /// # Errors
  ///
  /// The errors of the crate's writers.
  pub fn finish(self) -> Result<Key, RunsError> {
    let mut inner = self.inner;
    let run = inner.run;
    let store = inner.store.clone();

    inner.spec.ending = Ending::Finished;
    super::ending::end(&store, &inner.spec.clone(), inner)?;

    Ok(run)
  }

  /// Works `units` more units: one scalars line each.
  ///
  /// # Errors
  ///
  /// The journal's errors.
  pub fn work(&mut self, units: u64) -> Result<(), RunsError> {
    let to = self.inner.unit + units;
    self.inner.work(to)?;

    self.inner.sink.flush()
  }

  /// Publishes a full state, seals the open stretch into a segment after it, and moves the pins.
  ///
  /// # Errors
  ///
  /// The errors of the writers and the pins.
  pub fn seal(&mut self, why: Why) -> Result<(), RunsError> {
    self.inner.seal(why, true)?;

    self.inner.sink.flush()
  }

  /// Answers `request`, which came `from` there, as a trainer does: a `control` line says what is done, then a pause
  /// or a stop seals with a state, and a seal seals. Returns the state the run is now in.
  ///
  /// # Errors
  ///
  /// The errors of the writers and the pins.
  pub fn answer(&mut self, request: Request, from: Origin) -> Result<State, RunsError> {
    let (state, why) = match request {
      Request::Pause => (State::Paused, Some(Why::Pause)),
      Request::Stop => (State::Stopped, Some(Why::Stop)),
      Request::Seal => (State::Running, Some(Why::Request)),
      Request::Resume => (State::Running, None),
    };

    self
      .inner
      .sink
      .emit(self.inner.unit, Event::Control { request, from, state })?;

    if let Some(why) = why {
      self.inner.seal(why, true)?;
    }

    self.inner.sink.flush()?;

    Ok(state)
  }

  /// Queues one system sample into the live folder's system file.
  ///
  /// # Errors
  ///
  /// The journal's errors.
  pub fn sample(&mut self, sample: &SystemSample) -> Result<(), RunsError> {
    self.inner.sink.system(sample)?;

    self.inner.sink.flush()
  }

  /// The heartbeat to write in `state`: units, the newest segment and state, this process; it acknowledges no
  /// request (set `control_ack` to the control file's `seen`).
  #[must_use]
  pub fn status(&self, state: State) -> Status {
    self.inner.status(state)
  }

  /// The run's lock and live folder, for [`Control::new`](crate::control::Control::new) and
  /// [`Live::write_status`].
  #[must_use]
  pub fn live(&self) -> &Live {
    &self.inner.live
  }

  /// The run's key.
  #[must_use]
  pub fn run(&self) -> Key {
    self.inner.run
  }

  /// The `seq` of the newest line written.
  #[must_use]
  pub fn last_seq(&self) -> u64 {
    self.inner.sink.next_seq().saturating_sub(1)
  }

  /// Units done.
  #[must_use]
  pub fn unit(&self) -> u64 {
    self.inner.unit
  }

  /// What the run is.
  #[must_use]
  pub fn spec(&self) -> &Synthetic {
    self.inner.spec()
  }
}

/// The `text` card of the open file and the record: empty, or an encoder whose parity gate has not passed.
pub(super) fn text_card(spec: &Synthetic) -> serde_json::Value {
  if spec.unverified_text {
    json!({ "name": TEXT_ENCODER, "revision": "synthetic", "license": "mit", "parity": null })
  } else {
    json!({})
  }
}

/// The device an attempt names: a retuned spec's tuning digest is new with every attempt, so each later attempt's
/// `resume` line finds it changed.
fn device(spec: &Synthetic, joined: &Joined) -> serde_json::Value {
  if spec.retuned {
    json!({ "id": DEVICE, "backend": "synthetic", "tuning": format!("synthetic-{}", joined.attempt.number) })
  } else {
    json!({ "id": DEVICE, "backend": "synthetic" })
  }
}

/// The `open` content of an attempt.
fn open(spec: &Synthetic, run: Key, bill: Key, joined: &Joined) -> Open {
  Open {
    schema: SCHEMA.to_owned(),
    run,
    attempt: joined.attempt.number,
    id: joined.attempt.id.clone(),
    name: spec.name(),
    experiment: spec.experiment.clone(),
    arm: spec.arm.clone(),
    scratch: spec.scratch,
    dataset: spec.dataset.clone(),
    tasks: vec!["synthetic".to_owned()],
    protocol: spec.protocol.clone(),
    seed: spec.seed,
    fold: fold(spec),
    recipe: spec.params(),
    exec: json!({ "checkpoint": { "keep": spec.keep } }),
    inputs: bill,
    unit: super::UNIT.to_owned(),
    total: Some(spec.total()),
    build: json!({ "numerics": spec.epoch }),
    host: Host {
      name: host_name().to_owned(),
      os: std::env::consts::OS.to_owned(),
      cores: 1,
      memory_bytes: 0,
    },
    device: device(spec, joined),
    numerics: json!({ "precision": "f32" }),
    text: text_card(spec),
    refused: BTreeMap::new(),
    pid: std::process::id(),
  }
}

/// The fold a spec names.
pub(super) fn fold(spec: &Synthetic) -> Fold {
  Fold {
    held_out: vec![spec.held_out.clone()],
    validation: spec.validation.clone(),
    train: spec.train.clone(),
  }
}
