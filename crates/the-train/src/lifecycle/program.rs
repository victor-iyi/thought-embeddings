//! The boundary between the lifecycle and an algorithm: what a program does in a slice, and what it hands back.

use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use the_compute::Compute;
use the_runs::journal::EventSink;
use the_store::{Artifact, Cancel, Key, Store};

pub use the_runs::artifacts::StatePart;

use super::LifecycleError;
use super::attempt::Attempt;
use crate::error::TrainError;
use crate::parts::PartRef;

/// What one unit of progress is; the dashboard's x axis and the meaning of "resume at unit N".
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
  /// One optimiser update.
  Update,
  /// One step of an environment.
  EnvStep,
  /// One episode of an environment.
  Episode,
}

impl Unit {
  /// The unit as the events and the open file name it.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Unit::Update => "update",
      Unit::EnvStep => "env_step",
      Unit::Episode => "episode",
    }
  }
}

/// One algorithm, built once per run from typed parts. The lifecycle calls it a few times a second.
pub trait Program: Send {
  /// What this program counts in, how much there is to do, and the parts it was built from.
  fn info(&self) -> ProgramInfo;

  /// Does whole units until the budget is spent, a boundary is reached, or the work is finished.
  ///
  /// # Errors
  ///
  /// The program's own.
  fn advance(&mut self, cx: &mut RunCx<'_>, budget: Budget) -> Result<Progress, TrainError>;

  /// Scores the current state for selection. Returns whole Verdict scorecards with their keys, never bare numbers;
  /// the first is the one selection reads, the others are drawn for people.
  ///
  /// # Errors
  ///
  /// The program's own.
  fn evaluate(&mut self, cx: &mut RunCx<'_>) -> Result<Vec<Scored>, TrainError>;

  /// Writes every scalar still on the device, so the journal holds them before a seal, an evaluation or an end. A
  /// program whose lines are all written as it goes has nothing to settle.
  ///
  /// # Errors
  ///
  /// The program's own, and the journal's.
  fn settle(&mut self, _cx: &mut RunCx<'_>) -> Result<(), TrainError> {
    Ok(())
  }

  /// [`StatePart::Full`]: everything needed to continue from here, as bytes already on the host, plus a small
  /// cursor. [`StatePart::Weights`]: the model alone, with the cursor; the optimiser stays on the device. That is
  /// what the lifecycle keeps for a new best.
  ///
  /// # Errors
  ///
  /// The program's own.
  fn snapshot(&mut self, part: StatePart) -> Result<Snapshot, TrainError>;

  /// Keeps the model as it is now as the run's new best, at a selection boundary. The default takes its
  /// [`StatePart::Weights`] snapshot to the host at once; a program may instead keep it on its device and hand it
  /// back, read in the same read as the full state, from [`snapshot_with_best`](Self::snapshot_with_best).
  ///
  /// # Errors
  ///
  /// The program's own.
  fn keep_best(&mut self) -> Result<Best, TrainError> {
    Ok(Best::Taken(self.snapshot(StatePart::Weights)?))
  }

  /// The snapshot of `part`, and with `best` the [`StatePart::Weights`] snapshot of the best
  /// [`keep_best`](Self::keep_best) kept, `None` when it kept none. The default keeps none.
  ///
  /// # Errors
  ///
  /// The program's own.
  fn snapshot_with_best(&mut self, part: StatePart, _best: bool) -> Result<(Snapshot, Option<Snapshot>), TrainError> {
    Ok((self.snapshot(part)?, None))
  }

  /// Gets ready for the first slice, once the program is built and any state put back: a program may start what
  /// feeds it here, so it fills while the lifecycle writes its phase line. The default does nothing.
  ///
  /// # Errors
  ///
  /// The program's own; an error after an interrupt ends the attempt as a stop.
  fn ready(&mut self, _cx: &mut RunCx<'_>) -> Result<(), TrainError> {
    Ok(())
  }

  /// Puts back a snapshot this program wrote: the state artifact, whose `cursor.json` is the snapshot's cursor.
  ///
  /// # Errors
  ///
  /// The program's own, for a state it cannot read.
  fn restore(&mut self, state: &Artifact) -> Result<(), TrainError>;

  /// Readings packed by role before selection was frozen, for the `frozen` line; a program that packs nothing
  /// counts nothing.
  fn packed(&self) -> [u64; 4] {
    [0; 4]
  }
}

/// What a program is: its name, its unit, how much there is to do and how much is done, and its parts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramInfo {
  /// The program's name, as a recipe's `program` slot writes it.
  pub name: &'static str,
  /// What one unit is.
  pub unit: Unit,
  /// The units planned, when known.
  pub total: Option<u64>,
  /// The units done.
  pub done: u64,
  /// The parts it was built from.
  pub parts: Vec<PartRef>,
}

/// How much one call to [`Program::advance`] may do: at most `units` units, and none started after `until`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
  /// The most units the slice may do.
  pub units: u64,
  /// No unit starts after this instant; the lifecycle sets it at most 250 ms ahead.
  pub until: Instant,
}

impl Budget {
  /// Whether a slice that did `done` units has spent this budget.
  #[must_use]
  pub fn spent(&self, done: u64) -> bool {
    done >= self.units || Instant::now() >= self.until
  }
}

/// What a slice did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
  /// The units done since the run began, this slice's included.
  pub done: u64,
  /// Whether the work is finished.
  pub finished: bool,
  /// Where the slice stopped.
  pub boundary: Boundary,
}

/// A place in the work where the lifecycle has something to do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Boundary {
  /// Nothing: the budget was spent.
  #[default]
  None,
  /// The recipe says to evaluate here.
  Selection,
}

/// One scorecard a program scored: what it scored, the scorecard's key, Verdict's JSON and its selection value.
#[derive(Clone, Debug)]
pub struct Scored {
  /// What was scored, as the program names it.
  pub label: String,
  /// The scorecard artifact's key.
  pub key: Key,
  /// The JSON Verdict serialised, on one line.
  pub card: Box<RawValue>,
  /// The selection value read from the card.
  pub value: f64,
}

/// A new best as [`Program::keep_best`] kept it.
#[derive(Clone, Debug)]
pub enum Best {
  /// Its [`StatePart::Weights`] snapshot, taken to the host when it was found.
  Taken(Snapshot),
  /// Held on the device by the program, and read at the next seal with the full state.
  Kept,
}

/// A program's state as bytes on the host.
#[derive(Clone, Debug)]
pub struct Snapshot {
  /// The files, by relative path (`model.bpk`, `optim.bpk`, ...); never `cursor.json` or `card.json`, which the
  /// lifecycle writes.
  pub files: Vec<(String, Vec<u8>)>,
  /// The program's own small state; the lifecycle writes it as `cursor.json`, with its own fields added.
  pub cursor: serde_json::Value,
  /// The weights digest of the model the snapshot holds.
  pub weights: Key,
  /// Large side artifacts the state names by key (a replay buffer).
  pub extra: Vec<Key>,
}

/// What a program may touch: never the store's producers, never the journal's files.
#[derive(Debug)]
pub struct RunCx<'a> {
  /// The device; `None` for a program that uses no tensor.
  pub compute: Option<&'a Compute>,
  /// The process's interrupt.
  pub cancel: &'a Cancel,
  /// The run's journal, for the program's own lines (scalars, counters, episodes).
  pub events: &'a mut EventSink,
  /// The store, for reads only: `get` and `manifest`.
  pub store: &'a Store,
}

impl Attempt<'_> {
  /// Has the program write every scalar still on the device: called before every line a scalar must come before (a
  /// state, a score, a control answer, the end).
  ///
  /// # Errors
  ///
  /// [`LifecycleError::Unbuilt`] before the program is built, and the program's errors.
  pub(super) fn settle(&mut self) -> Result<(), TrainError> {
    let Some(program) = self.program.as_mut() else {
      return Err(LifecycleError::Unbuilt.into());
    };
    let mut cx = RunCx {
      compute: self.life.compute,
      cancel: self.life.cancel,
      events: &mut self.sink,
      store: &self.life.store,
    };

    program.settle(&mut cx)
  }
}
