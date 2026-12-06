//! `Counter`: a program that "trains" an integer, one per unit, so every pause, crash and resume test runs with no
//! tensor library.

use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::json;
use the_runs::event::{Event, ScalarName};
use the_store::{Artifact, Key};

use super::{fixture_card, read_cursor_done, read_file, u64_of};
use crate::error::TrainError;
use crate::lifecycle::{
  Boundary, Budget, LifecycleError, Program, ProgramInfo, Progress, RunCx, Scored, Snapshot, StatePart, Unit,
};

/// A program whose model is an integer it adds one to per unit, and whose "optimiser" is the sum of the units seen.
///
/// Its selection value rises with the unit until `peak` and stays there, so the earliest best is the first
/// evaluation at or past the peak.
#[derive(Clone, Debug)]
pub struct Counter {
  /// Units planned.
  total: u64,
  /// How long each unit sleeps.
  sleep: Duration,
  /// Units between two evaluations; 0 never evaluates.
  every: u64,
  /// The unit the selection value stops rising at.
  peak: u64,
  /// The integer it trains.
  value: u64,
  /// The sum of the unit indices done: a second piece of state a restore must put back.
  sum: u64,
  /// Units done.
  done: u64,
}

impl Counter {
  /// A counter of `total` units that does not sleep and never evaluates.
  #[must_use]
  pub fn new(total: u64) -> Self {
    Self {
      total,
      sleep: Duration::ZERO,
      every: 0,
      peak: total,
      value: 0,
      sum: 0,
      done: 0,
    }
  }

  /// The same, sleeping `sleep` per unit.
  #[must_use]
  pub fn sleeping(self, sleep: Duration) -> Self {
    Self { sleep, ..self }
  }

  /// The same, evaluating every `every` units (and at the last), with a value that stops rising at `peak`.
  #[must_use]
  pub fn evaluating(self, every: u64, peak: u64) -> Self {
    Self { every, peak, ..self }
  }

  /// The integer it trained.
  #[must_use]
  pub fn value(&self) -> u64 {
    self.value
  }

  /// The `model.bpk` a counter holds after `units` units.
  #[must_use]
  pub fn model_after(units: u64) -> Vec<u8> {
    units.to_le_bytes().to_vec()
  }

  /// The `optim.bpk` a counter holds after `units` units: the sum of `0..units`.
  #[must_use]
  pub fn optim_after(units: u64) -> Vec<u8> {
    (0..units).sum::<u64>().to_le_bytes().to_vec()
  }

  /// The selection value at `unit`: rising to 1 at `peak`, flat after.
  #[must_use]
  #[expect(clippy::cast_precision_loss, reason = "units of a test program are far below 2^52")]
  pub fn value_at(&self, unit: u64) -> f64 {
    unit.min(self.peak) as f64 / self.peak.max(1) as f64
  }
}

impl Program for Counter {
  fn info(&self) -> ProgramInfo {
    ProgramInfo {
      name: "counter",
      unit: Unit::Update,
      total: Some(self.total),
      done: self.done,
      parts: Vec::new(),
    }
  }

  #[expect(clippy::cast_precision_loss, reason = "units of a test program are far below 2^52")]
  fn advance(&mut self, cx: &mut RunCx<'_>, budget: Budget) -> Result<Progress, TrainError> {
    let loss = ScalarName::new("loss/total")?;
    let mut slice = 0;

    // At least one unit a slice, so a budget that ended before the call still moves the run.
    while self.done < self.total {
      if !self.sleep.is_zero() {
        std::thread::sleep(self.sleep);
      }

      self.sum += self.done;
      self.value += 1;
      self.done += 1;
      slice += 1;

      if self.done.is_multiple_of(10) {
        let values = BTreeMap::from([(loss.clone(), 1.0 / (self.done as f64 + 1.0))]);
        cx.events.emit(self.done, Event::Scalars { epoch: None, v: values })?;
      }

      if self.every > 0 && self.done.is_multiple_of(self.every) && self.done < self.total {
        return Ok(self.progress(Boundary::Selection));
      }

      if budget.spent(slice) {
        break;
      }
    }

    let boundary = if self.done >= self.total && self.every > 0 {
      Boundary::Selection
    } else {
      Boundary::None
    };

    Ok(self.progress(boundary))
  }

  fn evaluate(&mut self, _cx: &mut RunCx<'_>) -> Result<Vec<Scored>, TrainError> {
    Ok(vec![fixture_card("counter", self.value_at(self.done))?])
  }

  fn snapshot(&mut self, part: StatePart) -> Result<Snapshot, TrainError> {
    let model = Self::model_after(self.value);
    let weights: Key = blake3::hash(&model).into();

    let mut files = vec![("model.bpk".to_owned(), model)];

    if part == StatePart::Full {
      files.push(("optim.bpk".to_owned(), self.sum.to_le_bytes().to_vec()));
    }

    Ok(Snapshot {
      files,
      cursor: json!({ "program": "counter", "done": self.done }),
      weights,
      extra: Vec::new(),
    })
  }

  fn restore(&mut self, state: &Artifact) -> Result<(), TrainError> {
    let key = state.manifest.key;
    let value = u64_of(&read_file(state, "model.bpk")?, key)?;
    let sum = u64_of(&read_file(state, "optim.bpk")?, key)?;
    let done = read_cursor_done(state)?;

    if value != done {
      return Err(
        LifecycleError::Unreadable {
          key,
          reason: format!("the integer is {value} after {done} units"),
        }
        .into(),
      );
    }

    self.value = value;
    self.sum = sum;
    self.done = done;

    Ok(())
  }
}

impl Counter {
  /// Where the counter is, stopped at `boundary`.
  fn progress(&self, boundary: Boundary) -> Progress {
    Progress {
      done: self.done,
      finished: self.done >= self.total,
      boundary,
    }
  }
}
