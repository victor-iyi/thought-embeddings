//! A contrastive run's state as files: the model, the logit scale, the optimiser, the montage, and the cursor that
//! says where in the plan the run stands.

use serde::{Deserialize, Serialize};
use serde_json::json;
use the_nn::harmonics::MontageBasis;
use the_nn::weights::{from_bpk, to_bpk, to_bpk_with_digest};
use the_runs::artifacts::{CURSOR, read_json};
use the_store::{Artifact, Key, npy_bytes};

use super::{ContrastiveError, ContrastiveFit};
use crate::error::TrainError;
use crate::lifecycle::{Snapshot, StatePart};
use crate::optim::parameters;

/// The model's weights.
pub(crate) const MODEL: &str = "model.bpk";

/// The learned logit scale: trained beside the model, so a resume needs it.
pub(crate) const OBJECTIVE: &str = "objective.bpk";

/// The optimiser's state.
pub(crate) const OPTIM: &str = "optim.bpk";

/// The montage the model was built over: its channels, positions and degree.
pub(crate) const MONTAGE: &str = "montage.json";

/// The montage's harmonic basis, `[C, H]` f64.
pub(crate) const BASIS: &str = "montage/basis.npy";

/// Where the run stands: updates done, batches read, and the plan digest of the epoch the next batch is in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Cursor {
  /// Updates done: the run's unit.
  pub done: u64,
  /// Batches read, over every epoch.
  pub step: u64,
  /// The epoch the next batch is in.
  pub epoch: u64,
  /// That epoch's plan digest: a resume refuses a sampler that plans it otherwise.
  pub plan: Key,
  /// Readings packed so far, by role, so the count before selection spans every attempt.
  pub packed: [u64; 4],
}

impl ContrastiveFit {
  /// The state's files and cursor.
  ///
  /// # Errors
  ///
  /// The weights' errors when a tensor cannot be read back, and the optimiser's when its record cannot be written.
  pub(super) fn state(&mut self, part: StatePart) -> Result<Snapshot, TrainError> {
    let (model, objective) = self.modules()?;
    let (bytes, weights) = to_bpk_with_digest(model)?;
    let mut files = vec![(MODEL.to_owned(), bytes)];

    if part == StatePart::Full {
      files.push((OBJECTIVE.to_owned(), to_bpk(objective)?));
      files.push((OPTIM.to_owned(), self.stepper.record()?));
      files.push((MONTAGE.to_owned(), montage_json(&self.montage)?));
      files.push((BASIS.to_owned(), basis_npy(&self.montage)?));
    }

    let epoch = self.schedule.epoch_of(self.step);
    let cursor = Cursor {
      done: self.done,
      step: self.step,
      epoch,
      plan: self.sampler.digest(epoch),
      packed: self.packed,
    };

    Ok(Snapshot {
      files,
      cursor: serde_json::to_value(&cursor).map_err(|error| ContrastiveError::Cursor(error.to_string()))?,
      weights,
      extra: Vec::new(),
    })
  }

  /// Puts back a full state this program wrote.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::Cursor`] for a cursor that does not read or is past the plan, [`ContrastiveError::Montage`]
  /// for a state made over another montage, the sampler's error for a plan that changed, and the errors of reading
  /// the weights and the optimiser.
  pub(super) fn put_back(&mut self, state: &Artifact) -> Result<(), TrainError> {
    let cursor: Cursor = read_json(state, CURSOR)?;

    if cursor.done > self.schedule.total || cursor.step != cursor.done * self.schedule.accumulate {
      return Err(
        ContrastiveError::Cursor(format!(
          "the state says {} updates in {} batches; the run plans {} updates of {} batches",
          cursor.done, cursor.step, self.schedule.total, self.schedule.accumulate
        ))
        .into(),
      );
    }

    self.sampler.check(cursor.epoch, cursor.plan)?;

    if read(state, MONTAGE)? != montage_json(&self.montage)? {
      return Err(ContrastiveError::Montage.into());
    }

    let (model, objective) = (self.model.take(), self.objective.take());
    let (model, objective) = (
      model.ok_or(ContrastiveError::Taken)?,
      objective.ok_or(ContrastiveError::Taken)?,
    );
    let (model, _) = from_bpk(model, &read(state, MODEL)?, &self.compute)?;
    let (objective, _) = from_bpk(objective, &read(state, OBJECTIVE)?, &self.compute)?;
    let expected = parameters(&model) + parameters(&objective);

    self.stepper.restore(&read(state, OPTIM)?, &self.compute, expected)?;
    self.model = Some(model);
    self.objective = Some(objective);
    self.done = cursor.done;
    self.step = cursor.step;
    self.packed = cursor.packed;
    self.feed = None;

    Ok(())
  }
}

/// The bytes of `state`'s file `name`.
///
/// # Errors
///
/// The store's error for a name no artifact may hold, and [`the_runs::RunsError::Io`] when it cannot be read.
pub(crate) fn read(state: &Artifact, name: &str) -> Result<Vec<u8>, TrainError> {
  let path = state.path(name)?;

  std::fs::read(&path).map_err(|source| the_runs::RunsError::Io { path, source }.into())
}

/// The montage's harmonic basis as the bytes of `montage/basis.npy`.
///
/// # Errors
///
/// [`TrainError::Store`] if the basis does not hold `channels x width` values.
fn basis_npy(montage: &MontageBasis) -> Result<Vec<u8>, TrainError> {
  let shape = [montage.channels.len() as u64, montage.width() as u64];

  Ok(npy_bytes(&shape, &montage.y)?)
}

/// The montage as `montage.json` writes it.
///
/// # Errors
///
/// [`ContrastiveError::Cursor`] if it does not serialise (a position that is not finite).
fn montage_json(montage: &MontageBasis) -> Result<Vec<u8>, TrainError> {
  let value = json!({ "channels": montage.channels, "xyz": montage.xyz, "degree": montage.degree });

  serde_json::to_vec_pretty(&value).map_err(|error| ContrastiveError::Cursor(error.to_string()).into())
}
