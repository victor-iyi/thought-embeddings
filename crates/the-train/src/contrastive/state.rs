//! A contrastive run's state as files: the model, the logit scale, the optimiser, the montage, and the cursor that
//! says where in the plan the run stands.

use std::cell::Cell;

use serde::{Deserialize, Serialize};
use serde_json::json;
use the_nn::harmonics::MontageBasis;
use the_nn::weights::{ModuleSlot, OneRead, ReadBack, from_bpk};
use the_runs::artifacts::{CURSOR, read_json};
use the_store::{Artifact, Key, npy_bytes};

use super::{ContrastiveError, ContrastiveFit};
use crate::error::TrainError;
use crate::lifecycle::{Best, Snapshot, StatePart};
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

thread_local! {
  /// Blocking device reads a contrastive program made on this thread: its states, bests, evaluations and builds.
  /// Every such read happens on the thread that steps the program, so the count is a function of the work alone.
  static DEVICE_READS: Cell<u64> = const { Cell::new(0) };
}

/// Counts `reads` blocking device reads on this thread.
pub(crate) fn count_reads(reads: u64) {
  DEVICE_READS.set(DEVICE_READS.get().saturating_add(reads));
}

impl ContrastiveFit {
  /// Blocking device reads contrastive programs made on this thread so far: of their states, bests, evaluations and
  /// builds (the scalar ring counts its own).
  #[cfg(feature = "testing")]
  #[must_use]
  pub fn device_reads() -> u64 {
    DEVICE_READS.get()
  }
}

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
    self.state_with_best(part, false).map(|(snapshot, _)| snapshot)
  }

  /// Keeps the model as it is now as the new best, on the device: a clone that shares its tensors, with the cursor
  /// of this moment. Nothing is read back until the next seal; a later best replaces it.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::Taken`] when a step failed half way and left the model out.
  pub(super) fn keep(&mut self) -> Result<Best, TrainError> {
    let model = self.modules()?.0.clone();
    let cursor = self.cursor()?;

    self.best = Some((model, cursor));

    Ok(Best::Kept)
  }

  /// The state of `part`, and with `best` the kept best's `Weights` snapshot too, from one device read: every tensor
  /// of the model, the objective, the optimiser and the kept best in one transaction, then each file written side by
  /// side on the pool. The kept best is dropped once read; `None` when no best is kept.
  ///
  /// # Errors
  ///
  /// As [`state`](Self::state).
  pub(super) fn state_with_best(
    &mut self,
    part: StatePart,
    best: bool,
  ) -> Result<(Snapshot, Option<Snapshot>), TrainError> {
    let full = part == StatePart::Full;
    let kept = if best { self.best.take() } else { None };
    let (model, objective) = self.modules()?;

    let mut read = OneRead::new();
    let model_slot = read.module(model);
    let objective_slot = full.then(|| read.module(objective));
    let moments = full.then(|| self.stepper.register(&mut read)).transpose()?;
    let best_slot = kept.as_ref().map(|(model, _)| read.module(model));

    let back = read.execute()?;
    count_reads(1);

    let parts = Parts {
      back: &back,
      montage: &self.montage,
      model: model_slot,
      objective: objective_slot,
      best: best_slot,
    };
    // The optimiser's record is written on this thread: the stepper's ring holds reads no other thread may touch.
    let optim = || {
      moments
        .as_ref()
        .map(|moments| self.stepper.record_from(moments, &back))
        .transpose()
    };
    let written = parts.write(optim);

    let mut files = Vec::with_capacity(PART_FILES.len());
    let mut weights = None;
    let mut best_weights = None;

    for (index, part) in written.into_iter().enumerate() {
      match part? {
        Written::None => {}
        Written::File(bytes) => files.push((PART_FILES[index].to_owned(), bytes)),
        Written::Model(bytes, digest) => {
          files.push((MODEL.to_owned(), bytes));
          weights = Some(digest);
        }
        Written::Best(bytes, digest) => best_weights = Some((bytes, digest)),
      }
    }

    let weights = weights.ok_or(ContrastiveError::Taken)?;
    let best = match (kept, best_weights) {
      (Some((_, cursor)), Some((bytes, digest))) => Some(Snapshot {
        files: vec![(MODEL.to_owned(), bytes)],
        cursor,
        weights: digest,
        extra: Vec::new(),
      }),
      _ => None,
    };

    let snapshot = Snapshot {
      files,
      cursor: self.cursor()?,
      weights,
      extra: Vec::new(),
    };

    Ok((snapshot, best))
  }

  /// The cursor of this moment: where in the plan the program stands.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::Cursor`] if it does not serialise.
  fn cursor(&self) -> Result<serde_json::Value, TrainError> {
    let epoch = self.schedule.epoch_of(self.step);
    let cursor = Cursor {
      done: self.done,
      step: self.step,
      epoch,
      plan: self.sampler.digest(epoch),
      packed: self.packed,
    };

    serde_json::to_value(&cursor).map_err(|error| ContrastiveError::Cursor(error.to_string()).into())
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
    self.note_host();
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

/// The files of a state in the order a snapshot lists them, by part: the model, the objective, the optimiser, the
/// montage and its basis; the kept best's model comes last and is a snapshot of its own.
const PART_FILES: [&str; 6] = [MODEL, OBJECTIVE, OPTIM, MONTAGE, BASIS, MODEL];

/// What one read of a state holds, and where each part of it is.
struct Parts<'a> {
  /// The host copy of every tensor.
  back: &'a ReadBack,
  /// The montage the model was built over.
  montage: &'a MontageBasis,
  /// The model's slot.
  model: ModuleSlot,
  /// The objective's slot, for a full state.
  objective: Option<ModuleSlot>,
  /// The kept best's slot, when one rides along.
  best: Option<ModuleSlot>,
}

/// One part of a state, written.
enum Written {
  /// A part this state does not hold.
  None,
  /// A file's bytes.
  File(Vec<u8>),
  /// The model's bytes and its weights digest.
  Model(Vec<u8>, Key),
  /// The kept best's model bytes and weights digest.
  Best(Vec<u8>, Key),
}

impl Parts<'_> {
  /// Every part written side by side: a job each on the caller's pool, while this thread writes the model and runs
  /// `optim` (the optimiser's record, `None` for a weights state); each collected by its place in [`PART_FILES`],
  /// so the order never depends on which finished first.
  fn write(&self, optim: impl FnOnce() -> Result<Option<Vec<u8>>, TrainError>) -> Vec<Result<Written, TrainError>> {
    let mut written: Vec<Option<Result<Written, TrainError>>> = (0..PART_FILES.len()).map(|_| None).collect();

    rayon::in_place_scope(|scope| {
      let [model, objective, record, rest @ ..] = written.as_mut_slice() else {
        return;
      };

      for (index, slot) in rest.iter_mut().enumerate() {
        scope.spawn(move |_| *slot = Some(self.part(index + 3)));
      }

      scope.spawn(move |_| *objective = Some(self.part(1)));
      *model = Some(self.part(0));
      *record = Some(optim().map(|bytes| bytes.map_or(Written::None, Written::File)));
    });

    written
      .into_iter()
      .map(|part| part.unwrap_or_else(|| Err(ContrastiveError::Taken.into())))
      .collect()
  }

  /// The part at `index` of [`PART_FILES`]: host work only, from the read already made.
  fn part(&self, index: usize) -> Result<Written, TrainError> {
    let back = self.back;

    Ok(match index {
      0 => {
        let (bytes, digest) = back.to_bpk_with_digest(self.model)?;

        Written::Model(bytes, digest)
      }
      1 => match self.objective {
        Some(slot) => Written::File(back.to_bpk(slot)?),
        None => Written::None,
      },
      3 if self.objective.is_some() => Written::File(montage_json(self.montage)?),
      4 if self.objective.is_some() => Written::File(basis_npy(self.montage)?),
      5 => match self.best {
        Some(slot) => {
          let (bytes, digest) = back.to_bpk_with_digest(slot)?;

          Written::Best(bytes, digest)
        }
        None => Written::None,
      },
      _ => Written::None,
    })
  }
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

#[cfg(test)]
pub(crate) mod tests;
