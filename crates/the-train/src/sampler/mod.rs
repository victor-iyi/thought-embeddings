//! The samplers: which training readings share a batch, as a pure function of (seed, epoch, the training readings).
//!
//! Nothing here holds a generator: every order comes from [`draw`] on the [`stream::SAMPLER`] stream, keyed by the
//! epoch and by what is ordered, so a plan rebuilt after a restart, on any number of threads, is the same plan.

mod bands;
mod uniform;

use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use the_compute::counter::{draw, stream};
use the_store::Key;

pub use bands::LengthBandsSampler;
pub use uniform::UniformSampler;

use crate::error::TrainError;
use crate::guard::TrainFrame;
use crate::parts::SamplerPart;

/// The errors of the `sampler` module.
///
/// # Examples
///
/// ```
/// use the_train::sampler::SamplerError;
///
/// let error = SamplerError::Invalid("a batch of 0".into());
///
/// assert_eq!(error.to_string(), "the sampler settings cannot run: a batch of 0");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum SamplerError {
  /// A sampler setting no plan can be made from.
  #[error("the sampler settings cannot run: {0}")]
  Invalid(String),

  /// A fold with no training reading that has a text.
  #[error("the fold has no training reading with a text, so there is nothing to sample")]
  Empty,

  /// A resumed run whose plan is not the one it was sealed with.
  #[error(
    "the sampler changed since this run was sealed: epoch {epoch} now plans {found}, but the run recorded {sealed}"
  )]
  Changed {
    /// The epoch compared.
    epoch: u64,
    /// The digest the rebuilt plan has.
    found: Key,
    /// The digest the run's state holds.
    sealed: Key,
  },
}

/// One epoch's batches: the unit rows of each, in plan order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpochPlan {
  /// The epoch.
  epoch: u64,
  /// Batch `i` is `units[offsets[i]..offsets[i + 1]]`.
  offsets: Vec<usize>,
  /// Every batch's unit rows, batch after batch.
  units: Vec<u32>,
}

impl EpochPlan {
  /// A plan of `batches`, in order.
  fn new(epoch: u64, batches: &[Vec<u32>]) -> Self {
    let mut offsets = Vec::with_capacity(batches.len() + 1);
    let mut units = Vec::with_capacity(batches.iter().map(Vec::len).sum());

    offsets.push(0);

    for batch in batches {
      units.extend_from_slice(batch);
      offsets.push(units.len());
    }

    Self { epoch, offsets, units }
  }

  /// The epoch planned.
  #[must_use]
  pub const fn epoch(&self) -> u64 {
    self.epoch
  }

  /// Batches in the epoch.
  #[must_use]
  pub fn len(&self) -> usize {
    self.offsets.len() - 1
  }

  /// Whether the epoch has no batch.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Batch `index`'s unit rows; empty past the last batch.
  #[must_use]
  pub fn batch(&self, index: usize) -> &[u32] {
    match (self.offsets.get(index), self.offsets.get(index + 1)) {
      (Some(&first), Some(&end)) => &self.units[first..end],
      _ => &[],
    }
  }

  /// Every batch, in order.
  pub fn batches(&self) -> impl DoubleEndedIterator<Item = &[u32]> + ExactSizeIterator {
    (0..self.len()).map(|index| self.batch(index))
  }

  /// BLAKE3 of the epoch and every batch's units: what a run's state records and a resume compares.
  #[must_use]
  pub fn digest(&self) -> Key {
    let mut hasher = blake3::Hasher::new_derive_key("thought-embeddings 2026-11 sampler plan");

    hasher.update(&self.epoch.to_le_bytes());

    for batch in self.batches() {
      hasher.update(&(batch.len() as u64).to_le_bytes());

      for unit in batch {
        hasher.update(&unit.to_le_bytes());
      }
    }

    Key::from_bytes(*hasher.finalize().as_bytes())
  }
}

/// Which training readings share a batch: a pure function of the seed, the epoch and the training readings.
pub trait Sampler: Send + Sync {
  /// Epoch `epoch`'s plan.
  fn plan(&self, epoch: u64) -> Arc<EpochPlan>;

  /// Readings per batch: a step's row count, a short batch padded up to it.
  fn batch_size(&self) -> u32;

  /// Batches in epoch `epoch`.
  fn epoch_len(&self, epoch: u64) -> u64 {
    self.plan(epoch).len() as u64
  }

  /// Writes batch `index` of epoch `epoch` into `units` (cleared first): unit rows, in plan order.
  fn batch(&self, epoch: u64, index: u64, units: &mut Vec<u32>) {
    units.clear();

    if let Ok(index) = usize::try_from(index) {
      units.extend_from_slice(self.plan(epoch).batch(index));
    }
  }

  /// The digest of epoch `epoch`'s plan.
  fn digest(&self, epoch: u64) -> Key {
    self.plan(epoch).digest()
  }

  /// Updates in the first `epochs` epochs, counted by planning each one: integers only.
  fn total(&self, epochs: u64) -> u64 {
    (0..epochs).map(|epoch| self.epoch_len(epoch)).sum()
  }

  /// Checks that epoch `epoch` plans to the digest a run sealed.
  ///
  /// # Errors
  ///
  /// [`SamplerError::Changed`] when it does not: "the sampler changed since this run was sealed".
  fn check(&self, epoch: u64, sealed: Key) -> Result<(), TrainError> {
    let found = self.digest(epoch);

    if found == sealed {
      Ok(())
    } else {
      Err(SamplerError::Changed { epoch, found, sealed }.into())
    }
  }
}

/// The sampler `part` names, over the training readings of `frame`, under `seed`.
///
/// # Errors
///
/// [`SamplerError::Invalid`] for a batch of 0, readers of 0 or above the batch, or a jitter that is negative or not
/// finite; [`SamplerError::Empty`] when no training reading has a text.
pub fn sampler(frame: &TrainFrame, part: &SamplerPart, seed: u64) -> Result<Arc<dyn Sampler>, TrainError> {
  match part {
    SamplerPart::LengthBands(bands) => Ok(Arc::new(LengthBandsSampler::new(
      frame,
      bands.batch,
      bands.readers,
      bands.jitter,
      seed,
    )?)),
    SamplerPart::Uniform(uniform) => Ok(Arc::new(UniformSampler::new(frame, uniform.batch, seed)?)),
  }
}

/// One training reading as the samplers see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Reading {
  /// Its task.
  task: u32,
  /// Its stimulus row.
  stimulus: u32,
  /// Its subject.
  subject: u32,
  /// Its unit row.
  unit: u32,
  /// Its word count, 0 when unknown.
  words: u32,
}

/// The training readings of `frame` that have a text, sorted by (task, stimulus, subject, unit).
///
/// # Errors
///
/// [`SamplerError::Empty`] when there is none.
fn readings(frame: &TrainFrame) -> Result<Vec<Reading>, TrainError> {
  let mut readings: Vec<Reading> = frame
    .train()
    .iter()
    .filter_map(|&unit| {
      let info = frame.unit(unit)?;

      (info.stimulus != the_view::UNSET).then_some(Reading {
        task: info.task,
        stimulus: info.stimulus,
        subject: info.subject,
        unit,
        words: info.words,
      })
    })
    .collect();
  readings.sort_unstable();

  if readings.is_empty() {
    return Err(SamplerError::Empty.into());
  }

  Ok(readings)
}

/// The draw that orders the readers of one stimulus.
const READERS: u64 = 0;

/// The draw that moves a stimulus's length inside its band.
const JITTER: u64 = 1;

/// The draw that shuffles an epoch's batches.
const ORDER: u64 = 2;

/// The draw that orders a task's readings for the uniform sampler.
const UNIFORM: u64 = 3;

/// A draw keyed by `parts` under `seed` on the sampler's stream: each part folds into the seed of the next draw.
fn key(seed: u64, parts: &[u64]) -> u64 {
  parts.iter().fold(seed, |acc, &part| draw(acc, stream::SAMPLER, part))
}

/// `batches` in the order an epoch's shuffle gives them.
fn shuffled(seed: u64, epoch: u64, batches: Vec<Vec<u32>>) -> Vec<Vec<u32>> {
  let mut keyed: Vec<(u64, usize, Vec<u32>)> = batches
    .into_iter()
    .enumerate()
    .map(|(index, batch)| (key(seed, &[epoch, ORDER, index as u64]), index, batch))
    .collect();
  keyed.sort_unstable_by_key(|(order, index, _)| (*order, *index));

  keyed.into_iter().map(|(_, _, batch)| batch).collect()
}

/// The plans asked for and not yet replaced, so a step's batch does not plan its epoch again: one single flight per
/// epoch, built outside the lock.
///
/// The lock guards only the list of flights; a plan is built inside its flight's [`OnceLock`], so callers of the same
/// epoch wait for the one build, and a caller of another epoch is never held behind it. Once a plan of another epoch
/// is asked for, the finished flights are dropped: what stays is that new flight and any build still running, at most
/// one a caller.
///
/// # Examples
///
/// [`UniformSampler::plan`](Sampler::plan) and [`LengthBandsSampler::plan`](Sampler::plan) read through one; the
/// tests `concurrent_callers_of_one_epoch_share_one_build` and `a_caller_of_another_epoch_is_not_held_behind_a_build`
/// in `sampler::tests` show both promises.
#[derive(Debug, Default)]
struct Memo(Mutex<Vec<Arc<Flight>>>);

/// One epoch's plan, built once by the first caller and shared with every caller of that epoch.
#[derive(Debug)]
struct Flight {
  /// The epoch.
  epoch: u64,
  /// The plan, once built.
  plan: OnceLock<Arc<EpochPlan>>,
}

impl Memo {
  /// Epoch `epoch`'s plan: the one kept or being built, or `build`'s, run here with no lock held.
  fn get(&self, epoch: u64, build: impl FnOnce() -> EpochPlan) -> Arc<EpochPlan> {
    let flight = {
      let mut flights = self.0.lock().unwrap_or_else(PoisonError::into_inner);

      if let Some(flight) = flights.iter().find(|flight| flight.epoch == epoch) {
        Arc::clone(flight)
      } else {
        // A finished plan of another epoch is not asked for again soon; a build still running is kept for its
        // waiters.
        flights.retain(|flight| flight.plan.get().is_none());

        let flight = Arc::new(Flight {
          epoch,
          plan: OnceLock::new(),
        });
        flights.push(Arc::clone(&flight));

        flight
      }
    };

    Arc::clone(flight.plan.get_or_init(|| Arc::new(build())))
  }
}

/// `SamplerError::Invalid` with `message`.
fn invalid(message: String) -> TrainError {
  SamplerError::Invalid(message).into()
}

#[cfg(test)]
mod tests;
