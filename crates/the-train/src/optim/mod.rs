//! The optimiser and its schedule: `AdamW` at a rate that is a pure function of the update index, global-norm
//! clipping written by hand, gradient accumulation, `GradCache`, and the device ring of training scalars.

mod clip;
mod gradcache;
mod moments;
pub mod ring;
mod schedule;
mod stepper;

pub use clip::{CLIP_EPSILON, clip_global};
pub(crate) use gradcache::gradients_of;
pub use gradcache::{StepGradients, cached_gradients, full_gradients};
pub use moments::STATE_TENSORS;
pub(crate) use moments::record_for;
#[cfg(feature = "testing")]
pub(crate) use ring::IssuedRead;
pub(crate) use ring::lag_for;
pub use schedule::rate;
pub use stepper::{Stepper, parameters};

/// The errors of the `optim` module.
#[derive(Debug, thiserror::Error)]
pub enum OptimError {
  /// A setting reserved for a later arm.
  #[error("optim: {what} is reserved: it arrives as an arm, not as a setting")]
  Reserved {
    /// The setting.
    what: String,
  },

  /// A setting no optimiser can run with.
  #[error("optim: {0}")]
  Config(String),

  /// Gradients that hold nothing to clip.
  #[error("optim: no parameter of the module has a gradient")]
  Empty,

  /// An optimiser record that cannot be written or read.
  #[error("optim: the optimiser record: {0}")]
  Record(String),

  /// A restored record whose state does not match the parameters.
  #[error(
    "optim: the record holds a state for {parameters} parameters in {tensors} tensors; the run has {expected} \
     parameters"
  )]
  Count {
    /// Parameters the run trains.
    expected: usize,
    /// Parameters the record holds a state for.
    parameters: usize,
    /// State tensors in the record.
    tensors: usize,
  },

  /// A restored state tensor on another device than the run's.
  #[error("optim: a restored state tensor is on {found}, not the run's {wanted}")]
  Device {
    /// Its device.
    found: String,
    /// The run's device.
    wanted: String,
  },

  /// A read of the training scalars that failed.
  #[error("optim: reading the training scalars: {0}")]
  Read(String),
}

#[cfg(test)]
mod tests;
