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
///
/// # Examples
///
/// ```
/// use the_train::optim::OptimError;
///
/// let error = OptimError::Config("the rate 0 is not positive".into());
///
/// assert_eq!(error.to_string(), "the optimiser settings cannot run: the rate 0 is not positive");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum OptimError {
  /// A setting reserved for a later arm.
  #[error("the optimiser setting {what} is reserved: it arrives as an arm, not as a setting")]
  Reserved {
    /// The setting.
    what: String,
  },

  /// A setting no optimiser can run with.
  #[error("the optimiser settings cannot run: {0}")]
  Config(String),

  /// Gradients that hold nothing to clip.
  #[error("no parameter of the model has a gradient, so there is nothing to clip")]
  Empty,

  /// An optimiser record that cannot be written or read.
  #[error("cannot write or read the optimiser record: {0}")]
  Record(String),

  /// A restored record whose state does not match the parameters.
  #[error(
    "the optimiser record holds a state for {parameters} parameters in {tensors} tensors, but the run has \
     {expected} parameters: it is another run's record"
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
  #[error("a restored optimiser tensor is on device {found}, not on the run's device {wanted}")]
  Device {
    /// Its device.
    found: String,
    /// The run's device.
    wanted: String,
  },

  /// A read of the training scalars that failed.
  #[error("cannot read the training scalars back: {0}")]
  Read(String),
}

#[cfg(test)]
mod tests;
