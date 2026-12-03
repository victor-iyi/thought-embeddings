//! The guards that keep model selection away from the held-out subject: [`TrainFrame`], the one type training reads
//! a fold through, and [`HeldOutFrame`], the one way to the held-out rows, open only for a finished run. A model this
//! crate neither trains nor selects (an imported checkpoint) reads a fold through a third, crate-private frame.

mod heldout;
mod model;
mod train;

pub use heldout::HeldOutFrame;
pub(crate) use model::ModelFrame;
pub use train::{TrainFrame, UnitInfo};

/// The errors of the `guard` module.
///
/// # Examples
///
/// ```
/// use the_train::guard::GuardError;
///
/// let error = GuardError::OtherFold { run: "ZAB".into(), frame: "ZDM".into() };
///
/// assert_eq!(
///   error.to_string(),
///   "the run holds out subject ZAB, but the frame is folded on subject ZDM: it is another fold"
/// );
/// ```
#[derive(Debug, thiserror::Error)]
pub enum GuardError {
  /// A frame outside any fold: it has no roles, so nothing says which rows training may see.
  #[error("training reads a frame only inside a fold; fold the frame first")]
  NotFolded,

  /// Splits other than the ones the frame was folded with.
  #[error(
    "the splits name {stimuli} stimuli, but the frame's units name stimulus row {row}: they are another frame's \
     splits"
  )]
  Splits {
    /// Stimuli the splits list.
    stimuli: usize,
    /// The stimulus row a unit names.
    row: u32,
  },

  /// A frame folded on another subject than the finished run held out.
  #[error("the run holds out subject {run}, but the frame is folded on subject {frame}: it is another fold")]
  OtherFold {
    /// The subject the run held out.
    run: String,
    /// The subject the frame holds out.
    frame: String,
  },

  /// A frame folded in another split than the finished run was made in: another protocol, share or seed, so its
  /// test role need not be what the run held out.
  #[error("the run was made in split {run}, but the frame is folded in split {frame}: its roles are another split's")]
  OtherSplit {
    /// The run's split, as its record names it.
    run: String,
    /// The frame's split.
    frame: String,
  },

  /// A unit whose role is neither training nor validation, asked for by training.
  #[error("unit {unit} is not a training or validation unit of this fold, and training never reads it")]
  Role {
    /// The unit row.
    unit: u32,
  },
}
