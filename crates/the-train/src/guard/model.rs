//! [`ModelFrame`]: every unit of a fold, for a model this crate neither trains nor selects.

use std::sync::Arc;

use the_view::Frame;

use super::{GuardError, TrainFrame};
use crate::error::TrainError;

/// A folded frame with every unit, held-out ones included, for embedding by a model that is not a run's: weights
/// imported or loaded from a file.
///
/// Nothing that trains, fits or selects is handed one: the only reader embeds with fixed weights, and stores what
/// it makes under its own kind, which no held-out evaluation accepts.
#[derive(Clone, Debug)]
pub(crate) struct ModelFrame {
  /// Every unit of the fold, as the feed reads it.
  frame: Arc<TrainFrame>,
}

impl ModelFrame {
  /// Every unit of `frame`'s fold that has a role: a model's embedding of the fold reads no gallery-only unit.
  ///
  /// # Errors
  ///
  /// [`GuardError::NotFolded`] for a frame outside any fold, which has no roles to report.
  pub(crate) fn new(frame: Frame) -> Result<Self, TrainError> {
    if frame.fold_index().is_none() {
      return Err(GuardError::NotFolded.into());
    }

    Ok(Self {
      frame: Arc::new(TrainFrame::scoring(frame, false)?),
    })
  }

  /// The frame as the feed reads it.
  pub(crate) const fn frame(&self) -> &Arc<TrainFrame> {
    &self.frame
  }
}
