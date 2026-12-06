//! [`HeldOutFrame`]: the one way to the held-out rows of a fold, open only for a run the lifecycle has finished.

use std::sync::Arc;

use the_view::{Frame, Role};

use super::{GuardError, TrainFrame};
use crate::contrastive::card_spec;
use crate::error::TrainError;
use crate::keys::RunSpec;
use crate::lifecycle::FinishedRun;

/// A folded frame with every unit, held-out ones included, for the one held-out evaluation of a finished run.
///
/// It can only be made from a [`FinishedRun`], which only the lifecycle makes once a run's record is published: so
/// nothing that trains, fits or selects can reach a held-out row. Training reads a [`TrainFrame`], which has no
/// accessor that yields one:
///
/// ```compile_fail,E0599
/// fn held_out(frame: &the_train::guard::TrainFrame) -> &[u32] {
///   frame.test()
/// }
/// ```
///
/// and the wider frame inside this one is out of reach:
///
/// ```compile_fail,E0624
/// fn widen(frame: the_view::Frame) -> the_train::guard::TrainFrame {
///   the_train::guard::TrainFrame::scoring(frame, true).unwrap()
/// }
/// ```
#[derive(Clone, Debug)]
pub struct HeldOutFrame {
  /// Every unit of the fold, as the feed reads it.
  frame: Arc<TrainFrame>,
  /// The held-out subject.
  held_out: String,
}

impl HeldOutFrame {
  /// The fold of `frame` for the held-out evaluation of `run`: `frame` must be folded on the subject `run` held out.
  ///
  /// # Errors
  ///
  /// [`GuardError::NotFolded`] for a frame outside any fold, [`GuardError::OtherSplit`] for a frame folded in another
  /// split (protocol, share or seed) than the run's, [`GuardError::OtherFold`] for a frame folded on another subject
  /// than the run's, and the errors of reading the run's record.
  pub fn new(frame: Frame, run: &FinishedRun) -> Result<Self, TrainError> {
    let (spec, _) = card_spec(run)?;

    Self::of(frame, run, &spec)
  }

  /// [`new`](Self::new) with `spec`, the one `run`'s record names, already read from it; `run` is still asked for,
  /// as the proof that the run is finished.
  ///
  /// # Errors
  ///
  /// As [`new`](Self::new), but for reading the record.
  pub(crate) fn of(frame: Frame, _run: &FinishedRun, spec: &RunSpec) -> Result<Self, TrainError> {
    // The split first: a fold of another split (another seed or share of held-out stimuli) can test sentences the
    // run trained on, and nothing about its test subject would show it.
    let wanted = spec.split()?;

    match frame.split() {
      None => return Err(GuardError::NotFolded.into()),
      Some(split) if *split != wanted => {
        return Err(
          GuardError::OtherSplit {
            run: format!("{wanted:?}"),
            frame: format!("{split:?}"),
          }
          .into(),
        );
      }
      Some(_) => {}
    }

    let held = frame
      .role(Role::Test)
      .first()
      .and_then(|&row| frame.subject(row))
      .and_then(|subject| frame.subjects().get(subject as usize).cloned());

    match held {
      None if frame.fold_index().is_none() => return Err(GuardError::NotFolded.into()),
      Some(subject) if subject == spec.held_out => {}
      // A split over stimuli tests every subject: its one fold is named for the stimuli, not a subject.
      Some(_) if spec.held_out == the_view::STIMULI_FOLD => {}
      other => {
        return Err(
          GuardError::OtherFold {
            run: spec.held_out.clone(),
            frame: other.unwrap_or_default(),
          }
          .into(),
        );
      }
    }

    Ok(Self {
      frame: Arc::new(TrainFrame::scoring(frame, true)?),
      held_out: spec.held_out.clone(),
    })
  }

  /// The held-out subject.
  #[must_use]
  pub fn held_out(&self) -> &str {
    &self.held_out
  }

  /// Every unit kept, as rows of the units table, rising.
  #[must_use]
  pub fn units(&self) -> &[u32] {
    self.frame.units()
  }

  /// The frame as the feed reads it; never handed out of the crate.
  pub(crate) fn frame(&self) -> &Arc<TrainFrame> {
    &self.frame
  }
}
