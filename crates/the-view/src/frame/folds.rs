//! [`Frame::folds`]: one frame inside many folds of a split in one call, each with its fit.

use rayon::prelude::*;

use super::Frame;
use crate::error::ViewError;
use crate::masks::Masks;
use crate::splits::Splits;
use crate::transform::{Fit, Fitted};

/// A frame inside one fold, and the fit made in it when one was asked for.
#[derive(Debug, Clone)]
pub struct FoldFrame {
  /// The fold's index in the split.
  pub fold: usize,
  /// The frame inside that fold.
  pub frame: Frame,
  /// The fit made in `frame`, when one was asked for.
  pub fitted: Option<Fitted>,
}

impl Frame {
  /// This frame inside each of `folds` of `splits`, in the order given, each with `fit` fitted in it.
  ///
  /// Each entry is what [`Frame::fold`] and then [`Frame::fit`] return for that fold: the frames are derived side by
  /// side, the fits made one after another in the order given.
  ///
  /// # Errors
  ///
  /// The error of the first fold in `folds` whose frame [`Frame::fold`] refuses, before any fit; then the error of
  /// the first fit that fails, as [`Frame::fit`] gives it.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Epoch, Fit, Protocol, Signal, Split, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::trial_cohort(&store, "trials")?;
  ///
  /// let view = View::open(&store, "trials")?;
  /// let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  /// let masks = view.masks(&epochs, EventKind::Trial)?;
  /// let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;
  /// let frame = view.frame(&epochs, &Signal::default())?;
  ///
  /// let folded = frame.folds(&masks, &splits, &[2, 0], Some(&Fit::zscore()))?;
  /// assert_eq!(folded.iter().map(|f| f.fold).collect::<Vec<_>>(), [2, 0]);
  /// assert!(folded.iter().all(|f| f.fitted.as_ref().is_some_and(|fit| fit.frame() == f.frame.id())));
  /// # Ok(())
  /// # }
  /// ```
  pub fn folds(
    &self,
    masks: &Masks,
    splits: &Splits,
    folds: &[usize],
    fit: Option<&Fit>,
  ) -> Result<Vec<FoldFrame>, ViewError> {
    let framed: Vec<Result<Frame, ViewError>> = folds
      .par_iter()
      .map(|&fold| self.clone().fold(masks, splits, fold))
      .collect();

    let framed = framed.into_iter().collect::<Result<Vec<Frame>, ViewError>>()?;

    // One fit at a time, in fold order: each already runs on every core and holds its own sums, so fits side by side
    // would multiply the memory for no gain.
    folds
      .iter()
      .zip(framed)
      .map(|(&fold, frame)| {
        let fitted = fit.map(|fit| frame.fit(fit)).transpose()?;

        Ok(FoldFrame { fold, frame, fitted })
      })
      .collect()
  }
}
