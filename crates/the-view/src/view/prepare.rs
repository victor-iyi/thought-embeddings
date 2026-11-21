//! [`View::prepare`]: every view of one fold in one call, the legs that do not need each other built side by side.

use the_ir::EventKind;

use super::View;
use crate::epochs::{Epoch, Epochs};
use crate::error::ViewError;
use crate::frame::Frame;
use crate::masks::Masks;
use crate::nan_runs::Nan;
use crate::signal::Signal;
use crate::splits::{Split, Splits};
use crate::transform::{Fit, Fitted};

/// What [`View::prepare`] made: every leg of one fold's views, as the single calls return them.
#[derive(Debug)]
pub struct Prepared {
  /// The epochs, as [`View::epochs`] returns them.
  pub epochs: Epochs,
  /// The NaN runs of the epochs' stream, as [`View::nan`] returns them.
  pub nan: Nan,
  /// The masks of the epochs over the unit kind asked for, as [`View::masks`] returns them.
  pub masks: Masks,
  /// The split, as [`View::splits`] returns it.
  pub splits: Splits,
  /// The frame, as [`View::frame`] returns it, inside the fold when one was given ([`Frame::fold`]).
  pub frame: Frame,
  /// The fit made in `frame`, when one was asked for ([`Frame::fit`]).
  pub fitted: Option<Fitted>,
}

impl View {
  /// Every view of one fold, independent legs built side by side; the same artifacts as the single calls.
  ///
  /// The legs are the public calls, so each artifact has the key the single call gives it:
  ///
  /// 1. side by side: [`View::epochs`] of `epoch`, [`View::nan`] of its stream and [`View::splits`] of `split`;
  /// 2. side by side: [`View::masks`] of the epochs over `unit` (it finds the NaN runs open) and [`View::frame`] of
  ///    the epochs read as `signal`;
  /// 3. [`Frame::fold`] into `fold`, when one is given, then [`Frame::fit`] of `fit`, when one is given (outside a
  ///    fold that fit is [`Basis::Unsplit`](crate::Basis::Unsplit)).
  ///
  /// Before them, the recordings a cold build reads are fetched ([`View::prefetch`]) and opened, from the calling
  /// thread. Each leg keeps its own memory bound, so the most held at once is the sum of one level's legs.
  ///
  /// # Errors
  ///
  /// Before any work: [`ViewError::Cancelled`] if the view's token fired, and [`ViewError::Request`] if `fold` is
  /// given and `unit` is not the split's unit kind. Then the error of the prefetch, and when several legs fail, that
  /// of the first in the order epochs, NaN runs, splits, masks, frame, fold, fit. A failed leg does not stop its
  /// siblings; what they built stays in the store.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Basis, Epoch, Fit, Protocol, Signal, Split, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::trial_cohort(&store, "trials")?;
  ///
  /// let view = View::open(&store, "trials")?;
  /// let split = Split::new(Protocol::Loso, EventKind::Trial);
  /// let epoch = Epoch::new(EventKind::Trial, "eeg");
  ///
  /// let fold = view.prepare(&epoch, EventKind::Trial, &split, &Signal::default(), Some(0), Some(&Fit::zscore()))?;
  /// let fitted = fold.fitted.ok_or("a fit was asked for")?;
  /// assert_eq!((fitted.basis(), fitted.frame()), (Basis::TrainSplit, fold.frame.id()));
  ///
  /// // The same artifacts as the single calls.
  /// assert_eq!(fold.epochs.key(), view.epochs(&epoch)?.key());
  /// assert_eq!(fold.splits.key(), view.splits(&split)?.key());
  /// # Ok(())
  /// # }
  /// ```
  pub fn prepare(
    &self,
    epoch: &Epoch,
    unit: EventKind,
    split: &Split,
    signal: &Signal,
    fold: Option<usize>,
    fit: Option<&Fit>,
  ) -> Result<Prepared, ViewError> {
    self.cancel().check()?;

    if fold.is_some() && unit != split.unit {
      return Err(ViewError::Request(format!(
        "masks over {} units cannot be folded by a split of {} units",
        unit.name(),
        split.unit.name()
      )));
    }

    self.prefetch(self.cancel())?;

    // Opened here, one recording per slot, before any leg: legs side by side then only find their recordings open,
    // so no thread holds one slot while it opens a recording and waits for a job that asks for another. A recording
    // that does not open fails the leg that reads it, in leg order, so its error is left to that leg.
    let _opened = self.every_recording();

    // Level 1: nothing here reads another leg's artifact.
    let (epochs, (nan, splits)) = rayon::join(
      || self.epochs(epoch),
      || rayon::join(|| self.nan(&epoch.stream), || self.splits(split)),
    );

    let (epochs, nan, splits) = (epochs?, nan?, splits?);

    // Level 2: both read the epochs; the masks find the NaN runs open, so they are not scanned twice.
    let (masks, frame) = rayon::join(|| self.masks(&epochs, unit), || self.frame(&epochs, signal));
    let (masks, frame) = (masks?, frame?);

    // Level 3: the fold reads the masks and the split, the fit reads the fold.
    let frame = match fold {
      Some(fold) => frame.fold(&masks, &splits, fold)?,
      None => frame,
    };

    let fitted = fit.map(|fit| frame.fit(fit)).transpose()?;

    Ok(Prepared {
      epochs,
      nan,
      masks,
      splits,
      frame,
      fitted,
    })
  }
}
