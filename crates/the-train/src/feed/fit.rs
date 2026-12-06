//! The fit as tables for the device: each window's class (its fit group and recording) and the [`FitTables`] the
//! feed hands to [`FitOp`](the_nn::batch::FitOp) once per run.

use std::collections::BTreeMap;

use the_nn::batch::{FitScale, FitTables};
use the_view::{Fitted, Frame, Per, Transform, epoch};

use super::FeedError;
use crate::error::TrainError;
use crate::guard::TrainFrame;

/// Each epoch row's class, and the fit's tables over those classes.
#[derive(Clone, Debug)]
pub struct FitClasses {
  /// Each epoch row's class, indexed by row; 0 for a row not classed.
  pub class_of: Vec<u16>,
  /// The tables, one row of `class_group` and `class_recording` per class.
  pub tables: FitTables,
}

/// The classes of the training and validation epochs of `frame` under `fitted`, and the fit's tables.
///
/// # Errors
///
/// The errors of [`fit_classes`].
pub(crate) fn classes(frame: &TrainFrame, fitted: Option<&Fitted>) -> Result<FitClasses, TrainError> {
  fit_classes(frame.frame(), frame.epochs(), fitted)
}

/// The classes of epochs `rows` of `view` under `fitted` (`None`: an identity fit), and the fit's tables for
/// [`FitOp`](the_nn::batch::FitOp). The tables hold no sample.
///
/// A class is a (fit group, recording) pair: the group says what is subtracted and scaled, the recording which
/// channels are good. The fit's clamp travels in the tables, so the device holds values where [`Fitted`] does.
///
/// # Errors
///
/// [`FeedError::Fit`] for a fit made in another frame, an epoch whose subject the fit has no group for, or more
/// classes than a `u16` numbers; the errors of [`Frame::good_channels`] and of
/// [`FitTables::check`](the_nn::batch::FitTables::check).
pub fn fit_classes(view: &Frame, rows: &[u32], fitted: Option<&Fitted>) -> Result<FitClasses, TrainError> {
  if let Some(fitted) = fitted
    && fitted.frame() != view.id()
  {
    return Err(
      FeedError::Fit(format!(
        "the fit was made in frame {}, not this one ({})",
        fitted.frame(),
        view.id()
      ))
      .into(),
    );
  }

  let table = view.epochs().table();
  let channels = view.channels().len();

  // (group, recording) of every epoch, in row order; the classes are their sorted distinct pairs.
  let mut pairs = Vec::with_capacity(rows.len());

  for &row in rows {
    let recording = table
      .get(row as usize)
      .and_then(|entry| u32::try_from(entry[epoch::RECORDING]).ok())
      .ok_or_else(|| FeedError::Fit(format!("epoch {row} has no recording")))?;
    let subject = view.subject(row).unwrap_or(the_view::UNSET);
    let group = match fitted {
      Some(fitted) => group_of(fitted, subject)
        .ok_or_else(|| FeedError::Fit(format!("the fit has no group for subject {subject} of epoch {row}")))?,
      None => 0,
    };

    pairs.push((row, group, recording));
  }

  let mut ids: BTreeMap<(u32, u32), u16> = pairs
    .iter()
    .map(|&(_, group, recording)| ((group, recording), 0))
    .collect();
  // Each recording's row of the good-channel table: its rank among the recordings training reads.
  let mut recordings: BTreeMap<u32, u32> = pairs.iter().map(|&(_, _, recording)| (recording, 0)).collect();

  for (at, row) in recordings.values_mut().enumerate() {
    *row = u32::try_from(at).unwrap_or(u32::MAX);
  }

  for (at, id) in ids.values_mut().enumerate() {
    *id = u16::try_from(at).map_err(|_| FeedError::Fit("more than 65,536 fit classes".to_owned()))?;
  }

  let mut class_of = vec![0_u16; view.lengths().len()];

  for &(row, group, recording) in &pairs {
    class_of[row as usize] = ids[&(group, recording)];
  }

  let mut good = Vec::with_capacity(recordings.len() * channels);

  for &recording in recordings.keys() {
    good.extend(view.good_channels(recording)?.into_iter().map(u8::from));
  }

  let groups = fitted.map_or(1, |fitted| fitted.groups().len());
  let (shift, scale) = match fitted {
    Some(fitted) => {
      let shift = (0..groups)
        .flat_map(|group| fitted.shift(group).iter().copied())
        .collect();
      let values = (0..groups)
        .flat_map(|group| fitted.matrix(group).iter().copied())
        .collect();
      let scale = match fitted.report().fit.transform() {
        Transform::ZScore => FitScale::Diagonal(values),
        Transform::Euclidean { .. } => FitScale::Full(values),
      };

      (shift, scale)
    }
    None => (vec![0.0; channels], FitScale::Diagonal(vec![1.0; channels])),
  };

  let tables = FitTables {
    shift,
    scale,
    good,
    class_group: ids.keys().map(|&(group, _)| group).collect(),
    class_recording: ids.keys().map(|(_, recording)| recordings[recording]).collect(),
    channels,
    clamp: fitted.and_then(Fitted::clamp),
  };
  tables.check()?;

  Ok(FitClasses { class_of, tables })
}

/// The group of `fitted` that applies to an epoch of `subject`: the pooled group, or the subject's, when it saw at
/// least one valid row.
fn group_of(fitted: &Fitted, subject: u32) -> Option<u32> {
  let group = match fitted.report().fit.per() {
    Per::Pool => Some(0),
    Per::Subject => fitted.groups().binary_search(&subject).ok(),
  }?;

  fitted
    .report()
    .groups
    .get(group)
    .filter(|seen| seen.rows > 0)
    .and_then(|_| u32::try_from(group).ok())
}
