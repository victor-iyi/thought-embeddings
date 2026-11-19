//! How a frame reads its stream before anything is fitted or packed: the channels it keeps, the [`Reference`] they
//! are re-expressed against, and the rate they are resampled to ([`Signal`]).
//!
//! Every choice is read from each recording's montage and rate; nothing names a channel count, a rate or a cap.

use serde::{Deserialize, Serialize};
use the_ir::{ChannelStatus, Montage, StreamKind};

/// The reference a frame re-expresses its channels against.
///
/// # Examples
///
/// ```
/// use the_view::Reference;
///
/// let json = serde_json::to_string(&Reference::Channel("Cz".into()))?;
/// assert_eq!(json, r#"{"channel":"Cz"}"#);
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reference {
  /// As the dataset released it: nothing is subtracted.
  #[default]
  Native,
  /// The common average: each sample row's mean over the good kept channels is subtracted from them.
  Average,
  /// One kept channel, by name: its value is subtracted from every good kept channel, so it reads zero after.
  Channel(String),
}

/// How a frame reads its stream: the [`Reference`], and the rate every recording is resampled to.
///
/// [`Signal::default`] changes nothing: the native reference at each recording's own rate.
///
/// # Examples
///
/// ```
/// use the_view::{Reference, Signal};
///
/// let signal = Signal::default().reference(Reference::Average).rate(250.0);
/// assert_eq!((signal.reference_of(), signal.rate_hz()), (&Reference::Average, Some(250.0)));
/// ```
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Signal {
  /// The reference.
  reference: Reference,
  /// The rate to resample to, in Hz; `None` keeps each recording's own.
  rate_hz: Option<f64>,
}

impl Signal {
  /// The same signal re-expressed against `reference`.
  #[must_use]
  pub fn reference(mut self, reference: Reference) -> Self {
    self.reference = reference;

    self
  }

  /// The same signal resampled to `hz`.
  ///
  /// A frame refuses a rate that is not finite and positive, or that is no ratio of small whole numbers to a
  /// recording's own rate.
  #[must_use]
  pub fn rate(mut self, hz: f64) -> Self {
    self.rate_hz = Some(hz);

    self
  }

  /// The reference.
  #[must_use]
  pub fn reference_of(&self) -> &Reference {
    &self.reference
  }

  /// The rate asked for, in Hz, or `None` for each recording's own.
  #[must_use]
  pub fn rate_hz(&self) -> Option<f64> {
    self.rate_hz
  }
}

/// How one row's kept channels are re-referenced, resolved once per recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
  /// Nothing is subtracted.
  Native,
  /// The good channels' mean is subtracted.
  Average,
  /// The kept channel at this index is subtracted.
  Channel(usize),
}

/// One recording's kept channels: which input columns they are, which are good, and how they are re-referenced.
#[derive(Debug, Clone)]
pub(crate) struct Kept {
  /// The input column of each kept channel.
  columns: Vec<usize>,
  /// Whether each kept channel is good; a bad one reads zero and enters no reference or fit.
  good: Vec<bool>,
  /// The reference, resolved.
  mode: Mode,
}

/// The kept channels of a stream of `kind` with `montage`, as (input column, name): its neural channels for a neural
/// stream, every channel otherwise.
pub(crate) fn kept(kind: StreamKind, montage: &Montage) -> Vec<(usize, &str)> {
  montage
    .channels
    .iter()
    .enumerate()
    .filter(|(_, channel)| kind != StreamKind::Neural || channel.kind.is_neural())
    .map(|(column, channel)| (column, channel.name.as_str()))
    .collect()
}

impl Kept {
  /// The kept channels of a stream of `kind` with `montage`, re-referenced against `reference`.
  ///
  /// # Errors
  ///
  /// A message if `reference` names a channel that is not kept, or that is bad, or a reference other than the native
  /// one is asked of a stream that is not neural or whose good kept channels mix kinds or units.
  pub(crate) fn new(kind: StreamKind, montage: &Montage, reference: &Reference) -> Result<Self, String> {
    let kept = kept(kind, montage);
    let columns: Vec<usize> = kept.iter().map(|&(column, _)| column).collect();

    let good: Vec<bool> = columns
      .iter()
      .map(|&column| montage.channels[column].status != ChannelStatus::Bad)
      .collect();

    // A reference subtracts one channel's value, or a mean, from the others: it means something only among channels
    // of one kind measured in one unit, on a neural stream.
    if *reference != Reference::Native {
      if kind != StreamKind::Neural {
        return Err(format!(
          "a {} stream is not re-referenced: only a neural one is",
          kind.name()
        ));
      }

      let mut kinds = columns
        .iter()
        .zip(&good)
        .filter(|&(_, &good)| good)
        .map(|(&column, _)| (montage.channels[column].kind, montage.channels[column].unit));

      if let Some(first) = kinds.next()
        && kinds.any(|other| other != first)
      {
        return Err("the kept channels mix kinds or units, so one reference cannot serve them all".to_owned());
      }
    }

    let mode = match reference {
      Reference::Native => Mode::Native,
      Reference::Average => Mode::Average,
      Reference::Channel(name) => {
        let at = kept
          .iter()
          .position(|&(_, kept)| kept == name)
          .ok_or_else(|| format!("reference channel {name} is not among the kept channels"))?;

        if !good[at] {
          return Err(format!("reference channel {name} is marked bad"));
        }

        Mode::Channel(at)
      }
    };

    Ok(Self { columns, good, mode })
  }

  /// Whether each kept channel is good.
  pub(crate) fn good(&self) -> &[bool] {
    &self.good
  }

  /// Whether input row `input` is valid: every good kept value finite, as [`row`](Self::row) finds it.
  #[inline]
  pub(crate) fn valid(&self, input: &[f32]) -> bool {
    self
      .columns
      .iter()
      .zip(&self.good)
      .all(|(&column, &good)| !good || input[column].is_finite())
  }

  /// Reads one input row into `out`, one value per kept channel, re-referenced; bad channels read zero.
  ///
  /// Returns false, with `out` in an unspecified state, if any good kept value is not finite: such a row is
  /// invalid as a whole, since a reference over it would spread the gap to every channel.
  #[inline]
  pub(crate) fn row(&self, input: &[f32], out: &mut [f32]) -> bool {
    let mut finite = true;

    for ((value, &column), &good) in out.iter_mut().zip(&self.columns).zip(&self.good) {
      *value = if good { input[column] } else { 0.0 };
      finite &= value.is_finite();
    }

    if !finite {
      return false;
    }

    let shift = match self.mode {
      Mode::Native => return true,
      Mode::Channel(at) => f64::from(out[at]),
      Mode::Average => {
        let (sum, count) = out
          .iter()
          .zip(&self.good)
          .filter(|&(_, &good)| good)
          .fold((0.0_f64, 0_u32), |(sum, count), (&value, _)| {
            (sum + f64::from(value), count + 1)
          });

        if count == 0 {
          return true;
        }

        sum / f64::from(count)
      }
    };

    for (value, &good) in out.iter_mut().zip(&self.good) {
      if good {
        // The shift is a mean or one sample of f32 values, so it is in f32's range.
        #[expect(clippy::cast_possible_truncation, reason = "a mean of f32 values fits an f32")]
        let shifted = (f64::from(*value) - shift) as f32;
        *value = shifted;
      }
    }

    true
  }
}

#[cfg(test)]
mod tests {
  use the_ir::{Channel, ChannelKind, Unit};

  use super::*;

  /// A montage of two EEG channels, an EOG channel between them, and a bad EEG channel.
  fn montage() -> Montage {
    let channel = |name: &str, kind| Channel::new(name, kind, Unit::Microvolt);
    let bad = Channel {
      status: ChannelStatus::Bad,
      ..channel("Oz", ChannelKind::Eeg)
    };

    Montage::new(
      "test",
      vec![
        channel("Fz", ChannelKind::Eeg),
        channel("EOG", ChannelKind::Eog),
        channel("Cz", ChannelKind::Eeg),
        bad,
      ],
    )
  }

  #[test]
  fn a_neural_stream_keeps_its_neural_channels_and_a_bad_one_reads_zero() -> Result<(), String> {
    let kept = Kept::new(StreamKind::Neural, &montage(), &Reference::Native)?;
    let mut out = [9.0; 3];

    assert!(kept.row(&[1.0, 50.0, 3.0, 7.0], &mut out));
    assert_eq!(out, [1.0, 3.0, 0.0], "EOG dropped, Oz bad");

    let all = Kept::new(StreamKind::Auxiliary, &montage(), &Reference::Native)?;
    assert_eq!(all.good().len(), 4, "another kind of stream keeps every channel");

    Ok(())
  }

  #[test]
  fn references_subtract_the_good_channels_mean_or_one_channel() -> Result<(), String> {
    let mut out = [0.0; 3];

    let average = Kept::new(StreamKind::Neural, &montage(), &Reference::Average)?;
    assert!(average.row(&[1.0, 50.0, 3.0, 7.0], &mut out));
    assert_eq!(out, [-1.0, 1.0, 0.0], "the mean of Fz and Cz, not of the bad Oz");

    let cz = Kept::new(StreamKind::Neural, &montage(), &Reference::Channel("Cz".into()))?;
    assert!(cz.row(&[1.0, 50.0, 3.0, 7.0], &mut out));
    assert_eq!(out, [-2.0, 0.0, 0.0]);

    assert!(
      Kept::new(StreamKind::Neural, &montage(), &Reference::Channel("EOG".into())).is_err(),
      "not kept"
    );
    assert!(
      Kept::new(StreamKind::Neural, &montage(), &Reference::Channel("Oz".into())).is_err(),
      "bad"
    );

    Ok(())
  }

  #[test]
  fn a_row_with_a_gap_in_a_good_channel_is_invalid_and_a_gap_in_a_bad_one_is_not() -> Result<(), String> {
    let kept = Kept::new(StreamKind::Neural, &montage(), &Reference::Average)?;
    let mut out = [0.0; 3];

    assert!(!kept.row(&[f32::NAN, 0.0, 1.0, 1.0], &mut out));
    assert!(
      kept.row(&[1.0, f32::NAN, 1.0, f32::NAN], &mut out),
      "EOG is not kept, Oz is bad"
    );

    // Validity alone agrees with reading the row.
    for input in [
      [f32::NAN, 0.0, 1.0, 1.0],
      [1.0, f32::NAN, 1.0, f32::NAN],
      [1.0, 2.0, f32::INFINITY, 0.0],
    ] {
      assert_eq!(kept.valid(&input), kept.row(&input, &mut out), "{input:?}");
    }

    Ok(())
  }
}
