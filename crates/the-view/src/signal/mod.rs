//! How a frame reads its stream before anything is fitted or packed: the [`Channels`] it keeps, the [`Reference`]
//! they are re-expressed against, the low-pass and rate they are resampled with, and whether each epoch is demeaned
//! ([`Signal`]).
//!
//! Every choice is read from each recording's montage and rate; nothing names a channel count, a rate or a cap.

use serde::{Deserialize, Serialize};
use the_ir::{ChannelKind, ChannelStatus, Montage, StreamKind};
use the_store::Closed;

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

/// Which channels of a neural stream a frame keeps, by kind; any other stream keeps every channel.
///
/// # Examples
///
/// ```
/// use the_ir::ChannelKind;
/// use the_view::Channels;
///
/// assert!(Channels::Neural.keeps(ChannelKind::Eeg) && !Channels::Neural.keeps(ChannelKind::Eog));
/// assert!(Channels::Eog.keeps(ChannelKind::Eog) && !Channels::Eog.keeps(ChannelKind::Eeg));
/// assert_eq!(Channels::Eog.name(), "eog");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Channels {
  /// The neural channels (EEG, MEG, intracranial): what a model of the brain reads.
  #[default]
  Neural,
  /// The electro-oculogram channels alone: what the eyes alone give away, the leak test of a reading model.
  Eog,
}

impl Channels {
  /// Whether a channel of `kind` is kept.
  #[must_use]
  pub const fn keeps(self, kind: ChannelKind) -> bool {
    match self {
      Self::Neural => kind.is_neural(),
      Self::Eog => matches!(kind, ChannelKind::Eog),
    }
  }

  /// Whether this is the default, so a key written before the choice existed stays the same.
  #[must_use]
  pub fn is_neural(&self) -> bool {
    *self == Self::Neural
  }
}

/// How a frame reads its stream: the [`Channels`] it keeps, the [`Reference`], the low-pass and rate every recording
/// is resampled with, and whether each epoch's per-channel mean is removed.
///
/// [`Signal::default`] changes nothing: the neural channels at the native reference, each recording's own rate, no
/// filter and no demeaning. A choice left at its default is not serialised, so it keys as it did before it existed.
///
/// # Examples
///
/// ```
/// use the_view::{Channels, Reference, Signal};
///
/// let signal = Signal::default().reference(Reference::Average).rate(250.0).lowpass(40.0).demean(true);
/// assert_eq!((signal.reference_of(), signal.rate_hz()), (&Reference::Average, Some(250.0)));
/// assert_eq!((signal.lowpass_hz(), signal.demeans(), signal.channels_of()), (Some(40.0), true, Channels::Neural));
///
/// // Defaults key as they always did.
/// assert_eq!(serde_json::to_string(&Signal::default())?, r#"{"reference":"native","rate_hz":null}"#);
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Signal {
  /// The reference.
  reference: Reference,
  /// The rate to resample to, in Hz; `None` keeps each recording's own.
  rate_hz: Option<f64>,
  /// The low-pass cutoff in Hz, applied with the resampling filter before any epoch is cut; `None` filters only as
  /// a rate change needs.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  lowpass_hz: Option<f64>,
  /// Whether each epoch's per-channel mean, over its valid rows, is subtracted.
  #[serde(default, skip_serializing_if = "std::ops::Not::not")]
  demean: bool,
  /// The channels kept.
  #[serde(default, skip_serializing_if = "Channels::is_neural")]
  channels: Channels,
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

  /// The same signal low-passed at `hz` before it is resampled and cut into epochs.
  ///
  /// A frame refuses a cutoff that is not finite and positive. A cutoff at or above what the rate change filters
  /// anyway changes nothing.
  #[must_use]
  pub fn lowpass(mut self, hz: f64) -> Self {
    self.lowpass_hz = Some(hz);

    self
  }

  /// The same signal with each epoch's per-channel mean removed (`true`) or kept.
  #[must_use]
  pub fn demean(mut self, on: bool) -> Self {
    self.demean = on;

    self
  }

  /// The same signal keeping `channels`.
  #[must_use]
  pub fn channels(mut self, channels: Channels) -> Self {
    self.channels = channels;

    self
  }

  /// The low-pass cutoff asked for, in Hz.
  #[must_use]
  pub fn lowpass_hz(&self) -> Option<f64> {
    self.lowpass_hz
  }

  /// Whether each epoch is demeaned.
  #[must_use]
  pub fn demeans(&self) -> bool {
    self.demean
  }

  /// The channels kept.
  #[must_use]
  pub fn channels_of(&self) -> Channels {
    self.channels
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

/// The kept channels of a stream of `kind` with `montage`, as (input column, name): the channels `channels` keeps
/// for a neural stream, every channel otherwise.
pub(crate) fn kept(kind: StreamKind, montage: &Montage, channels: Channels) -> Vec<(usize, &str)> {
  montage
    .channels
    .iter()
    .enumerate()
    .filter(|(_, channel)| kind != StreamKind::Neural || channels.keeps(channel.kind))
    .map(|(column, channel)| (column, channel.name.as_str()))
    .collect()
}

impl Kept {
  /// The kept channels of a stream of `kind` with `montage`, those `signal` keeps re-referenced as it says.
  ///
  /// # Errors
  ///
  /// A message if the reference names a channel that is not kept, or that is bad, or a reference other than the
  /// native one is asked of a stream that is not neural or whose good kept channels mix kinds or units.
  pub(crate) fn new(kind: StreamKind, montage: &Montage, signal: &Signal) -> Result<Self, String> {
    let reference = signal.reference_of();
    let kept = kept(kind, montage, signal.channels_of());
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

  /// The input column of each kept channel.
  pub(crate) fn columns(&self) -> &[usize] {
    &self.columns
  }

  /// Whether each kept channel is good.
  pub(crate) fn good(&self) -> &[bool] {
    &self.good
  }

  /// Whether input row `input` is valid: every good kept value finite. A row with a gap is invalid as a whole, since a
  /// reference over it would spread the gap to every channel.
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
  /// Returns false, with `out` left as it was, if the row is not [`valid`](Self::valid).
  #[inline]
  pub(crate) fn row(&self, input: &[f32], out: &mut [f32]) -> bool {
    if !self.valid(input) {
      return false;
    }

    self.fill(input, out);

    true
  }

  /// [`row`](Self::row) of an input row already known to be [`valid`](Self::valid): the same values, without looking
  /// at the row's validity again.
  #[inline]
  pub(crate) fn fill(&self, input: &[f32], out: &mut [f32]) {
    for ((value, &column), &good) in out.iter_mut().zip(&self.columns).zip(&self.good) {
      *value = if good { input[column] } else { 0.0 };
    }

    let shift = match self.mode {
      Mode::Native => return,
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
          return;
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
  }
}

#[cfg(test)]
mod tests;
