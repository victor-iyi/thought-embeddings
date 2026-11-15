//! Channels by name, kind, unit and position: what lets one model read many caps, whatever the montage.
//!
//! A [`Montage`] lists a stream's channels in the order of its sample columns. Positions are stated in a [`Frame`]
//! and qualified by their [`PositionsProvenance`]; only positions the source itself records count as complete.
//!
//! ```
//! use the_ir::{Channel, ChannelKind, Frame, Montage, PositionsProvenance, Unit};
//!
//! let channels = vec![
//!   Channel::new("Cz", ChannelKind::Eeg, Unit::Microvolt).at([0.0, 0.0, 0.095]),
//!   Channel::new("VEOG", ChannelKind::Eog, Unit::Microvolt),
//! ];
//! let montage = Montage {
//!   reference: Some("average".into()),
//!   ..Montage::new("two electrodes", channels).positioned(
//!     Frame::HeadMetres,
//!     PositionsProvenance::Digitised,
//!     "digitiser, session 1",
//!   )
//! };
//! assert_eq!(montage.neural_channels(), 1);
//! assert!(montage.positions_complete(), "an EOG channel needs no position");
//! ```

mod csv;

use serde::{Deserialize, Serialize};

pub use csv::{CHANNEL_TABLE, CHANNEL_TABLE_HEADER, channels_from_csv};

/// What a channel measures; [`is_neural`](Self::is_neural) says which kinds models read.
///
/// # Examples
///
/// ```
/// use the_ir::ChannelKind;
///
/// assert!(ChannelKind::Ieeg.is_neural());
/// assert!(!ChannelKind::GazeX.is_neural());
/// assert_eq!(serde_json::to_string(&ChannelKind::MegGrad).unwrap(), r#""meg_grad""#);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelKind {
  /// A scalp EEG electrode.
  Eeg,
  /// An MEG magnetometer.
  MegMag,
  /// An MEG planar gradiometer.
  MegGrad,
  /// An intracranial contact.
  Ieeg,
  /// Electro-oculogram.
  Eog,
  /// Electrocardiogram.
  Ecg,
  /// Electromyogram.
  Emg,
  /// A reference channel.
  Ref,
  /// Horizontal gaze position.
  GazeX,
  /// Vertical gaze position.
  GazeY,
  /// Pupil size.
  Pupil,
  /// A time stamp recorded as a channel.
  Time,
  /// An audio waveform or envelope.
  Audio,
  /// Anything else.
  Misc,
}

impl ChannelKind {
  /// Whether the channel records brain activity, so models read it and positions matter for it.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::ChannelKind;
  ///
  /// assert!(ChannelKind::MegGrad.is_neural());
  /// assert!(!ChannelKind::Eog.is_neural());
  /// ```
  #[must_use]
  pub const fn is_neural(self) -> bool {
    matches!(self, Self::Eeg | Self::MegMag | Self::MegGrad | Self::Ieeg)
  }
}

/// The physical unit a channel's samples are stored in.
///
/// # Examples
///
/// ```
/// use the_ir::Unit;
///
/// assert_eq!(serde_json::to_string(&Unit::TeslaPerMetre).unwrap(), r#""tesla_per_metre""#);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
  /// Microvolts.
  Microvolt,
  /// Volts.
  Volt,
  /// Tesla (magnetometers).
  Tesla,
  /// Tesla per metre (gradiometers).
  TeslaPerMetre,
  /// Screen pixels.
  Pixel,
  /// Milliseconds.
  Millisecond,
  /// A device's own scale, with no physical unit (pupil area, say).
  Arbitrary,
}

/// The coordinate system electrode positions are given in; every position of a [`Montage`] is in its one frame.
///
/// # Examples
///
/// ```
/// use the_ir::Frame;
///
/// assert_eq!(serde_json::to_string(&Frame::HeadUnitSphere).unwrap(), r#""head_unit_sphere""#);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Frame {
  /// Head coordinates in metres: x towards the right ear, y towards the nasion, z up.
  HeadMetres,
  /// The same axes, scaled so the electrodes lie on (or near) the unit sphere; only directions are meaningful.
  HeadUnitSphere,
  /// MNI template space, in metres.
  MniMetres,
}

/// How a montage's positions were obtained, from strongest to weakest.
///
/// # Examples
///
/// ```
/// use the_ir::PositionsProvenance;
///
/// // Declared from strongest to weakest, so the order compares them.
/// assert!(PositionsProvenance::Digitised < PositionsProvenance::Template);
/// assert!(PositionsProvenance::Template < PositionsProvenance::Inferred);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PositionsProvenance {
  /// Measured on each subject's head (a digitiser, a photogrammetry rig, MEG head-position coils).
  Digitised,
  /// A cap's template positions, as the source itself records them for these channels.
  Template,
  /// Reconstructed by a rule the source does not confirm (which channels were kept, in which order).
  ///
  /// Never enough for a claim about montages.
  Inferred,
}

/// Whether a channel's samples are as recorded; [`Good`](Self::Good) when a source says nothing.
///
/// # Examples
///
/// ```
/// use the_ir::ChannelStatus;
///
/// assert_eq!(ChannelStatus::default(), ChannelStatus::Good);
/// assert_eq!(serde_json::to_string(&ChannelStatus::Interpolated).unwrap(), r#""interpolated""#);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelStatus {
  /// Recorded and kept.
  #[default]
  Good,
  /// Marked bad by the source and left as recorded; views exclude it.
  Bad,
  /// Marked bad and replaced by the source with an interpolation of its neighbours: not independent evidence.
  Interpolated,
  /// The source does not say whether the channel was interpolated (it interpolated some, and the list is not released).
  Unknown,
}

/// One channel: one column of a stream's samples.
///
/// # Examples
///
/// ```
/// use the_ir::{Channel, ChannelKind, ChannelStatus, Unit};
///
/// let cz = Channel::new("Cz", ChannelKind::Eeg, Unit::Microvolt).at([0.0, 0.0, 0.095]);
/// assert_eq!((cz.position, cz.orientation, cz.status), (Some([0.0, 0.0, 0.095]), None, ChannelStatus::Good));
///
/// // Any other field is set with struct update syntax.
/// let bad = Channel { status: ChannelStatus::Bad, ..Channel::new("Pz", ChannelKind::Eeg, Unit::Microvolt) };
/// assert_eq!(bad.position, None);
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Channel {
  /// The channel's name in the source (`E1`, `Cz`, `MEG0113`, `gaze_x`).
  pub name: String,
  /// What it measures.
  pub kind: ChannelKind,
  /// The unit of its samples.
  pub unit: Unit,
  /// Its position `[x, y, z]` in the montage's [`Frame`] (metres, or unit-sphere directions), if known.
  pub position: Option<[f64; 3]>,
  /// The sensor's orientation (a unit normal), for MEG coils; `None` for electrodes.
  #[serde(default)]
  pub orientation: Option<[f64; 3]>,
  /// Whether its samples are as recorded.
  #[serde(default)]
  pub status: ChannelStatus,
}

/// The channels of one stream, in the order of its sample columns, with where their positions come from.
///
/// # Examples
///
/// ```
/// use the_ir::{Channel, ChannelKind, Frame, Montage, PositionsProvenance, Unit};
///
/// let channels = vec![Channel::new("Cz", ChannelKind::Eeg, Unit::Microvolt).at([0.0, 0.0, 0.095])];
/// let bare = Montage::new("one electrode", channels);
/// assert_eq!((bare.frame, bare.provenance, bare.reference.as_deref()), (None, None, None));
/// assert!(!bare.positions_complete(), "no frame is stated yet");
///
/// let placed = bare.positioned(Frame::HeadMetres, PositionsProvenance::Template, "the cap's data sheet");
/// assert!(placed.positions_complete());
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Montage {
  /// A name for the layout, such as `EGI HydroCel GSN 128 (105 retained)`.
  pub name: String,
  /// The frame of every position, or `None` when no channel has one.
  pub frame: Option<Frame>,
  /// How the positions were obtained, or `None` when no channel has one.
  pub provenance: Option<PositionsProvenance>,
  /// Where the positions come from, in words a reader can follow to the source.
  pub positions_source: String,
  /// The reference the samples were recorded or released against (`Cz`, `average`, `linked mastoids`), if known.
  pub reference: Option<String>,
  /// The channels, one per sample column.
  pub channels: Vec<Channel>,
}

impl Channel {
  /// A channel called `name` that measures `kind` in `unit`.
  ///
  /// It has no position and no orientation, and its status is [`ChannelStatus::Good`]. See the [`Channel`] example.
  #[must_use]
  pub fn new(name: impl Into<String>, kind: ChannelKind, unit: Unit) -> Self {
    Self {
      name: name.into(),
      kind,
      unit,
      position: None,
      orientation: None,
      status: ChannelStatus::Good,
    }
  }

  /// The channel placed at `position`, `[x, y, z]` in its montage's [`Frame`].
  ///
  /// See the [`Channel`] example.
  #[must_use]
  pub fn at(mut self, position: [f64; 3]) -> Self {
    self.position = Some(position);

    self
  }
}

impl Montage {
  /// A montage called `name` of `channels`, one per sample column.
  ///
  /// It has no frame, no positions provenance and no reference, and its `positions_source` says `none`. See the
  /// [`Montage`] example.
  #[must_use]
  pub fn new(name: impl Into<String>, channels: Vec<Channel>) -> Self {
    Self {
      name: name.into(),
      frame: None,
      provenance: None,
      positions_source: "none".to_owned(),
      reference: None,
      channels,
    }
  }

  /// The montage with its positions stated in `frame`.
  ///
  /// `provenance` says how the positions were obtained. `source` says where they come from, in words a reader can
  /// follow. See the [`Montage`] example.
  #[must_use]
  pub fn positioned(mut self, frame: Frame, provenance: PositionsProvenance, source: impl Into<String>) -> Self {
    self.frame = Some(frame);
    self.provenance = Some(provenance);
    self.positions_source = source.into();

    self
  }

  /// Whether every neural channel has a position the source records (digitised, or its own template).
  ///
  /// This is the condition for a geometric (montage-agnostic) encoding and for any claim about montages.
  ///
  /// It needs a [`frame`](Self::frame), a [`Digitised`](PositionsProvenance::Digitised) or
  /// [`Template`](PositionsProvenance::Template) provenance, and a finite position on every neural channel not
  /// marked [`Bad`](ChannelStatus::Bad) (views exclude bad channels, so their positions do not matter). A montage
  /// without neural channels is complete when the frame and provenance are.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Frame, Montage, PositionsProvenance};
  ///
  /// let mut montage =
  ///   Montage::new("none", vec![]).positioned(Frame::HeadMetres, PositionsProvenance::Inferred, "guessed");
  /// assert!(!montage.positions_complete(), "an inferred mapping never counts");
  /// montage.provenance = Some(PositionsProvenance::Template);
  /// assert!(montage.positions_complete());
  /// ```
  #[must_use]
  pub fn positions_complete(&self) -> bool {
    self.frame.is_some()
      && matches!(
        self.provenance,
        Some(PositionsProvenance::Digitised | PositionsProvenance::Template)
      )
      && self
        .channels
        .iter()
        .filter(|channel| channel.kind.is_neural() && channel.status != ChannelStatus::Bad)
        .all(|channel| channel.position.is_some_and(|p| p.iter().all(|v| v.is_finite())))
  }

  /// The number of neural channels ([`ChannelKind::is_neural`]), whatever their status.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Channel, ChannelKind, ChannelStatus, Montage, Unit};
  ///
  /// let channel = |name: &str, kind| Channel::new(name, kind, Unit::Microvolt);
  /// let bad = Channel { status: ChannelStatus::Bad, ..channel("Pz", ChannelKind::Eeg) };
  /// let channels = vec![channel("Cz", ChannelKind::Eeg), bad, channel("x", ChannelKind::GazeX)];
  /// let montage = Montage::new("cap and eye", channels);
  /// assert_eq!(montage.neural_channels(), 2, "a bad channel is still neural");
  /// ```
  #[must_use]
  pub fn neural_channels(&self) -> usize {
    self.channels.iter().filter(|channel| channel.kind.is_neural()).count()
  }
}

#[cfg(test)]
mod tests;
