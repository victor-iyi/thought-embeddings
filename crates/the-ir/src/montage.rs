//! Channels by name, kind, unit and position: what lets one model read many caps, whatever the montage.
//!
//! A [`Montage`] lists a stream's channels in the order of its sample columns. Positions are stated in a [`Frame`]
//! and qualified by their [`PositionsProvenance`]; only positions the source itself records count as complete.
//!
//! ```
//! use the_ir::{Channel, ChannelKind, ChannelStatus, Frame, Montage, PositionsProvenance, Unit};
//!
//! let montage = Montage {
//!   name: "two electrodes".into(),
//!   frame: Some(Frame::HeadMetres),
//!   provenance: Some(PositionsProvenance::Digitised),
//!   positions_source: "digitiser, session 1".into(),
//!   reference: Some("average".into()),
//!   channels: vec![
//!     Channel {
//!       name: "Cz".into(),
//!       kind: ChannelKind::Eeg,
//!       unit: Unit::Microvolt,
//!       position: Some([0.0, 0.0, 0.095]),
//!       orientation: None,
//!       status: ChannelStatus::Good,
//!     },
//!     Channel {
//!       name: "VEOG".into(),
//!       kind: ChannelKind::Eog,
//!       unit: Unit::Microvolt,
//!       position: None,
//!       orientation: None,
//!       status: ChannelStatus::Good,
//!     },
//!   ],
//! };
//! assert_eq!(montage.neural_channels(), 1);
//! assert!(montage.positions_complete(), "an EOG channel needs no position");
//! ```

use serde::{Deserialize, Serialize};

/// What a channel measures; [`is_neural`](Self::is_neural) says which kinds models read.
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PositionsProvenance {
  /// Measured on each subject's head (a digitiser, a photogrammetry rig, MEG head-position coils).
  Digitised,
  /// A cap's template positions, as the source itself records them for these channels.
  Template,
  /// Reconstructed by a rule the source does not confirm (which channels were kept, in which order): never enough for
  /// a claim about montages.
  Inferred,
}

/// Whether a channel's samples are as recorded; [`Good`](Self::Good) when a source says nothing.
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

impl Montage {
  /// Whether every neural channel has a position the source records (digitised or its own template): the condition
  /// for a geometric (montage-agnostic) encoding and for any claim about montages.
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
  /// let mut montage = Montage {
  ///   name: "none".into(),
  ///   frame: Some(Frame::HeadMetres),
  ///   provenance: Some(PositionsProvenance::Inferred),
  ///   positions_source: "guessed from channel order".into(),
  ///   reference: None,
  ///   channels: vec![],
  /// };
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
  /// let channel = |name: &str, kind, status| Channel {
  ///   name: name.into(),
  ///   kind,
  ///   unit: Unit::Microvolt,
  ///   position: None,
  ///   orientation: None,
  ///   status,
  /// };
  /// let montage = Montage {
  ///   name: "cap and eye".into(),
  ///   frame: None,
  ///   provenance: None,
  ///   positions_source: "none".into(),
  ///   reference: None,
  ///   channels: vec![
  ///     channel("Cz", ChannelKind::Eeg, ChannelStatus::Good),
  ///     channel("Pz", ChannelKind::Eeg, ChannelStatus::Bad),
  ///     channel("x", ChannelKind::GazeX, ChannelStatus::Good),
  ///   ],
  /// };
  /// assert_eq!(montage.neural_channels(), 2, "a bad channel is still neural");
  /// ```
  #[must_use]
  pub fn neural_channels(&self) -> usize {
    self.channels.iter().filter(|channel| channel.kind.is_neural()).count()
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// A good microvolt channel of `kind` at `position`.
  fn channel(kind: ChannelKind, position: Option<[f64; 3]>) -> Channel {
    Channel {
      name: "c".to_owned(),
      kind,
      unit: Unit::Microvolt,
      position,
      orientation: None,
      status: ChannelStatus::Good,
    }
  }

  #[test]
  fn positions_are_complete_only_when_every_neural_channel_has_a_finite_one() {
    let mut montage = Montage {
      name: "test".to_owned(),
      frame: Some(Frame::HeadMetres),
      provenance: Some(PositionsProvenance::Template),
      positions_source: "test".to_owned(),
      reference: None,
      channels: vec![
        channel(ChannelKind::Eeg, Some([0.0, 0.1, 0.0])),
        channel(ChannelKind::Eog, None),
      ],
    };
    assert!(montage.positions_complete(), "a non-neural channel needs no position");
    assert_eq!(montage.neural_channels(), 1);

    montage
      .channels
      .push(channel(ChannelKind::Eeg, Some([f64::NAN, 0.0, 0.0])));
    assert!(!montage.positions_complete());

    montage.channels.pop();
    montage.provenance = Some(PositionsProvenance::Inferred);
    assert!(!montage.positions_complete(), "an inferred mapping never counts");

    montage.provenance = Some(PositionsProvenance::Template);
    montage.frame = None;
    assert!(!montage.positions_complete(), "positions without a frame mean nothing");
  }

  #[test]
  fn a_bad_channel_needs_no_position_but_an_interpolated_one_does() {
    let mut montage = Montage {
      name: "test".to_owned(),
      frame: Some(Frame::HeadUnitSphere),
      provenance: Some(PositionsProvenance::Digitised),
      positions_source: "test".to_owned(),
      reference: None,
      channels: vec![channel(ChannelKind::MegMag, Some([0.0, 0.0, 1.0]))],
    };
    montage.channels.push(Channel {
      status: ChannelStatus::Bad,
      ..channel(ChannelKind::Eeg, None)
    });
    assert!(montage.positions_complete(), "views exclude a bad channel");
    assert_eq!(montage.neural_channels(), 2, "a bad channel is still a neural channel");

    montage.channels[1].status = ChannelStatus::Interpolated;
    assert!(!montage.positions_complete());
    montage.channels[1].position = Some([0.0, f64::INFINITY, 0.0]);
    assert!(!montage.positions_complete(), "an infinite coordinate is no position");
  }

  #[test]
  fn optional_channel_fields_default_when_absent_from_json() -> serde_json::Result<()> {
    let json = r#"{"name":"Cz","kind":"eeg","unit":"microvolt","position":null}"#;
    let channel: Channel = serde_json::from_str(json)?;
    assert_eq!((channel.orientation, channel.status), (None, ChannelStatus::Good));
    Ok(())
  }
}
