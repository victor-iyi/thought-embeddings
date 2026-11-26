//! [`Positions`]: where a frame's kept channels sit, from each selected recording's montage, and which of them are
//! good in one recording.

use the_ir::{Capability, ChannelStatus, PositionsProvenance};

use super::{Frame, Source};
use crate::error::ViewError;
use crate::signal::kept;

/// Where the kept channels are, in [`Frame::channels`] order.
///
/// A bad channel without a recorded position reads `NaN` here: it reads zero in a batch, so where it sits never
/// reaches a model.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_view::{Epoch, Signal, View, testing};
///
/// let root = the_view::testing::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// testing::cap_trial_cohort(&store, "trials")?;
///
/// let view = View::open(&store, "trials")?;
/// let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
/// let frame = view.frame(&epochs, &Signal::default())?;
///
/// let positions = frame.positions()?;
/// assert_eq!(positions.xyz.len(), frame.channels().len());
/// assert_eq!(positions.frame, the_ir::Frame::HeadMetres);
/// assert!(positions.neural.iter().all(|&neural| neural));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Positions {
  /// The coordinate system the positions are stated in.
  pub frame: the_ir::Frame,
  /// How the positions were obtained.
  pub provenance: PositionsProvenance,
  /// One position per kept channel.
  pub xyz: Vec<[f64; 3]>,
  /// Whether each kept channel is neural.
  pub neural: Vec<bool>,
}

impl Positions {
  /// Whether `other` places every channel where this does, in the same frame and by the same provenance; positions
  /// are compared bit for bit, so two `NaN`s of a bad channel agree.
  fn agrees(&self, other: &Self) -> bool {
    let bits = |xyz: &[[f64; 3]]| -> Vec<[u64; 3]> { xyz.iter().map(|p| p.map(f64::to_bits)).collect() };

    self.frame == other.frame
      && self.provenance == other.provenance
      && self.neural == other.neural
      && bits(&self.xyz) == bits(&other.xyz)
  }
}

impl Frame {
  /// One position per kept channel, the same in every selected recording.
  ///
  /// # Errors
  ///
  /// [`ViewError::Unmet`] naming `montage.positions` when a selected recording lacks complete positions;
  /// [`ViewError::Request`] when two selected recordings place a channel differently (then ask per recording with
  /// [`positions_of`](Self::positions_of)), or the frame selects no recording.
  ///
  /// # Examples
  ///
  /// See [`Positions`].
  pub fn positions(&self) -> Result<Positions, ViewError> {
    // Sequential: one montage per recording, compared with the first; a few hundred channels each.
    let mut found: Option<(u32, Positions)> = None;

    for source in self.sources.iter() {
      let these = positions(source)?;
      let position = u32::try_from(source.position).unwrap_or(u32::MAX);

      match &found {
        None => found = Some((position, these)),
        Some((first, known)) if !known.agrees(&these) => {
          return Err(ViewError::Request(format!(
            "recordings {first} and {position} place the kept channels differently: ask for each recording's \
             positions"
          )));
        }
        Some(_) => {}
      }
    }

    found
      .map(|(_, positions)| positions)
      .ok_or_else(|| ViewError::Request("the frame selects no recording".into()))
  }

  /// One position per kept channel in the recording at `recording` in the dataset index (as a batch numbers it).
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`] when the frame does not select that recording; [`ViewError::Unmet`] naming
  /// `montage.positions` when it lacks complete positions.
  pub fn positions_of(&self, recording: u32) -> Result<Positions, ViewError> {
    positions(self.selected(recording)?)
  }

  /// Which kept channels are good in the recording at `recording` in the dataset index, in [`Frame::channels`]
  /// order: a bad channel reads zero in a packed batch.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`] when the frame does not select that recording.
  pub fn good_channels(&self, recording: u32) -> Result<Vec<bool>, ViewError> {
    Ok(self.selected(recording)?.kept.good().to_vec())
  }

  /// The source of the recording at `recording` in the dataset index.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`] when the frame does not select it.
  fn selected(&self, recording: u32) -> Result<&Source, ViewError> {
    // Sources are in index order, so their positions rise.
    self
      .sources
      .binary_search_by_key(&(recording as usize), |source| source.position)
      .map(|at| &self.sources[at])
      .map_err(|_| ViewError::Request(format!("the frame does not select recording {recording}")))
  }
}

/// The kept channels' positions in `source`'s montage.
///
/// # Errors
///
/// [`ViewError::Unmet`] naming `montage.positions` when the montage's positions are not complete, or a kept channel
/// that is not bad has none.
fn positions(source: &Source) -> Result<Positions, ViewError> {
  let meta = &source.recording.streams()[source.stream].meta;
  let montage = &meta.montage;

  let unmet = || ViewError::Unmet {
    dataset: source.recording.meta().id.dataset.to_string(),
    missing: vec![Capability::MontagePositions],
  };

  let (Some(frame), Some(provenance)) = (montage.frame, montage.provenance) else {
    return Err(unmet());
  };

  if !montage.positions_complete() {
    return Err(unmet());
  }

  let mut xyz = Vec::new();
  let mut neural = Vec::new();

  for (column, _) in kept(meta.kind, montage) {
    let channel = &montage.channels[column];

    let at = match channel.position {
      Some(position) if position.iter().all(|v| v.is_finite()) => position,
      _ if channel.status == ChannelStatus::Bad => [f64::NAN; 3],
      _ => return Err(unmet()),
    };

    xyz.push(at);
    neural.push(channel.kind.is_neural());
  }

  Ok(Positions {
    frame,
    provenance,
    xyz,
    neural,
  })
}
