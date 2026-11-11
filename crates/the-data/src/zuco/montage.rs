//! The 105 EEG channels the ZuCo corpora release, by name and position, as their own preprocessed files record them.
//!
//! ZuCo 1.0 and ZuCo 2.0 were recorded with the same cap and keep the same 105 channels in the same order, so one table
//! serves both. It is vendored as CSV (`chanlocs.csv`), compiled in, and parsed by [`channels`]; its hash
//! ([`table_hash`]) is part of every lowering recipe. Each corpus names its own montage around these channels
//! ([`crate::zuco1::montage`], [`crate::zuco2::montage`]).
//!
//! # Examples
//!
//! ```
//! use the_data::zuco::montage;
//!
//! let channels = montage::channels()?;
//! assert_eq!(channels.len(), 105);
//! assert_eq!(channels[104].name, "Cz");
//! # Ok::<(), the_adapter::IngestError>(())
//! ```

use the_adapter::IngestError;
use the_ir::{Channel, ChannelKind, Frame, IrError, Montage, PositionsProvenance, Unit};

// Columns `label,x_m,y_m,z_m`, one row per `rawData` column, in order. Extracted from `EEG.chanlocs` of ZuCo 1.0's
// preprocessed EEGLAB files (`Preprocessed/<subject>/gip_*_EEG.mat`): identical in all 185 files read, and the
// column order is proven by sentence 0 of resultsZAB_SR.mat, whose 105 x T rawData equals rows 1039 onward of
// gip_ZAB_SR1_EEG.mat bit for bit (200 rows, every column). EEGLAB's frame (x to the nose, y to the left ear, z up,
// centimetres) is rotated to the head frame (x to the right ear, y to the nasion, z up) and scaled to metres.
/// The vendored channel table: one row per channel with its label and head-frame position.
const CSV: &str = include_str!("chanlocs.csv");

/// BLAKE3 of the vendored table as 64 hex digits, part of every recording recipe, so a corrected table re-lowers.
///
/// # Examples
///
/// ```
/// let hash = the_data::zuco::montage::table_hash();
/// assert_eq!(hash.len(), 64);
/// assert_eq!(hash, the_data::zuco::montage::table_hash(), "stable within a build");
/// ```
#[must_use]
pub fn table_hash() -> String {
  blake3::hash(CSV.as_bytes()).to_hex().to_string()
}

/// The vendored table's 105 channels, in `rawData` row order: EEG channels in microvolts, each with its head-frame
/// position in metres and an unknown status (the results files do not say which channels were interpolated).
///
/// # Errors
///
/// [`IngestError::Vendored`] if the vendored table does not parse, which is a defect of the code.
pub fn channels() -> Result<Vec<Channel>, IngestError> {
  the_ir::montage::channels_from_csv(CSV, ChannelKind::Eeg, Unit::Microvolt).map_err(|error| IngestError::Vendored {
    what: "ZuCo channel table",
    reason: match error {
      IrError::Invalid { reason, .. } => reason,
      other => other.to_string(),
    },
  })
}

/// A montage of the table's channels on the EGI template, head frame in metres, named and sourced by its corpus.
///
/// # Errors
///
/// As [`channels`].
pub(crate) fn template(name: &str, positions_source: &str, reference: &str) -> Result<Montage, IngestError> {
  Ok(Montage {
    name: name.to_owned(),
    frame: Some(Frame::HeadMetres),
    provenance: Some(PositionsProvenance::Template),
    positions_source: positions_source.to_owned(),
    reference: Some(reference.to_owned()),
    channels: channels()?,
  })
}

#[cfg(test)]
mod tests {
  use std::collections::BTreeSet;

  use the_ir::ChannelStatus;

  use super::*;
  use crate::zuco::layout::EEG_CHANNELS;

  #[test]
  fn the_table_is_zucos_own_105_channels_in_its_order() -> Result<(), IngestError> {
    let channels = channels()?;
    assert_eq!(channels.len(), EEG_CHANNELS);

    let names: Vec<&str> = channels.iter().map(|c| c.name.as_str()).collect();

    assert_eq!(
      names.iter().collect::<BTreeSet<_>>().len(),
      EEG_CHANNELS,
      "names are unique"
    );

    assert_eq!((names[0], names[EEG_CHANNELS - 1]), ("E2", "Cz"));

    // ZuCo keeps these (the lowest-elevation rule the Python project used dropped them) and drops the eye and face
    // channels that rule kept.
    for kept in ["E38", "E43", "E44", "E114", "E120", "E121", "Cz"] {
      assert!(names.contains(&kept), "{kept} is a ZuCo channel");
    }

    for dropped in ["E1", "E8", "E14", "E17", "E21", "E25", "E32", "E125", "E128"] {
      assert!(!names.contains(&dropped), "{dropped} is not a ZuCo channel");
    }

    for channel in &channels {
      let position = channel.position.unwrap_or([f64::NAN; 3]);
      let radius = position.iter().map(|v| v * v).sum::<f64>().sqrt();

      assert!(
        (0.06..0.11).contains(&radius),
        "{} lies {radius} m from the origin",
        channel.name
      );

      assert_eq!(
        (channel.kind, channel.unit, channel.status),
        (ChannelKind::Eeg, Unit::Microvolt, ChannelStatus::Unknown)
      );
    }

    let cz = channels[EEG_CHANNELS - 1].position.unwrap_or_default();

    assert!(
      cz[2] > 0.08 && cz[0].abs() < 1e-3 && cz[1].abs() < 1e-3,
      "Cz is the vertex: {cz:?}"
    );

    let e2 = channels[0].position.unwrap_or_default();

    assert!(
      e2[0] > 0.0 && e2[1] > 0.0,
      "E2 is right frontal in the head frame: {e2:?}"
    );

    Ok(())
  }

  // The hash is part of every ZuCo lowering recipe: moving or re-encoding the table would re-lower both corpora.
  #[test]
  fn the_table_hash_is_the_one_every_lowering_recipe_is_keyed_by() {
    assert_eq!(
      table_hash(),
      "997096790fb67bae1a37f8f65e6d8100513b45cb072e007d83e2da787c740850"
    );
  }
}
