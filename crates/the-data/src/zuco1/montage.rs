//! The 105 EEG channels ZuCo 1.0 releases, by name and position, as ZuCo's own preprocessed files record them.
//!
//! The table is vendored as CSV (`zuco1_chanlocs.csv`), compiled in, and parsed by [`montage`]; its hash
//! ([`table_hash`]) is part of every lowering recipe.
//!
//! # Examples
//!
//! ```
//! use the_data::zuco1::montage;
//!
//! let montage = montage()?;
//! assert_eq!(montage.channels.len(), 105);
//! assert_eq!(montage.channels[104].name, "Cz");
//! assert!(montage.positions_complete());
//! # Ok::<(), the_adapter::IngestError>(())
//! ```

use the_ir::{Channel, ChannelKind, ChannelStatus, Frame, Montage, PositionsProvenance, Unit};

use the_adapter::IngestError;

// Columns `label,x_m,y_m,z_m`, one row per `rawData` column, in order. Extracted from `EEG.chanlocs` of ZuCo's
// preprocessed EEGLAB files (`Preprocessed/<subject>/gip_*_EEG.mat`): identical in all 185 files read, and the
// column order is proven by sentence 0 of resultsZAB_SR.mat, whose 105 x T rawData equals rows 1039 onward of
// gip_ZAB_SR1_EEG.mat bit for bit (200 rows, every column). EEGLAB's frame (x to the nose, y to the left ear, z up,
// centimetres) is rotated to the head frame (x to the right ear, y to the nasion, z up) and scaled to metres.
/// The vendored channel table: one row per channel with its label and head-frame position.
const CSV: &str = include_str!("zuco1_chanlocs.csv");

/// BLAKE3 of the vendored table as 64 hex digits, part of every recording recipe, so a corrected table re-lowers.
///
/// # Examples
///
/// ```
/// let hash = the_data::zuco1::montage::table_hash();
/// assert_eq!(hash.len(), 64);
/// assert_eq!(hash, the_data::zuco1::montage::table_hash(), "stable within a build");
/// ```
#[must_use]
pub fn table_hash() -> String {
  blake3::hash(CSV.as_bytes()).to_hex().to_string()
}

/// The montage's name, as every ZuCo 1.0 recording's `eeg` stream carries it.
pub const MONTAGE_NAME: &str = "EGI HydroCel Geodesic Sensor Net 128 (ZuCo 1.0's 105 retained channels)";

/// Where the positions come from, as a reader of a result needs to judge them.
pub const POSITIONS_SOURCE: &str = "the EGI HydroCel template positions ZuCo itself records: EEG.chanlocs of its \
  preprocessed EEGLAB files (identical in all 185), in the column order of the results files (proven on \
  resultsZAB_SR.mat against gip_ZAB_SR1_EEG.mat); not digitised per subject";

/// The reference of the released samples: EEGLAB's `EEG.ref` in every preprocessed file is `common`.
pub const REFERENCE: &str = "common average (EEGLAB EEG.ref = 'common' in ZuCo's preprocessed files)";

/// The montage of every ZuCo 1.0 EEG matrix: 105 channels, E2 to E124 and Cz, in microvolts.
///
/// Every channel's status is [`ChannelStatus::Unknown`]: ZuCo's pipeline interpolated bad channels, and the results
/// files do not say which.
///
/// # Errors
///
/// [`IngestError::Vendored`] if the vendored table does not parse, which is a defect of the checkout.
///
/// # Examples
///
/// ```
/// use the_ir::{ChannelStatus, Frame};
///
/// let montage = the_data::zuco1::montage()?;
/// assert_eq!(montage.frame, Some(Frame::HeadMetres));
/// assert!(montage.channels.iter().all(|c| c.status == ChannelStatus::Unknown));
/// # Ok::<(), the_adapter::IngestError>(())
/// ```
pub fn montage() -> Result<Montage, IngestError> {
  Ok(Montage {
    name: MONTAGE_NAME.to_owned(),
    frame: Some(Frame::HeadMetres),
    provenance: Some(PositionsProvenance::Template),
    positions_source: POSITIONS_SOURCE.to_owned(),
    reference: Some(REFERENCE.to_owned()),
    channels: table_channels()?,
  })
}

/// The vendored table's 105 channels, in `rawData` row order: ZuCo 2.0's own channel locations are this table too.
///
/// # Errors
///
/// [`IngestError::Vendored`] if the vendored table does not parse.
pub(crate) fn table_channels() -> Result<Vec<Channel>, IngestError> {
  channels(CSV)
}

/// Parses a channel table (`label,x_m,y_m,z_m`, one row per channel; blank lines skipped) into EEG channels in
/// microvolts, in row order, each with its head-frame position in metres and an unknown status.
fn channels(csv: &str) -> Result<Vec<Channel>, IngestError> {
  let malformed = |reason: String| IngestError::Vendored {
    what: "ZuCo channel table",
    reason,
  };

  let mut lines = csv.lines().filter(|line| !line.trim().is_empty());
  if lines.next() != Some("label,x_m,y_m,z_m") {
    return Err(malformed("the header is not `label,x_m,y_m,z_m`".to_owned()));
  }

  let mut channels = Vec::new();
  for (index, line) in lines.enumerate() {
    let columns: Vec<&str> = line.split(',').map(str::trim).collect();
    let [label, x, y, z] = columns[..] else {
      return Err(malformed(format!("row {index} has {} columns, not 4", columns.len())));
    };
    let mut position = [0.0; 3];
    for (slot, text) in position.iter_mut().zip([x, y, z]) {
      *slot = text
        .parse::<f64>()
        .map_err(|error| malformed(format!("channel {label}: {text:?}: {error}")))?;
    }
    channels.push(Channel {
      name: label.to_owned(),
      kind: ChannelKind::Eeg,
      unit: Unit::Microvolt,
      position: Some(position),
      orientation: None,
      status: ChannelStatus::Unknown,
    });
  }

  Ok(channels)
}

#[cfg(test)]
mod tests {
  use std::collections::BTreeSet;

  use super::*;
  use crate::zuco1::layout::EEG_CHANNELS;

  #[test]
  fn the_montage_is_zucos_own_105_channels_in_its_order() -> Result<(), IngestError> {
    let montage = montage()?;
    assert_eq!(montage.channels.len(), EEG_CHANNELS);
    let names: Vec<&str> = montage.channels.iter().map(|c| c.name.as_str()).collect();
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

    for channel in &montage.channels {
      let position = channel.position.unwrap_or([f64::NAN; 3]);
      let radius = position.iter().map(|v| v * v).sum::<f64>().sqrt();
      assert!(
        (0.06..0.11).contains(&radius),
        "{} lies {radius} m from the origin",
        channel.name
      );
    }
    let cz = montage.channels[EEG_CHANNELS - 1].position.unwrap_or_default();
    assert!(
      cz[2] > 0.08 && cz[0].abs() < 1e-3 && cz[1].abs() < 1e-3,
      "Cz is the vertex: {cz:?}"
    );
    let e2 = montage.channels[0].position.unwrap_or_default();
    assert!(
      e2[0] > 0.0 && e2[1] > 0.0,
      "E2 is right frontal in the head frame: {e2:?}"
    );

    assert!(montage.positions_complete());
    assert_eq!(montage.neural_channels(), EEG_CHANNELS);
    Ok(())
  }

  #[test]
  fn a_table_is_read_row_by_row_skipping_blank_lines_and_trimming_cells() -> Result<(), IngestError> {
    let parsed = channels("label,x_m,y_m,z_m\n\nE2, 0.1 ,-0.2,0.03\n  \nCz,0,0,0.09\n")?;

    let names: Vec<&str> = parsed.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["E2", "Cz"]);
    assert_eq!(parsed[0].position, Some([0.1, -0.2, 0.03]));
    assert!(
      parsed
        .iter()
        .all(|c| c.kind == ChannelKind::Eeg && c.unit == Unit::Microvolt)
    );
    Ok(())
  }

  #[test]
  fn a_malformed_table_is_a_vendored_error_naming_what_is_wrong() {
    let reason = |csv: &str| match channels(csv) {
      Err(IngestError::Vendored { what, reason }) => {
        assert_eq!(what, "ZuCo channel table");
        reason
      }
      other => panic!("{csv:?} parsed: {other:?}"),
    };

    assert!(reason("name,x,y,z\nE2,0,0,0").contains("header"));
    assert!(reason("").contains("header"), "an empty table has no header");
    assert!(reason("label,x_m,y_m,z_m\nE2,0,0").contains("row 0 has 3 columns"));
    assert!(reason("label,x_m,y_m,z_m\nE2,0,0,0\nE3,0,0,0,0").contains("row 1 has 5 columns"));
    let bad = reason("label,x_m,y_m,z_m\nE7,0,north,0");
    assert!(bad.contains("E7") && bad.contains("north"), "{bad}");
  }
}
