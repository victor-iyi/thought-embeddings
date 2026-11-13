//! Reads a vendored channel table (CSV of labels and positions) into channels.

use super::{Channel, ChannelKind, ChannelStatus, Unit};
use crate::error::IrError;

/// The header a channel table must open with: [`channels_from_csv`] reads exactly these columns.
pub const CHANNEL_TABLE_HEADER: &str = "label,x_m,y_m,z_m";

/// Where a malformed channel table is reported, in [`IrError::Invalid`]'s `at`.
pub const CHANNEL_TABLE: &str = "channel table";

/// Parses a vendored channel table into one [`Channel`] per row, in row order.
///
/// Each channel takes its row's label as its name, the row's `[x, y, z]` in metres as its position, and `kind` and
/// `unit` as given.
///
/// The table is CSV with the header [`CHANNEL_TABLE_HEADER`]. Blank (or whitespace-only) lines are skipped anywhere,
/// and each cell is trimmed. A table states positions, not what the source did to each channel, so every channel's
/// status is [`ChannelStatus::Unknown`] and its orientation `None`. The caller states the montage's
/// [`Frame`](crate::Frame).
///
/// # Errors
///
/// [`IrError::Invalid`] at [`CHANNEL_TABLE`] if the first non-blank line is not the header, a row does not have
/// exactly 4 cells (rows counted from 0 after the header, blank lines not counted), or a coordinate is not an `f64`.
///
/// # Examples
///
/// ```
/// use the_ir::montage::channels_from_csv;
/// use the_ir::{ChannelKind, ChannelStatus, IrError, Unit};
///
/// let table = "label,x_m,y_m,z_m\nCz, 0, 0 ,0.09\n\nPz,0,-0.07,0.06\n";
/// let channels = channels_from_csv(table, ChannelKind::Eeg, Unit::Microvolt)?;
/// assert_eq!(channels.len(), 2);
/// assert_eq!((channels[0].name.as_str(), channels[0].position), ("Cz", Some([0.0, 0.0, 0.09])));
/// assert_eq!(channels[1].status, ChannelStatus::Unknown);
///
/// let refused = channels_from_csv("label,x_m,y_m,z_m\nCz,0,0", ChannelKind::Eeg, Unit::Microvolt);
/// assert!(matches!(refused, Err(IrError::Invalid { reason, .. }) if reason == "row 0 has 3 columns, not 4"));
/// # Ok::<(), IrError>(())
/// ```
pub fn channels_from_csv(csv: &str, kind: ChannelKind, unit: Unit) -> Result<Vec<Channel>, IrError> {
  let malformed = |reason: String| IrError::invalid(CHANNEL_TABLE, reason);

  let mut lines = csv.lines().filter(|line| !line.trim().is_empty());

  if lines.next() != Some(CHANNEL_TABLE_HEADER) {
    return Err(malformed(format!("the header is not `{CHANNEL_TABLE_HEADER}`")));
  }

  let mut channels = Vec::new();

  for (index, line) in lines.enumerate() {
    let mut cells = line.split(',').map(str::trim);

    // Four cells and nothing after them; the count is only taken to report a malformed row.
    let (Some(label), Some(x), Some(y), Some(z), None) =
      (cells.next(), cells.next(), cells.next(), cells.next(), cells.next())
    else {
      return Err(malformed(format!(
        "row {index} has {} columns, not 4",
        line.split(',').count()
      )));
    };

    let mut position = [0.0; 3];

    for (slot, text) in position.iter_mut().zip([x, y, z]) {
      *slot = text
        .parse::<f64>()
        .map_err(|error| malformed(format!("channel {label}: {text:?}: {error}")))?;
    }

    channels.push(Channel {
      name: label.to_owned(),
      kind,
      unit,
      position: Some(position),
      orientation: None,
      status: ChannelStatus::Unknown,
    });
  }

  Ok(channels)
}
