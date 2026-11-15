//! Tests of montages and of the channel-table parser.

use super::*;
use crate::error::IrError;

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
fn the_constructors_set_what_they_are_given_and_leave_the_rest_unset() {
  let bare = Channel::new("Cz", ChannelKind::Eeg, Unit::Microvolt);

  assert_eq!(
    bare,
    Channel {
      name: "Cz".to_owned(),
      kind: ChannelKind::Eeg,
      unit: Unit::Microvolt,
      position: None,
      orientation: None,
      status: ChannelStatus::Good,
    }
  );

  // Placing a channel changes its position and nothing else.
  let placed = bare.clone().at([0.0, 0.0, 0.095]);

  assert_eq!(
    placed,
    Channel {
      position: Some([0.0, 0.0, 0.095]),
      ..bare.clone()
    }
  );

  let montage = Montage::new("cap", vec![placed.clone()]);

  assert_eq!(
    montage,
    Montage {
      name: "cap".to_owned(),
      frame: None,
      provenance: None,
      positions_source: "none".to_owned(),
      reference: None,
      channels: vec![placed],
    }
  );

  assert!(!montage.positions_complete(), "positions without a frame mean nothing");

  // Stating where the positions come from sets the frame, the provenance and the source, and nothing else.
  let positioned = montage
    .clone()
    .positioned(Frame::HeadMetres, PositionsProvenance::Digitised, "digitiser");

  assert_eq!(
    positioned,
    Montage {
      frame: Some(Frame::HeadMetres),
      provenance: Some(PositionsProvenance::Digitised),
      positions_source: "digitiser".to_owned(),
      ..montage
    }
  );

  assert!(positioned.positions_complete());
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

/// A plain reference parse of the `label,x_m,y_m,z_m` table: the oracle [`channels_from_csv`] must agree with.
fn reference_channels(csv: &str) -> Result<Vec<Channel>, String> {
  let mut lines = csv.lines().filter(|line| !line.trim().is_empty());

  if lines.next() != Some("label,x_m,y_m,z_m") {
    return Err("the header is not `label,x_m,y_m,z_m`".to_owned());
  }

  let mut channels = Vec::new();

  for (index, line) in lines.enumerate() {
    let columns: Vec<&str> = line.split(',').map(str::trim).collect();

    let [label, x, y, z] = columns[..] else {
      return Err(format!("row {index} has {} columns, not 4", columns.len()));
    };

    let mut position = [0.0; 3];

    for (slot, text) in position.iter_mut().zip([x, y, z]) {
      *slot = text
        .parse::<f64>()
        .map_err(|error| format!("channel {label}: {text:?}: {error}"))?;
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

#[test]
fn a_channel_table_is_read_row_by_row_skipping_blank_lines_and_trimming_cells() -> Result<(), IrError> {
  let parsed = channels_from_csv(
    "label,x_m,y_m,z_m\n\nE2, 0.1 ,-0.2,0.03\n  \nCz,0,0,0.09\n",
    ChannelKind::MegMag,
    Unit::Tesla,
  )?;

  let names: Vec<&str> = parsed.iter().map(|c| c.name.as_str()).collect();
  assert_eq!(names, ["E2", "Cz"]);
  assert_eq!(parsed[0].position, Some([0.1, -0.2, 0.03]));

  assert!(
    parsed
      .iter()
      .all(|c| c.kind == ChannelKind::MegMag && c.unit == Unit::Tesla)
  );

  assert!(
    parsed
      .iter()
      .all(|c| c.status == ChannelStatus::Unknown && c.orientation.is_none())
  );

  assert_eq!(
    channels_from_csv("label,x_m,y_m,z_m\n", ChannelKind::Eeg, Unit::Microvolt)?.len(),
    0
  );

  Ok(())
}

#[test]
fn a_malformed_channel_table_is_invalid_and_says_what_is_wrong() {
  let reason = |csv: &str| match channels_from_csv(csv, ChannelKind::Eeg, Unit::Microvolt) {
    Err(IrError::Invalid { at, reason }) => {
      assert_eq!(at.to_str(), Some(CHANNEL_TABLE));

      reason
    }
    other => panic!("{csv:?} parsed: {other:?}"),
  };

  assert!(reason("name,x,y,z\nE2,0,0,0").contains("header"));
  assert!(reason("").contains("header"), "an empty table has no header");

  assert!(
    reason(" label,x_m,y_m,z_m\nE2,0,0,0").contains("header"),
    "the header itself is not trimmed"
  );

  assert_eq!(reason("label,x_m,y_m,z_m\nE2,0,0"), "row 0 has 3 columns, not 4");

  assert_eq!(
    reason("label,x_m,y_m,z_m\nE2,0,0,0\n\nE3,0,0,0,0"),
    "row 1 has 5 columns, not 4"
  );

  let bad = reason("label,x_m,y_m,z_m\nE7,0,north,0");
  assert!(bad.contains("E7") && bad.contains("north"), "{bad}");
}

#[test]
fn channels_from_csv_agrees_with_a_plain_reference_parse() {
  for csv in [
    "label,x_m,y_m,z_m\nE2,0.1,-0.2,0.03\nCz,0,0,0.09",
    "\n\nlabel,x_m,y_m,z_m\r\n E2 ,1e-2, -0 ,inf\r\n\t\r\nE3,NaN,0.5,2\n",
    "label,x_m,y_m,z_m\n,0,0,0",
    "label,x_m,y_m,z_m\nE2,0,0",
    "label,x_m,y_m,z_m\nE2,0,0,0,",
    "label,x_m,y_m,z_m\nE2,0x1,0,0",
    "label,x_m,y_m,z_m\nE2,,0,0",
    "label;x_m;y_m;z_m",
  ] {
    let ours = channels_from_csv(csv, ChannelKind::Eeg, Unit::Microvolt).map_err(|error| match error {
      IrError::Invalid { reason, .. } => reason,
      other => other.to_string(),
    });

    let theirs = reference_channels(csv);

    // Debug compares NaN positions as equal text, where `==` on f64 would not.
    assert_eq!(format!("{ours:?}"), format!("{theirs:?}"), "{csv:?}");
  }
}
