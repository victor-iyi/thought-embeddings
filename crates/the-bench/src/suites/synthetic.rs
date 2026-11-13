//! The small pieces every synthetic input of the suites shares: a dataset's card, the cap its subjects wear, a
//! recording's provenance, a subject's name, and the text and field names of a MAT value.
//!
//! Kept in one place, so a recording or a file made by one suite describes itself the way one made by another does.

#[cfg(feature = "fixtures")]
use the::adapter::mat::{Char, Value};
use the::ir::{
  Access, Channel, ChannelKind, ChannelStatus, DatasetCard, Frame, Modality, Montage, Paradigm, PositionsProvenance,
  Provenance, Unit,
};

/// The adapter every synthetic recording names as its origin.
pub(crate) const ADAPTER: &str = "the-bench";

/// The version of that adapter.
pub(crate) const ADAPTER_VERSION: u32 = 1;

/// A cap of `channels` electrodes, each with a position.
pub(crate) fn cap(channels: usize) -> Montage {
  Montage {
    name: format!("{channels}-channel benchmark cap"),
    frame: Some(Frame::HeadMetres),
    provenance: Some(PositionsProvenance::Template),
    positions_source: "made up for the benchmark".to_owned(),
    reference: Some("average".to_owned()),
    channels: (0..channels)
      .map(|channel| Channel {
        name: format!("E{channel}"),
        kind: ChannelKind::Eeg,
        unit: Unit::Microvolt,
        position: Some([0.0, 0.0, 0.09]),
        orientation: None,
        status: ChannelStatus::Good,
      })
      .collect(),
  }
}

/// The card of the synthetic dataset `id`, which a reader sees as `name`.
pub(crate) fn card(id: &str, name: &str) -> DatasetCard {
  DatasetCard {
    id: id.to_owned(),
    name: name.to_owned(),
    version: "1".to_owned(),
    modality: Modality::Eeg,
    paradigm: Paradigm::NaturalReading,
    languages: vec!["en".to_owned()],
    citation: "none: synthetic".to_owned(),
    doi: None,
    license: "CC0-1.0".to_owned(),
    access: Access::Open,
    url: "https://example.org".to_owned(),
    preprocessing: vec![],
    adapter: ADAPTER.to_owned(),
    adapter_version: ADAPTER_VERSION,
  }
}

/// The provenance of every synthetic recording: this adapter, no source file, nothing left out.
pub(crate) fn provenance() -> Provenance {
  Provenance {
    adapter: ADAPTER.to_owned(),
    adapter_version: ADAPTER_VERSION,
    source: "synthetic".to_owned(),
    omissions: vec![],
    notes: vec![],
  }
}

/// The name of subject number `subject`: `S00`, `S01`, ...
pub(crate) fn subject_name(subject: usize) -> String {
  format!("S{subject:02}")
}

// Only the suites that write MAT files use the two helpers below.
/// A MAT character array holding `text`.
#[cfg(feature = "fixtures")]
pub(crate) fn text(text: &str) -> Value {
  Value::Char(Char::from_text(text))
}

/// Field names as a MAT struct holds them.
#[cfg(feature = "fixtures")]
pub(crate) fn names<const N: usize>(names: [&str; N]) -> Vec<String> {
  names.map(str::to_owned).into()
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_cap_has_the_channels_asked_for_each_named_once_and_placed() {
    let cap = cap(7);
    let names: std::collections::HashSet<&str> = cap.channels.iter().map(|channel| channel.name.as_str()).collect();

    assert_eq!((cap.channels.len(), names.len()), (7, 7));
    assert!(cap.positions_complete());
  }

  #[test]
  fn subjects_are_named_with_two_digits_so_they_sort_in_order() {
    assert_eq!(
      (subject_name(0), subject_name(7), subject_name(12)),
      ("S00".to_owned(), "S07".to_owned(), "S12".to_owned())
    );
  }

  #[test]
  fn a_card_carries_the_id_and_the_name_it_was_given() {
    let card = card("bench-demo", "Demo recordings");

    assert_eq!(card.id, "bench-demo");
    assert_eq!(card.name, "Demo recordings");
    assert_eq!(card.adapter, ADAPTER);
    assert_eq!(card.adapter_version, ADAPTER_VERSION);
  }
}
