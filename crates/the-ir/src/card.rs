//! What a dataset is: its identity, recording technique, paradigm, provenance, licence and upstream processing.
//!
//! A [`DatasetCard`] is stated once, in code, by the dataset's adapter and stored in the dataset index; nothing here
//! is inferred from the data. What the data can be used for is computed instead (see
//! [`Capability`](crate::Capability)).
//!
//! ```
//! use the_ir::{Modality, Paradigm};
//!
//! assert_eq!(Modality::Eeg.name(), "eeg");
//! assert_eq!(Paradigm::NaturalReading.name(), "natural_reading");
//! assert_eq!(Paradigm::from_name("listening"), Some(Paradigm::Listening));
//! ```

use serde::{Deserialize, Serialize};

/// The recording technique.
///
/// Its [`name`](Self::name) is its serde form, used in cards, catalogues and on the command line.
///
/// # Examples
///
/// ```
/// use the_ir::Modality;
///
/// assert_eq!(Modality::EegMeg.name(), "eeg_meg");
/// assert_eq!(Modality::from_name("ieeg"), Some(Modality::Ieeg));
/// assert_eq!(Modality::from_name("EEG"), None, "names are matched exactly");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
  /// Scalp electroencephalography.
  Eeg,
  /// Magnetoencephalography.
  Meg,
  /// EEG and MEG recorded together.
  EegMeg,
  /// Intracranial EEG or electrocorticography.
  Ieeg,
  /// Functional near-infrared spectroscopy.
  Fnirs,
  /// Functional magnetic resonance imaging.
  Fmri,
}

impl Modality {
  /// Every modality, in declaration order: what a listing or a catalogue check iterates.
  pub const ALL: [Self; 6] = [Self::Eeg, Self::Meg, Self::EegMeg, Self::Ieeg, Self::Fnirs, Self::Fmri];

  /// The name used in cards, catalogues and the command line; equal to its serde form.
  ///
  /// See the [`Modality`] example.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Eeg => "eeg",
      Self::Meg => "meg",
      Self::EegMeg => "eeg_meg",
      Self::Ieeg => "ieeg",
      Self::Fnirs => "fnirs",
      Self::Fmri => "fmri",
    }
  }

  /// The modality with this name, or `None` when no modality has it; names are matched exactly.
  ///
  /// See the [`Modality`] example.
  #[must_use]
  pub fn from_name(name: &str) -> Option<Self> {
    Self::ALL.into_iter().find(|modality| modality.name() == name)
  }
}

/// How language reached (or left) the participant.
///
/// Its [`name`](Self::name) is its serde form, used in cards, catalogues and on the command line.
///
/// # Examples
///
/// ```
/// use the_ir::Paradigm;
///
/// assert_eq!(Paradigm::ImaginedSpeech.name(), "imagined_speech");
/// assert_eq!(Paradigm::from_name("rsvp_reading"), Some(Paradigm::RsvpReading));
/// assert_eq!(Paradigm::from_name("reading"), None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Paradigm {
  /// Self-paced reading of whole sentences on screen, usually with eye tracking.
  NaturalReading,
  /// Word-by-word rapid serial visual presentation.
  RsvpReading,
  /// Listening to natural speech: stories, audiobooks, podcasts.
  Listening,
  /// Imagining speaking a cued word or sentence, without moving.
  ImaginedSpeech,
  /// Inner speech: thinking a cued word in one's own voice.
  InnerSpeech,
  /// Speaking aloud.
  OvertSpeech,
  /// Viewing images or objects, each tied to a concept label.
  ImageViewing,
}

impl Paradigm {
  /// Every paradigm, in declaration order: what a listing or a catalogue check iterates.
  pub const ALL: [Self; 7] = [
    Self::NaturalReading,
    Self::RsvpReading,
    Self::Listening,
    Self::ImaginedSpeech,
    Self::InnerSpeech,
    Self::OvertSpeech,
    Self::ImageViewing,
  ];

  /// The name used in cards, catalogues and the command line; equal to its serde form.
  ///
  /// See the [`Paradigm`] example.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::NaturalReading => "natural_reading",
      Self::RsvpReading => "rsvp_reading",
      Self::Listening => "listening",
      Self::ImaginedSpeech => "imagined_speech",
      Self::InnerSpeech => "inner_speech",
      Self::OvertSpeech => "overt_speech",
      Self::ImageViewing => "image_viewing",
    }
  }

  /// The paradigm with this name, or `None` when no paradigm has it; names are matched exactly.
  ///
  /// See the [`Paradigm`] example.
  #[must_use]
  pub fn from_name(name: &str) -> Option<Self> {
    Self::ALL.into_iter().find(|paradigm| paradigm.name() == name)
  }
}

/// How the data is obtained, from least to most restricted.
///
/// # Examples
///
/// ```
/// use the_ir::Access;
///
/// // Declared from least to most restricted, so the order compares them.
/// assert!(Access::Open < Access::Registration && Access::Request < Access::Agreement);
/// assert_eq!(serde_json::to_string(&Access::Registration).unwrap(), r#""registration""#);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Access {
  /// Downloadable without an account.
  Open,
  /// Downloadable after registering an account.
  Registration,
  /// Released on request to the data holder.
  Request,
  /// Released under a signed data use agreement.
  Agreement,
}

/// A dataset's identity card: everything a reader of a result needs to know about where the data came from.
///
/// It is written by the dataset's adapter, which states it once in code; the IR never infers it from the data. What
/// the data can be used for is not declared here but computed from the lowered contents (see
/// [`Capability`](crate::Capability)).
///
/// # Examples
///
/// ```
/// use the_ir::{Access, DatasetCard, Modality, Paradigm};
///
/// let card = DatasetCard {
///   id: "demo".into(),
///   name: "Demo reading corpus".into(),
///   version: "1.0".into(),
///   modality: Modality::Eeg,
///   paradigm: Paradigm::NaturalReading,
///   languages: vec!["en".into()],
///   citation: "Doe et al. (2026)".into(),
///   doi: None,
///   license: "CC-BY-4.0".into(),
///   access: Access::Open,
///   url: "https://example.org/demo".into(),
///   preprocessing: vec!["band-pass 0.5-40 Hz".into()],
///   adapter: "the_data::demo".into(),
///   adapter_version: 1,
/// };
/// let json = serde_json::to_value(&card).unwrap();
/// assert_eq!(json["paradigm"], "natural_reading");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetCard {
  /// The short identifier every command, catalogue entry and store pin uses, such as `alice-eeg`.
  pub id: String,
  /// The full name, such as `Alice in Wonderland EEG`.
  pub name: String,
  /// The release lowered, as the source names it.
  pub version: String,
  /// The recording technique.
  pub modality: Modality,
  /// The paradigm.
  pub paradigm: Paradigm,
  /// Stimulus languages, as ISO 639-1 codes.
  pub languages: Vec<String>,
  /// The descriptor paper, as a reference a reader can follow.
  pub citation: String,
  /// The descriptor's DOI, if it has one.
  pub doi: Option<String>,
  /// The data licence, as the source states it; derived artifacts inherit its terms.
  pub license: String,
  /// How the data is obtained.
  pub access: Access,
  /// Where the data is obtained.
  pub url: String,
  /// Processing the source applied before release, in order, so no view applies it a second time.
  pub preprocessing: Vec<String>,
  /// The adapter that lowered it, as `crate::module`.
  pub adapter: String,
  /// The adapter's version; part of every lowered artifact's recipe, so a change re-lowers instead of misreading.
  pub adapter_version: u32,
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn names_are_unique_and_equal_to_the_serde_form() -> serde_json::Result<()> {
    let modalities: Vec<_> = Modality::ALL.iter().map(|m| m.name()).collect();

    for modality in Modality::ALL {
      assert_eq!(serde_json::to_value(modality)?, modality.name());
      assert_eq!(serde_json::from_value::<Modality>(modality.name().into())?, modality);
      assert_eq!(Modality::from_name(modality.name()), Some(modality));
    }

    let paradigms: Vec<_> = Paradigm::ALL.iter().map(|p| p.name()).collect();

    for paradigm in Paradigm::ALL {
      assert_eq!(serde_json::to_value(paradigm)?, paradigm.name());
      assert_eq!(serde_json::from_value::<Paradigm>(paradigm.name().into())?, paradigm);
      assert_eq!(Paradigm::from_name(paradigm.name()), Some(paradigm));
    }

    // Names are matched exactly, and one enum's name is not another's.
    assert_eq!(
      (Modality::from_name("Eeg"), Modality::from_name("listening")),
      (None, None)
    );

    assert_eq!(
      (Paradigm::from_name(" listening"), Paradigm::from_name("eeg")),
      (None, None)
    );

    for names in [modalities, paradigms] {
      let unique: std::collections::BTreeSet<_> = names.iter().collect();
      assert_eq!(unique.len(), names.len(), "{names:?}");
    }

    Ok(())
  }

  #[test]
  fn access_serialises_in_snake_case() -> serde_json::Result<()> {
    assert_eq!(serde_json::to_value(Access::Registration)?, "registration");
    assert_eq!(serde_json::from_value::<Access>("agreement".into())?, Access::Agreement);

    Ok(())
  }
}
