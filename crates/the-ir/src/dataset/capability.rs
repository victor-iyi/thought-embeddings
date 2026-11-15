//! What a dataset can be used for, and what an experiment asks of it.

use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::error::IrError;

/// What a dataset's contents allow, computed from the lowered data and never declared by hand.
///
/// Experiment recipes name the capabilities they need, so a recipe that cannot run on a dataset is refused before
/// any work starts, not discovered halfway through. Each serialises as its dotted [`name`](Self::name), and parses
/// from it.
///
/// # Examples
///
/// ```
/// use the_ir::Capability;
///
/// assert_eq!(Capability::from_name("stimuli.shared"), Some(Capability::StimuliShared));
/// assert_eq!(Capability::StimuliShared.name(), "stimuli.shared");
/// assert_eq!(Capability::from_name("telepathy"), None);
/// assert_eq!("gaze.stream".parse::<Capability>().ok(), Some(Capability::GazeStream));
/// assert!("telepathy".parse::<Capability>().is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Capability {
  /// Sentence texts exist.
  #[serde(rename = "text.sentence")]
  TextSentence,
  /// Word texts exist.
  #[serde(rename = "text.word")]
  TextWord,
  /// Trial labels exist.
  #[serde(rename = "text.label")]
  TextLabel,
  /// Some sentence events have neural samples.
  #[serde(rename = "neural.sentence")]
  NeuralSentence,
  /// Some fixation events have neural samples.
  #[serde(rename = "neural.fixation")]
  NeuralFixation,
  /// Some word-onset events have neural samples.
  #[serde(rename = "neural.word_onset")]
  NeuralWordOnset,
  /// Some trial events have neural samples.
  #[serde(rename = "neural.trial")]
  NeuralTrial,
  /// Word events exist (every word presented, fixated or not).
  #[serde(rename = "events.word")]
  EventsWord,
  /// A gaze stream exists.
  #[serde(rename = "gaze.stream")]
  GazeStream,
  /// Word events carry source features (eye-tracking measures).
  #[serde(rename = "gaze.features")]
  GazeFeatures,
  /// Every neural channel of every recording has a position in a stated frame.
  #[serde(rename = "montage.positions")]
  MontagePositions,
  /// At least two subjects have neural data (aggregate recordings count as none).
  #[serde(rename = "subjects.multi")]
  SubjectsMulti,
  /// At least one text was presented, with neural samples, to two or more subjects: the cross-subject positive.
  #[serde(rename = "stimuli.shared")]
  StimuliShared,
  /// At least two tasks.
  #[serde(rename = "tasks.multi")]
  TasksMulti,
}

impl Capability {
  /// Every capability, in declaration order (which is also their sort order).
  pub const ALL: [Self; 14] = [
    Self::TextSentence,
    Self::TextWord,
    Self::TextLabel,
    Self::NeuralSentence,
    Self::NeuralFixation,
    Self::NeuralWordOnset,
    Self::NeuralTrial,
    Self::EventsWord,
    Self::GazeStream,
    Self::GazeFeatures,
    Self::MontagePositions,
    Self::SubjectsMulti,
    Self::StimuliShared,
    Self::TasksMulti,
  ];

  /// The dotted name used in catalogues, in [`DATASET_JSON`](crate::layout::DATASET_JSON) and on the command line.
  ///
  /// See the [`Capability`] example.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::TextSentence => "text.sentence",
      Self::TextWord => "text.word",
      Self::TextLabel => "text.label",
      Self::NeuralSentence => "neural.sentence",
      Self::NeuralFixation => "neural.fixation",
      Self::NeuralWordOnset => "neural.word_onset",
      Self::NeuralTrial => "neural.trial",
      Self::EventsWord => "events.word",
      Self::GazeStream => "gaze.stream",
      Self::GazeFeatures => "gaze.features",
      Self::MontagePositions => "montage.positions",
      Self::SubjectsMulti => "subjects.multi",
      Self::StimuliShared => "stimuli.shared",
      Self::TasksMulti => "tasks.multi",
    }
  }

  /// The capability with this dotted name (such as `neural.sentence`), or `None` when no capability has it.
  ///
  /// Names are matched exactly: surrounding whitespace is not trimmed.
  ///
  /// See the [`Capability`] example.
  #[must_use]
  pub fn from_name(name: &str) -> Option<Self> {
    Self::ALL.into_iter().find(|capability| capability.name() == name)
  }
}

impl FromStr for Capability {
  type Err = IrError;

  /// Parses a capability's dotted name, exactly as [`Capability::from_name`] matches it.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] naming the text when no capability has that name.
  fn from_str(name: &str) -> Result<Self, IrError> {
    Self::from_name(name).ok_or_else(|| IrError::invalid("capability", format!("{name:?} is not a capability")))
  }
}

/// What an experiment or protocol needs from a dataset: one capability, or several of which any one will do.
///
/// Catalogues write it `a|b`. It displays as it parses, and serialises as that one string, so a catalogue entry
/// deserialises straight into it.
///
/// # Examples
///
/// ```
/// use the_ir::{Capability, Requirement};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let requirement = Requirement::parse("text.word | text.label")?;
/// assert_eq!(requirement.to_string(), "text.word|text.label");
/// assert_eq!(requirement.options(), [Capability::TextWord, Capability::TextLabel]);
/// assert!(requirement.met_by(&[Capability::TextLabel]) && !requirement.met_by(&[Capability::GazeStream]));
///
/// // `str::parse` and JSON read the same text.
/// assert_eq!("text.word|text.label".parse::<Requirement>()?, requirement);
/// assert_eq!(serde_json::to_string(&requirement)?, r#""text.word|text.label""#);
/// assert_eq!(serde_json::from_str::<Requirement>(r#""text.word | text.label""#)?, requirement);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Requirement(Vec<Capability>);

impl Requirement {
  /// Parses `a` or `a|b|...`, a requirement as a catalogue writes it.
  ///
  /// Each part is a capability's dotted name; whitespace around a name is ignored. See the [`Requirement`] example.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] naming the first part that is not a capability (an empty text or an empty option
  /// included).
  pub fn parse(text: &str) -> Result<Self, IrError> {
    text
      .split('|')
      .map(|name| {
        Capability::from_name(name.trim())
          .ok_or_else(|| IrError::invalid("requirement", format!("{name:?} in {text:?} is not a capability")))
      })
      .collect::<Result<Vec<_>, _>>()
      .map(Self)
  }

  /// Whether `capabilities` meet it: whether they hold any one of its options.
  ///
  /// `capabilities` is what a dataset has, such as [`DatasetIndex::capabilities`](crate::DatasetIndex::capabilities).
  /// See the [`Requirement`] example.
  #[must_use]
  pub fn met_by(&self, capabilities: &[Capability]) -> bool {
    self.0.iter().any(|option| capabilities.contains(option))
  }

  /// Its options, in the order written; any one meets it.
  ///
  /// See the [`Requirement`] example.
  #[must_use]
  pub fn options(&self) -> &[Capability] {
    &self.0
  }
}

impl std::fmt::Display for Requirement {
  /// Writes the options' dotted names joined by `|`, the form [`Requirement::parse`] reads back.
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    // Written straight to the formatter: no list of names and no joined string is built first.
    for (index, capability) in self.0.iter().enumerate() {
      if index > 0 {
        f.write_str("|")?;
      }

      f.write_str(capability.name())?;
    }

    Ok(())
  }
}

impl FromStr for Requirement {
  type Err = IrError;

  /// Parses a requirement as [`Requirement::parse`] does.
  ///
  /// # Errors
  ///
  /// As [`Requirement::parse`].
  fn from_str(text: &str) -> Result<Self, IrError> {
    Self::parse(text)
  }
}

impl Serialize for Requirement {
  /// Writes the requirement as the one string it displays as.
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_str(self)
  }
}

impl<'de> Deserialize<'de> for Requirement {
  /// Reads a requirement from the string [`Requirement::parse`] reads.
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    let text = String::deserialize(deserializer)?;

    Self::parse(&text).map_err(serde::de::Error::custom)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_requirement_displays_parses_and_serialises_as_one_string() -> Result<(), Box<dyn std::error::Error>> {
    for text in [
      "text.word",
      "neural.fixation|neural.word_onset",
      "text.word|text.label|gaze.stream",
    ] {
      let requirement = Requirement::parse(text)?;

      assert_eq!(requirement.to_string(), text);
      assert_eq!(text.parse::<Requirement>()?, requirement);
      assert_eq!(serde_json::to_value(&requirement)?, text);
      assert_eq!(serde_json::from_value::<Requirement>(text.into())?, requirement);
    }

    // A catalogue row holds requirements as strings; an unknown capability is refused where it is read.
    let row: Vec<Requirement> = serde_json::from_str(r#"["stimuli.shared", "neural.trial | neural.sentence"]"#)?;
    assert_eq!(row[1].options(), [Capability::NeuralTrial, Capability::NeuralSentence]);

    let refused = serde_json::from_str::<Requirement>(r#""neural.trial|psychic""#);
    assert!(refused.is_err_and(|error| error.to_string().contains("is not a capability")));

    assert!(
      serde_json::from_str::<Requirement>("3").is_err(),
      "a requirement is a string"
    );

    Ok(())
  }

  #[test]
  fn every_capability_has_a_unique_name_that_is_its_serde_form() -> serde_json::Result<()> {
    let mut names = std::collections::BTreeSet::new();

    for capability in Capability::ALL {
      assert_eq!(Capability::from_name(capability.name()), Some(capability));
      assert_eq!(serde_json::to_value(capability)?, capability.name());
      assert_eq!(
        serde_json::from_value::<Capability>(capability.name().into())?,
        capability
      );
      assert!(names.insert(capability.name()), "{capability:?}");
    }

    Ok(())
  }

  #[test]
  fn any_one_option_meets_a_requirement() -> Result<(), IrError> {
    let either = Requirement::parse("neural.fixation|neural.word_onset")?;

    assert!(either.met_by(&[Capability::NeuralWordOnset]));
    assert!(either.met_by(&[Capability::TextWord, Capability::NeuralFixation]));
    assert!(!either.met_by(&[Capability::NeuralSentence]));
    assert!(!either.met_by(&[]));

    Ok(())
  }

  #[test]
  fn requirements_trim_names_and_refuse_unknown_or_empty_options() -> Result<(), IrError> {
    let parsed = Requirement::parse(" text.word |text.label")?;

    assert_eq!(parsed.options(), [Capability::TextWord, Capability::TextLabel]);
    assert_eq!(parsed.to_string(), "text.word|text.label");

    for text in [
      "",
      "text.word|",
      "|text.word",
      "text.word||text.label",
      "neural.fixation|psychic",
    ] {
      assert!(
        matches!(Requirement::parse(text), Err(IrError::Invalid { .. })),
        "{text:?}"
      );
    }

    Ok(())
  }

  #[test]
  fn a_capability_parses_from_its_exact_name_only() {
    for capability in Capability::ALL {
      assert_eq!(capability.name().parse::<Capability>().ok(), Some(capability));
    }

    for text in ["", " text.word", "Text.Word", "text"] {
      assert!(
        matches!(text.parse::<Capability>(), Err(IrError::Invalid { .. })),
        "{text:?}"
      );
    }
  }
}
