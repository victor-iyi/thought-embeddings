//! Tests of capabilities and requirements: names, parsing, display and the serde form.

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
    assert!(text.parse::<Capability>().is_err(), "{text:?}");
  }

  let error = "psychic".parse::<Capability>().err().map(|error| error.to_string());
  assert!(
    error.is_some_and(|message| message.starts_with("unknown capability 'psychic'; choose one of text.sentence"))
  );
}

// Golden: these dotted names are written into every dataset.json and read from catalogues, in this order.
#[test]
fn capability_names_are_pinned() -> serde_json::Result<()> {
  assert_eq!(
    serde_json::to_string(&Capability::ALL)?,
    concat!(
      r#"["text.sentence","text.word","text.label","neural.sentence","neural.fixation","neural.word_onset","#,
      r#""neural.trial","events.word","gaze.stream","gaze.features","montage.positions","channels.eog","#,
      r#""subjects.multi","stimuli.shared","tasks.multi"]"#
    )
  );

  Ok(())
}
