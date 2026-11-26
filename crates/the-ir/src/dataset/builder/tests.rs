//! Tests of the dataset builder: the capabilities it found and the subject limit.

use super::*;

#[test]
fn found_capabilities_come_back_sorted_and_each_once() {
  let mut found = Found::default();
  assert_eq!(found.sorted(), Vec::new());

  for capability in [
    Capability::TasksMulti,
    Capability::TextWord,
    Capability::TasksMulti,
    Capability::NeuralTrial,
  ] {
    found.insert(capability);
  }

  assert_eq!(
    found.sorted(),
    [Capability::TextWord, Capability::NeuralTrial, Capability::TasksMulti]
  );

  let mut all = Found::default();

  for capability in Capability::ALL {
    all.insert(capability);
  }

  assert_eq!(all.sorted(), Capability::ALL, "every capability has its own bit");

  let mut sorted = Capability::ALL;
  sorted.sort_unstable();

  assert_eq!(
    sorted,
    Capability::ALL,
    "ALL order is the sort order the index is written in"
  );

  let mut other = Found::default();
  other.insert(Capability::GazeStream);
  found.extend(other);

  assert!(found.sorted().contains(&Capability::GazeStream));
}

#[test]
fn a_subject_past_the_limit_is_refused_before_anything_is_added() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  // One trial labelled "house", read by subject S1.
  let recording = crate::testing::one_trial(dir.path())?;

  // A builder that has already seen every subject its two-byte reader index can name.
  let mut full = DatasetBuilder::new(crate::testing::card());
  full.interned = (0..=u16::MAX)
    .map(|n| (SubjectId::new(format!("subject {n}")), n))
    .collect();

  let refused = full.add(Key::from_bytes([1; 32]), &recording);

  assert!(
    matches!(&refused, Err(IrError::Invalid { reason, .. }) if reason.contains("past the 65536 subjects")),
    "{refused:?}"
  );

  assert_eq!(full.interned.len(), 1 << 16, "no subject was interned");
  assert!(full.texts.is_empty() && full.entries.is_empty() && full.identities.is_empty());
  assert!(full.tasks.is_empty() && full.readers.is_empty() && full.found == Found::default());

  // A subject it already knows is no new subject, so the same recording is taken once S1 is one of them.
  let mut known = DatasetBuilder::new(crate::testing::card());

  known.interned = (0..u16::MAX)
    .map(|n| (SubjectId::new(format!("subject {n}")), n))
    .chain([(SubjectId::new("S1"), u16::MAX)])
    .collect();

  known.add(Key::from_bytes([1; 32]), &recording)?;

  assert_eq!(
    (known.interned.len(), known.entries.len(), known.texts.len()),
    (1 << 16, 1, 1)
  );

  Ok(())
}
