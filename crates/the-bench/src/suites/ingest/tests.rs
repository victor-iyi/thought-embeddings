//! Tests of the ingest suite's dataset: what its shape counts, and that the engine builds and verifies it.

use the::ingest::pinned_dataset;

use super::*;
use crate::testing::TestResult;

/// The quick dataset, written under a temporary folder; keep the folder as long as the dataset is used.
fn dataset() -> Result<(tempfile::TempDir, Scratch, Dataset), Box<dyn std::error::Error>> {
  let root = crate::testing::scratch()?;
  let scratch = Scratch::under(Some(root.path().to_path_buf()));
  let dataset = Dataset::write(&scratch, Shape::QUICK)?;

  Ok((root, scratch, dataset))
}

#[test]
fn subjects_have_files_of_four_sizes_and_share_the_sentences_two_of_them_reach() {
  let trials: Vec<usize> = (0..5).map(|subject| Shape::FULL.trials_of(subject)).collect();

  assert_eq!(trials, [24, 30, 36, 42, 24]);
  assert_eq!((Shape::FULL.most_trials(), Shape::FULL.shared_sentences()), (42, 42));

  // The quick run's three subjects read 2, 2 and 3 sentences: only the last one reaches the third.
  assert_eq!((Shape::QUICK.most_trials(), Shape::QUICK.shared_sentences()), (3, 2));
  assert_eq!(Shape::QUICK.sample_bytes(), 7 * 8 * 4 * 4);
}

#[test]
fn no_two_trials_and_no_two_subjects_hold_the_same_samples() {
  let shape = Shape::QUICK;
  let (first, second) = (shape.samples(0), shape.samples(1));

  assert_eq!(shape.window(&first, 0).len(), shape.rows * shape.channels);
  assert_ne!(shape.window(&first, 0), shape.window(&first, 1));
  assert_ne!(shape.window(&first, 0), shape.window(&second, 0));
}

#[test]
fn the_dataset_on_disk_is_one_file_and_one_reference_per_subject() -> TestResult {
  let (_root, _scratch, dataset) = dataset()?;
  let mut source_bytes = 0;

  for subject in 0..Shape::QUICK.subjects {
    let name = subject_name(subject);
    let file = std::fs::read(dataset.source.join(format!("{name}{EXTENSION}")))?;
    let reference: Digest = serde_json::from_slice(&std::fs::read(dataset.references.join(format!("{name}.json")))?)?;

    let described: serde_json::Value =
      serde_json::from_slice(&std::fs::read(dataset.references.join(format!("{name}.source.json")))?)?;

    assert_eq!(reference.len(), 2, "{name}");
    assert_eq!(described["source_blake3"], blake3::hash(&file).to_hex().as_str());

    source_bytes += file.len() as u64;
  }

  assert_eq!(source_bytes, dataset.source_bytes);
  assert!(dataset.note().contains("3 source files"), "{}", dataset.note());

  Ok(())
}

#[test]
fn a_first_build_does_all_the_work_and_a_second_does_none() -> TestResult {
  let (_root, scratch, dataset) = dataset()?;
  let store = scratch.store()?;

  let first = build(&store, &Trials, &dataset.source, &dataset.options)?;

  assert!(dataset.is_first_build(&first), "{first:?}");
  assert!(!first.index.verified, "nothing is verified before a verify");

  let again = build(&store, &Trials, &dataset.source, &dataset.options)?;

  assert!(again.nothing_done(), "{again:?}");
  assert_eq!((again.key, again.source_key), (first.key, first.source_key));
  assert!(
    !dataset.is_first_build(&again),
    "a rerun is not taken for a first build"
  );

  Ok(())
}

#[test]
fn every_unit_passes_its_parity_check_and_a_second_verify_finds_it_checked() -> TestResult {
  let (_root, scratch, dataset) = dataset()?;
  let store = dataset.built(&scratch)?;

  let verified = verify(&store, &Trials, &dataset.references, &dataset.options)?;

  assert!(dataset.is_verified(&verified, Outcome::Created), "{verified:?}");
  assert!(!dataset.is_verified(&verified, Outcome::Hit));

  let again = verify(&store, &Trials, &dataset.references, &dataset.options)?;

  assert!(dataset.is_verified(&again, Outcome::Hit), "{again:?}");
  assert_eq!(again.source_key, verified.source_key);

  let (_, pinned) = pinned_dataset(&store, DATASET)?.ok_or("the build pinned its index")?;

  assert!(pinned.index().verified);

  Ok(())
}

// The parity check is what tells a benchmark that the parse lost nothing, so it must fail when something is lost.
#[test]
fn a_reference_made_from_other_samples_fails_its_unit_and_the_dataset() -> TestResult {
  let (_root, scratch, dataset) = dataset()?;
  let shape = Shape::QUICK;

  // Subject 0's sentences over subject 1's samples: the texts still match, the samples do not.
  let script = Script::new(shape.most_trials(), WORDS);
  let other = shape.samples(1);
  let wrong = reference(&trials(shape, 0, &script, &other));

  std::fs::write(dataset.references.join("S00.json"), parity::to_json(&wrong)?)?;

  let store = dataset.built(&scratch)?;
  let verified = verify(&store, &Trials, &dataset.references, &dataset.options)?;

  assert_eq!((verified.checked(), verified.failed()), (shape.subjects, 1));
  assert!(!verified.source.verified);
  assert!(!dataset.is_verified(&verified, Outcome::Created));

  Ok(())
}

#[test]
fn a_recording_holds_every_trial_of_its_subject_sample_for_sample() -> TestResult {
  let (_root, scratch, dataset) = dataset()?;
  let shape = Shape::QUICK;
  let store = dataset.built(&scratch)?;

  let (_, pinned) = pinned_dataset(&store, DATASET)?.ok_or("the build pinned its index")?;
  let script = Script::new(shape.most_trials(), WORDS);

  assert_eq!(pinned.index().recordings.len(), shape.subjects);

  for (subject, entry) in pinned.index().recordings.iter().enumerate() {
    let recording = pinned.recording(&store, entry)?;
    let samples = shape.samples(subject);
    let trials = shape.trials_of(subject);

    assert_eq!(recording.meta().id.subject, *subject_name(subject));
    assert_eq!(recording.spans(0)?.len(), trials);
    assert_eq!(recording.events()?.len(), trials);

    for trial in 0..trials {
      assert_eq!(recording.span_samples(0, trial)?, shape.window(&samples, trial));
    }

    let texts: Vec<&str> = recording.texts().iter().map(|(_, _, text)| text).collect();

    assert_eq!(texts.len(), trials);
    assert!(script.texts().take(trials).all(|text| texts.contains(&text)));
  }

  Ok(())
}
