//! What a dataset index promises.
//!
//! Capabilities follow from the contents, shared stimuli are a join on content ids, the index is the same bytes
//! however it is built, and a dataset and its recordings open from the store.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use common::{TestResult, assert_entries_are_the_files, edit_json, files_under, folder, invalid_reason, plain_writer};
use rayon::prelude::*;
use the_ir::layout;
use the_ir::testing::{card, eeg, gaze, reading, trial};
use the_ir::{
  Capability, Dataset, DatasetBuilder, DatasetId, DatasetIndex, Event, EventKind, IrError, Level, Recording,
  Requirement, StreamKind, SubjectId,
};
use the_store::{Determinism, Key, Producer, Recipe, Store};

/// A stand-in for the store key of recording `n`; a real key comes from the recording's recipe.
fn fake_key(n: u8) -> Key {
  Key::from_bytes([n; 32])
}

/// Writes one reading recording per `(subject, sentence, positions)` under `root`, and adds each to a new builder.
fn readers(root: &Path, plan: &[(&str, &str, bool)]) -> Result<DatasetBuilder, Box<dyn std::error::Error>> {
  let mut builder = DatasetBuilder::new(card());

  for (n, &(subject, sentence, positions)) in (0_u8..).zip(plan) {
    let dir = folder(root, subject)?;
    reading(&dir, subject, sentence, positions)?;

    builder.add(fake_key(n), &Recording::open(&dir)?)?;
  }

  Ok(builder)
}

/// One recording of a plan: its subject, its task, the sentence read, and whether it is an aggregate over subjects.
type Planned<'a> = (&'a str, &'a str, &'a str, bool);

/// Writes one reading recording per row of `plan` under `root`, and returns their keys and folders in plan order.
///
/// Every other recording, from the first, has electrode positions.
fn plan_recordings(root: &Path, plan: &[Planned]) -> Result<Vec<(Key, PathBuf)>, Box<dyn std::error::Error>> {
  let mut recordings = Vec::new();

  for (n, &(subject, task, sentence, aggregate)) in (0_u8..).zip(plan) {
    let dir = folder(root, &format!("recording-{n}"))?;
    reading(&dir, subject, sentence, n % 2 == 0)?;

    // The fixture writes task `NR` and no aggregate; the description is edited to what the plan says.
    for (from, to) in [
      (r#""aggregate": false"#, format!(r#""aggregate": {aggregate}"#)),
      (r#""task": "NR""#, format!(r#""task": "{task}""#)),
    ] {
      edit_json(&dir, layout::RECORDING_JSON, from, &to)?;
    }

    recordings.push((fake_key(n), dir));
  }

  Ok(recordings)
}

/// A new builder holding every recording of `recordings`, each opened and added in the order given.
fn builder_of(recordings: &[(Key, PathBuf)]) -> Result<DatasetBuilder, IrError> {
  let mut builder = DatasetBuilder::new(card());

  for (key, dir) in recordings {
    builder.add(*key, &Recording::open(dir)?)?;
  }

  Ok(builder)
}

#[test]
fn capabilities_follow_from_the_contents() -> TestResult {
  let root = tempfile::tempdir()?;
  let builder = readers(root.path(), &[("S1", "Hello world", true), ("S2", "Hello world", true)])?;
  let out = folder(root.path(), "dataset")?;

  let (index, _) = builder.finish(&out, false, "not checked")?;

  for capability in [
    Capability::TextSentence,
    Capability::TextWord,
    Capability::NeuralSentence,
    Capability::NeuralFixation,
    Capability::EventsWord,
    Capability::GazeStream,
    Capability::GazeFeatures,
    Capability::MontagePositions,
    Capability::SubjectsMulti,
    Capability::StimuliShared,
  ] {
    assert!(index.has(capability), "{capability:?}");
  }

  assert_eq!(
    index.missing(&[Capability::TasksMulti, Capability::NeuralTrial]),
    [Capability::TasksMulti, Capability::NeuralTrial]
  );

  assert_eq!(index.shared_texts, 1);
  assert_eq!(index.subjects, ["S1", "S2"]);

  let dataset = Dataset::open(&out)?;

  assert_eq!(dataset.index(), &index);
  assert_eq!(dataset.texts().count(Level::Word), 2);

  Ok(())
}

#[test]
fn different_sentences_are_not_shared_and_a_missing_position_withholds_the_capability() -> TestResult {
  let root = tempfile::tempdir()?;
  let builder = readers(root.path(), &[("S1", "One two", true), ("S2", "Three four", false)])?;

  let (index, _) = builder.finish(&folder(root.path(), "dataset")?, true, "test")?;

  assert!(!index.has(Capability::StimuliShared));
  assert!(!index.has(Capability::MontagePositions));
  assert!(index.has(Capability::SubjectsMulti));

  Ok(())
}

#[test]
fn shared_texts_and_subjects_match_counting_every_readers_name() -> TestResult {
  // Subjects reading overlapping sentences, one of them twice (two tasks), and an aggregate that reads them all.
  let plan = [
    ("S1", "NR", "Alpha beta", false),
    ("S1", "TSR", "Alpha beta", false),
    ("S2", "NR", "Gamma delta", false),
    ("S3", "NR", "Gamma delta", false),
    ("S3", "TSR", "Epsilon zeta", false),
    ("S4", "NR", "Alpha beta", false),
    ("grand", "NR", "Epsilon zeta", true),
    ("S5", "NR", "Eta theta", false),
  ];

  let root = tempfile::tempdir()?;
  let recordings = plan_recordings(root.path(), &plan)?;

  // The plain way to count, as the oracle: every reader's name, per text, in a set.
  let mut readers: BTreeMap<u64, BTreeSet<&str>> = BTreeMap::new();
  let mut subjects = BTreeSet::new();

  for ((_, dir), (subject, _, _, aggregate)) in recordings.iter().zip(plan) {
    if aggregate {
      continue;
    }

    subjects.insert(subject);

    for ids in Recording::open(dir)?.event_texts()? {
      readers
        .entry(ids[layout::event_text::TEXT])
        .or_default()
        .insert(subject);
    }
  }

  let (index, _) = builder_of(&recordings)?.finish(&folder(root.path(), "dataset")?, false, "test")?;
  let shared = readers.values().filter(|names| names.len() >= 2).count() as u64;

  assert_eq!(
    (index.shared_texts, shared),
    (2, 2),
    "alpha beta and gamma delta; epsilon zeta only by S3 and grand"
  );

  assert_eq!(index.subjects, subjects.into_iter().collect::<Vec<_>>());
  assert_eq!(index.subjects, ["S1", "S2", "S3", "S4", "S5"]);
  assert_eq!(index.recordings.len(), plan.len());

  Ok(())
}

#[test]
fn an_aggregate_recording_counts_as_no_subject() -> TestResult {
  let root = tempfile::tempdir()?;

  let plan = [
    ("S1", "NR", "Hello world", false),
    ("grand-average", "NR", "Hello world", true),
  ];

  let recordings = plan_recordings(root.path(), &plan)?;
  let (index, _) = builder_of(&recordings)?.finish(&folder(root.path(), "dataset")?, false, "test")?;

  assert_eq!(index.subjects, ["S1"]);
  assert!(!index.has(Capability::SubjectsMulti));

  assert!(
    !index.has(Capability::StimuliShared),
    "an average shares no reading with anyone"
  );

  Ok(())
}

/// Builds the `demo` dataset from `(subject, task, label, stream kind)` recordings in `root`.
///
/// The index is written into the folder `dataset` under `root`.
fn build(
  root: &Path,
  recordings: &[(&str, &str, &str, StreamKind)],
) -> Result<DatasetIndex, Box<dyn std::error::Error>> {
  let mut builder = DatasetBuilder::new(card());

  for (n, &(subject, task, label, kind)) in (0_u8..).zip(recordings) {
    let dir = folder(root, &format!("{subject}-{task}"))?;
    trial(&dir, subject, task, label, kind)?;

    builder.add(fake_key(n), &Recording::open(&dir)?)?;
  }

  Ok(builder.finish(&folder(root, "dataset")?, true, "fixture")?.0)
}

#[test]
fn trial_datasets_get_label_and_task_capabilities_and_sorted_recordings() -> TestResult {
  let root = tempfile::tempdir()?;

  let index = build(
    root.path(),
    &[
      ("S2", "imagine", "house", StreamKind::Neural),
      ("S1", "listen", "house", StreamKind::Neural),
      ("S1", "imagine", "face", StreamKind::Neural),
    ],
  )?;

  for capability in [
    Capability::TextLabel,
    Capability::NeuralTrial,
    Capability::NeuralWordOnset,
    Capability::TasksMulti,
    Capability::SubjectsMulti,
    Capability::StimuliShared,
    Capability::MontagePositions,
  ] {
    assert!(index.has(capability), "{capability:?}");
  }

  assert!(!index.has(Capability::GazeStream) && !index.has(Capability::EventsWord));

  assert_eq!(index.capabilities, {
    let mut sorted = index.capabilities.clone();
    sorted.sort_unstable();
    sorted
  });

  let order: Vec<_> = index
    .recordings
    .iter()
    .map(|r| (r.id.subject.as_str(), r.id.task.as_str()))
    .collect();

  assert_eq!(order, [("S1", "imagine"), ("S1", "listen"), ("S2", "imagine")]);
  assert_eq!(index.tasks, ["imagine", "listen"]);
  assert_eq!(index.shared_texts, 1);
  assert_eq!(index.texts["label"], 2);
  assert_eq!(index.recordings[0].streams[0].channels, 2);

  let unmet = [
    Requirement::parse("gaze.stream|events.word")?,
    Requirement::parse("neural.trial")?,
  ];

  assert_eq!(index.unmet(&unmet), [&unmet[0]]);

  Ok(())
}

#[test]
fn recordings_are_sorted_by_subject_then_session_then_task_then_run() -> TestResult {
  // Added in an order that no single field sorts. A recording without a session or a run comes before one with.
  let plan = [
    ("S2", None, "A", None),
    ("S1", Some("2"), "A", None),
    ("S1", Some("1"), "B", Some("1")),
    ("S1", Some("1"), "A", Some("2")),
    ("S1", None, "B", None),
    ("S1", Some("1"), "A", Some("1")),
  ];

  let root = tempfile::tempdir()?;
  let mut builder = DatasetBuilder::new(card());

  for (n, (subject, session, task, run)) in (0_u8..).zip(plan) {
    let dir = folder(root.path(), &format!("recording-{n}"))?;
    trial(&dir, subject, task, "house", StreamKind::Neural)?;

    // The fixture writes no session and no run; the description is edited to what the plan says.
    for (field, value) in [("session", session), ("run", run)] {
      if let Some(value) = value {
        let (from, to) = (format!(r#""{field}": null"#), format!(r#""{field}": "{value}""#));
        edit_json(&dir, layout::RECORDING_JSON, &from, &to)?;
      }
    }

    builder.add(fake_key(n), &Recording::open(&dir)?)?;
  }

  let (index, _) = builder.finish(&folder(root.path(), "dataset")?, false, "test")?;

  let order: Vec<_> = index
    .recordings
    .iter()
    .map(|entry| {
      let id = &entry.id;

      (
        id.subject.as_str(),
        id.session.as_deref(),
        id.task.as_str(),
        id.run.as_deref(),
      )
    })
    .collect();

  assert_eq!(
    order,
    [
      ("S1", None, "B", None),
      ("S1", Some("1"), "A", Some("1")),
      ("S1", Some("1"), "A", Some("2")),
      ("S1", Some("1"), "B", Some("1")),
      ("S1", Some("2"), "A", None),
      ("S2", None, "A", None),
    ]
  );

  // The keys moved with their recordings: each entry still names the artifact it was added with.
  let keys: Vec<Key> = index.recordings.iter().map(|entry| entry.key).collect();
  assert_eq!(keys, [4, 5, 3, 2, 1, 0].map(fake_key));

  Ok(())
}

#[test]
fn samples_in_a_non_neural_stream_give_no_neural_capability() -> TestResult {
  let root = tempfile::tempdir()?;

  let index = build(
    root.path(),
    &[
      ("S1", "T", "house", StreamKind::Gaze),
      ("S2", "T", "house", StreamKind::Gaze),
    ],
  )?;

  assert!(index.has(Capability::GazeStream));
  assert!(!index.has(Capability::NeuralTrial) && !index.has(Capability::StimuliShared));
  assert!(index.subjects.is_empty(), "no subject has neural data");

  assert!(
    !index.has(Capability::MontagePositions),
    "positions need someone with neural data"
  );

  Ok(())
}

#[test]
fn a_neural_stream_after_a_gaze_stream_still_counts_as_neural() -> TestResult {
  // Gaze is stream 0 and EEG stream 1: the sentence has samples only in EEG, the word onset only in gaze.
  let root = tempfile::tempdir()?;
  let dir = folder(root.path(), "recording")?;

  let mut writer = plain_writer(&dir)?;
  let gaze_stream = writer.add_stream("gaze", StreamKind::Gaze, 60.0, "test", gaze())?;
  let eeg_stream = writer.add_stream("eeg", StreamKind::Neural, 250.0, "test", eeg(2, true))?;
  let gaze_span = writer.append_span(gaze_stream, &[0.0; 2 * 4], None)?;
  let eeg_span = writer.append_span(eeg_stream, &[0.0; 2 * 4], None)?;
  let text = writer.text(Level::Sentence, "a cat")?;

  let sentence = writer.add_event(Event {
    text: Some(text),
    ..Event::new(EventKind::Sentence)
  })?;

  writer.add_extent(sentence, eeg_stream, eeg_span, 0, 4)?;

  let onset = writer.add_event(Event::new(EventKind::WordOnset))?;
  writer.add_extent(onset, gaze_stream, gaze_span, 1, 1)?;
  writer.finish()?;

  let mut builder = DatasetBuilder::new(card());
  builder.add(fake_key(1), &Recording::open(&dir)?)?;

  let (index, _) = builder.finish(&folder(root.path(), "dataset")?, true, "fixture")?;

  assert!(index.has(Capability::NeuralSentence), "{:?}", index.capabilities);
  assert!(!index.has(Capability::NeuralWordOnset), "{:?}", index.capabilities);
  assert_eq!(index.subjects, ["S1"]);

  Ok(())
}

#[test]
fn a_dataset_refuses_foreign_or_repeated_recordings_and_emptiness() -> TestResult {
  let root = tempfile::tempdir()?;
  reading(root.path(), "S1", "Hello world", true)?;

  let recording = Recording::open(root.path())?;
  let mut builder = DatasetBuilder::new(card());
  builder.add(fake_key(1), &recording)?;

  assert!(builder.add(fake_key(2), &recording).is_err(), "the same identity twice");

  let mut other = card();
  other.id = DatasetId::from_static("other");

  assert!(
    DatasetBuilder::new(other.clone()).add(fake_key(1), &recording).is_err(),
    "a recording of another dataset"
  );

  assert!(
    DatasetBuilder::new(other).finish(root.path(), true, "x").is_err(),
    "a dataset without recordings"
  );

  Ok(())
}

#[test]
fn a_dataset_refuses_another_version_and_counts_that_disagree_with_its_texts() -> TestResult {
  let root = tempfile::tempdir()?;
  build(root.path(), &[("S1", "T", "house", StreamKind::Neural)])?;

  let dir = root.path().join("dataset");
  let dataset = Dataset::open(&dir)?;

  assert_eq!(dataset.dir(), dir);
  assert_eq!(dataset.texts().len(), 1);

  // The index counts one label; make it count two, which the text tables do not hold.
  edit_json(&dir, layout::DATASET_JSON, "\"label\": 1", "\"label\": 2")?;

  assert!(invalid_reason(Dataset::open(&dir)).contains("counts texts"));

  edit_json(&dir, layout::DATASET_JSON, "\"label\": 2", "\"label\": 1")?;

  let version = format!("\"ir_version\": {}", the_ir::IR_VERSION);
  edit_json(&dir, layout::DATASET_JSON, &version, "\"ir_version\": 1")?;

  assert!(matches!(Dataset::open(&dir), Err(IrError::Version { found: 1, .. })));

  std::fs::write(dir.join(layout::DATASET_JSON), "[]")?;

  assert!(matches!(Dataset::open(&dir), Err(IrError::Json { .. })));

  assert!(matches!(
    Dataset::open(root.path().join("absent")),
    Err(IrError::Io { .. })
  ));

  Ok(())
}

#[test]
fn a_dataset_opens_its_recordings_from_the_store() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  let recipe = Recipe::new("the-ir.test.recording", Producer::built_in("the-ir-tests", "1"));

  let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    trial(dir, "S1", "T", "house", StreamKind::Neural)?;

    Ok(Vec::new())
  })?;

  let mut builder = DatasetBuilder::new(card());
  builder.add(recipe.key(), &Recording::open(&artifact.dir)?)?;

  let out = folder(root.path(), "dataset")?;
  builder.finish(&out, false, "test")?;

  let dataset = Dataset::open(&out)?;
  let entry = &dataset.index().recordings[0];
  let recording = dataset.recording(&store, entry)?;

  assert_eq!(recording.meta().id, entry.id);

  let mut gone = entry.clone();
  gone.key = fake_key(7);

  assert!(invalid_reason(dataset.recording(&store, &gone)).contains("not in the store"));

  Ok(())
}

#[test]
fn a_dataset_is_found_by_its_pin_and_a_lost_one_is_told_from_one_never_built() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  let (demo, other, lost) = ["demo", "other", "lost"].map(DatasetId::from_static).into();

  assert!(Dataset::pinned(&store, &demo)?.is_none(), "never built");

  // The index is a store artifact, and the pin gives it the dataset's name.
  let recording_dir = folder(root.path(), "recording")?;
  trial(&recording_dir, "S1", "T", "house", StreamKind::Neural)?;

  let recording = Recording::open(&recording_dir)?;
  let recipe = Recipe::new("the-ir.test.dataset", Producer::built_in("the-ir-tests", "1"));

  let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    let mut builder = DatasetBuilder::new(card());
    builder.add(fake_key(1), &recording)?;

    Ok(builder.finish(dir, false, "test")?.1)
  })?;

  store.pin(&demo.pin(), &recipe.key())?;

  let (found, dataset) = Dataset::pinned(&store, &demo)?.ok_or("the dataset pinned just above")?;

  assert_eq!(found, recipe.key());
  assert_eq!(dataset.dir(), artifact.dir);
  assert_eq!(dataset.index().recordings[0].id, recording.meta().id);
  assert!(Dataset::pinned(&store, &other)?.is_none(), "another name has no pin");

  // A pin whose artifact the store does not hold is lost, which is not the same as never built.
  let gone = fake_key(9);
  store.pin(&lost.pin(), &gone)?;

  assert!(matches!(
    Dataset::pinned(&store, &lost),
    Err(IrError::Lost { pin, key }) if pin == "dataset.lost" && key == gone
  ));

  // A name that cannot be a pin is not a dataset id, so it never reaches the store.
  assert!("no such/name".parse::<DatasetId>().is_err());

  Ok(())
}

/// The plan of the scan tests: subjects, tasks and sentences that overlap, with two aggregates among them.
const PLAN: [Planned; 7] = [
  ("S3", "NR", "Gamma delta", false),
  ("S1", "NR", "Alpha beta", false),
  ("S1", "TSR", "Alpha beta", false),
  ("grand", "NR", "Epsilon zeta", true),
  ("S2", "NR", "Gamma delta", false),
  ("S4", "TSR", "Epsilon zeta", false),
  ("S5", "NR", "Eta theta", true),
];

/// Every file of the dataset artifact in `dir`, by name.
fn artifact_bytes(dir: &Path) -> Result<BTreeMap<&'static str, Vec<u8>>, std::io::Error> {
  [layout::DATASET_JSON, layout::TEXT_UNITS, layout::TEXT_BYTES]
    .into_iter()
    .map(|name| Ok((name, std::fs::read(dir.join(name))?)))
    .collect()
}

#[test]
fn scans_made_on_many_threads_and_added_in_order_write_the_index_byte_for_byte() -> TestResult {
  let root = tempfile::tempdir()?;
  let recordings = plan_recordings(root.path(), &PLAN)?;

  // One recording after another, each opened, added and dropped.
  let one_by_one = folder(root.path(), "one-by-one")?;
  let (index, entries) = builder_of(&recordings)?.finish(&one_by_one, true, "fixture")?;
  let expected = artifact_bytes(&one_by_one)?;

  // Every recording opened and scanned on its own thread, then folded in the same order: the same three files.
  for threads in [1, 2, 8] {
    let out = folder(root.path(), &format!("scanned-{threads}"))?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;

    let scans = pool.install(|| {
      recordings
        .par_iter()
        .map(|(key, dir)| DatasetBuilder::scan(*key, &Recording::open(dir)?))
        .collect::<Result<Vec<_>, IrError>>()
    })?;

    let mut builder = DatasetBuilder::new(card());

    for scan in scans {
      builder.add_scan(scan)?;
    }

    let (scanned, scanned_entries) = builder.finish(&out, true, "fixture")?;

    assert_eq!(scanned, index, "{threads} threads");
    assert_eq!(scanned_entries, entries, "{threads} threads");
    assert_eq!(artifact_bytes(&out)?, expected, "{threads} threads");
  }

  // What the plan holds, so the equality above is not two empty indexes agreeing.
  assert_eq!(index.subjects, ["S1", "S2", "S3", "S4"]);
  assert_eq!(index.tasks, ["NR", "TSR"]);

  assert_eq!(
    index.shared_texts, 1,
    "gamma delta, by S2 and S3; the aggregates share nothing"
  );

  assert!(
    !index.has(Capability::MontagePositions),
    "every other recording lacks positions"
  );

  Ok(())
}

#[test]
fn a_restated_dataset_is_byte_for_byte_the_one_built_with_that_verification() -> TestResult {
  let root = tempfile::tempdir()?;
  let recordings = plan_recordings(root.path(), &PLAN)?;

  // Built once, unverified: what a build pins before any parity check.
  let built = folder(root.path(), "built")?;
  builder_of(&recordings)?.finish(&built, false, "not checked yet")?;

  // What a rebuild from every recording writes once the check has passed.
  let rebuilt = folder(root.path(), "rebuilt")?;
  let (index, entries) = builder_of(&recordings)?.finish(&rebuilt, true, "every unit matched")?;

  // The same from the built dataset alone: the recordings are gone, so none can have been opened.
  for (_, dir) in &recordings {
    std::fs::remove_dir_all(dir)?;
  }

  let restated = folder(root.path(), "restated")?;
  let (restated_index, restated_entries) = Dataset::open(&built)?.restate(&restated, true, "every unit matched")?;

  assert_eq!(restated_index, index);
  assert_eq!(restated_entries, entries, "the same entries, in the builder's order");
  assert_eq!(artifact_bytes(&restated)?, artifact_bytes(&rebuilt)?);
  assert_ne!(
    artifact_bytes(&restated)?,
    artifact_bytes(&built)?,
    "the verification is stated"
  );
  assert_entries_are_the_files(&restated, &restated_entries)?;

  // Stated back, it is the dataset first built.
  let back = folder(root.path(), "back")?;
  Dataset::open(&restated)?.restate(&back, false, "not checked yet")?;

  assert_eq!(artifact_bytes(&back)?, artifact_bytes(&built)?);

  // A dataset is never written over the files it is read from.
  let opened = Dataset::open(&built)?;
  let refused = opened.restate(&built, true, "in place");

  assert!(matches!(refused, Err(IrError::Invalid { .. })), "{refused:?}");

  Ok(())
}

#[test]
fn the_index_file_and_the_text_tables_come_back_with_their_entries() -> TestResult {
  let root = tempfile::tempdir()?;
  let recordings = plan_recordings(root.path(), &PLAN)?;
  let out = folder(root.path(), "dataset")?;

  let (_, entries) = builder_of(&recordings)?.finish(&out, false, "fixture")?;

  let mut paths: Vec<&str> = entries.iter().map(|entry| entry.path.as_str()).collect();
  paths.sort_unstable();

  assert_eq!(paths, [layout::DATASET_JSON, layout::TEXT_BYTES, layout::TEXT_UNITS]);

  // The index is hashed from memory as it is written: with its entry, the store has nothing left to hash.
  assert_entries_are_the_files(&out, &entries)
}

#[test]
fn the_index_reads_alone_without_touching_the_text_tables() -> TestResult {
  let root = tempfile::tempdir()?;
  let index = build(root.path(), &[("S1", "T", "house", StreamKind::Neural)])?;
  let dir = root.path().join("dataset");

  assert_eq!(DatasetIndex::read(&dir)?, index);

  // With the text tables gone the index still reads; the whole dataset does not open.
  std::fs::remove_dir_all(dir.join("text"))?;
  assert_eq!(DatasetIndex::read(&dir)?, index);
  assert!(matches!(Dataset::open(&dir), Err(IrError::Store(_))));

  let version = format!("\"ir_version\": {}", the_ir::IR_VERSION);
  edit_json(&dir, layout::DATASET_JSON, &version, "\"ir_version\": 1")?;

  assert!(matches!(
    DatasetIndex::read(&dir),
    Err(IrError::Version { found: 1, .. })
  ));

  std::fs::write(dir.join(layout::DATASET_JSON), "[]")?;
  assert!(matches!(DatasetIndex::read(&dir), Err(IrError::Json { .. })));

  assert!(matches!(
    DatasetIndex::read(root.path().join("absent")),
    Err(IrError::Io { .. })
  ));

  Ok(())
}

#[test]
fn a_refused_recording_leaves_the_builder_as_it_was() -> TestResult {
  let root = tempfile::tempdir()?;
  let recordings = plan_recordings(root.path(), &PLAN)?;

  let build_with = |refusals: bool, name: &str| -> Result<DatasetIndex, Box<dyn std::error::Error>> {
    let mut builder = DatasetBuilder::new(card());

    for (key, dir) in &recordings {
      let recording = Recording::open(dir)?;
      builder.add(*key, &recording)?;

      if refusals {
        // The same identity again, under another key.
        let reason = invalid_reason(builder.add(fake_key(0xee), &recording));
        assert!(reason.contains("is added twice"), "{reason}");
      }
    }

    if refusals {
      // A recording of another dataset.
      let foreign = folder(root.path(), "foreign")?;
      reading(&foreign, "S9", "Never indexed", true)?;

      edit_json(
        &foreign,
        layout::RECORDING_JSON,
        r#""dataset": "demo""#,
        r#""dataset": "other""#,
      )?;

      let reason = invalid_reason(builder.add(fake_key(0xff), &Recording::open(&foreign)?));
      assert!(reason.contains("a other recording in demo"), "{reason}");
    }

    Ok(builder.finish(&folder(root.path(), name)?, true, "fixture")?.0)
  };

  let plain = build_with(false, "plain")?;
  let refused = build_with(true, "refused")?;

  // Neither refusal left a text, a subject, a task or an entry behind.
  assert_eq!(refused, plain);

  assert_eq!(
    artifact_bytes(&root.path().join("refused"))?,
    artifact_bytes(&root.path().join("plain"))?
  );

  assert!(!plain.subjects.contains(&SubjectId::new("S9")));

  Ok(())
}

/// One hash over every file under `dir`: each path, its length and its bytes, in path order.
fn tree_hash(dir: &Path) -> Result<String, std::io::Error> {
  let mut hasher = blake3::Hasher::new();

  for name in files_under(dir)? {
    let bytes = std::fs::read(dir.join(&name))?;

    hasher.update(name.as_bytes());
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(&bytes);
  }

  Ok(hasher.finalize().to_hex().to_string())
}

#[test]
fn the_fixture_artifacts_are_pinned_byte_for_byte() -> TestResult {
  // What a writer and a builder store is the IR: a change to any byte of it must come with a new `IR_VERSION`,
  // and then with new values here. The recording is the reading fixture; the dataset is the plan above.
  assert_eq!(the_ir::IR_VERSION, 3, "the values below are those of this IR version");

  let root = tempfile::tempdir()?;
  let recording = folder(root.path(), "recording")?;
  reading(&recording, "S1", "Hello  world", true)?;

  assert_eq!(
    tree_hash(&recording)?,
    "496508c062769eac500c695eaecb85b0e457da7d26b4efc120a43fd73e1c99eb",
    "the reading fixture's recording"
  );

  let recordings = plan_recordings(root.path(), &PLAN)?;
  let out = folder(root.path(), "dataset")?;
  builder_of(&recordings)?.finish(&out, true, "fixture")?;

  assert_eq!(
    tree_hash(&out)?,
    "5e9061251c13fb334652850177802e89ace68ad58a346dab44d677518b15bd83",
    "the plan's dataset index and texts"
  );

  Ok(())
}
