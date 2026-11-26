//! A built dataset reads back every sample, text and measure of its source.

use the_ir::Capability;
use the_store::Store;

use crate::corpus::{Corpus, build_of, corpus_of};
use crate::source::check_against_source;

#[test]
fn a_built_dataset_reads_back_every_sample_text_and_measure_of_the_source() {
  reads_back(Corpus::Zuco1, ["ZAA", "ZAB"]);
}

#[test]
fn a_built_zuco2_dataset_reads_back_every_text_and_measure_and_each_double_as_its_nearest_single() {
  reads_back(Corpus::Zuco2, ["YAA", "YAB"]);
}

/// Builds `corpus` and checks every recording against the source as its native reader reads it.
fn reads_back(corpus: Corpus, subjects: [&str; 2]) {
  let id = corpus.adapter().id();
  let work = tempfile::tempdir().unwrap();
  let files = corpus_of(&work.path().join(id.as_str()), corpus);
  let store = Store::open(work.path().join("store")).unwrap();

  let summary = build_of(&store, &work.path().join(id.as_str()), corpus);

  let index = &summary.index;
  assert_eq!(index.recordings.len(), 2);
  assert_eq!(index.subjects, subjects);
  assert_eq!(index.tasks, ["NR"]);
  assert!(!index.verified, "the corpus has no parity check");
  assert!(index.verification.contains("not verified"), "{}", index.verification);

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
    assert!(
      index.has(capability),
      "{capability:?} missing from {:?}",
      index.capabilities
    );
  }

  assert!(!index.has(Capability::TasksMulti));
  assert_eq!(index.texts["sentence"], 6);
  assert_eq!(index.shared_texts, 5, "the five sentences both subjects read with EEG");

  let (key, dataset) = the_ingest::pinned_dataset(&store, id).unwrap().unwrap();
  assert_eq!(key, summary.key);

  for entry in &dataset.index().recordings {
    let recording = dataset.recording(&store, entry).unwrap();
    let name = &recording.meta().provenance.source;
    check_against_source(&recording, &files[name]);

    let gaze = &recording.meta().streams[recording.stream_index("gaze").unwrap()];
    assert_eq!(gaze.rate_hz, 500.0, "measured from 2 ms steps: {}", gaze.rate_source);
  }
}
