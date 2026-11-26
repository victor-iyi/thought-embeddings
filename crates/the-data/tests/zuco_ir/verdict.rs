//! The recordings hold exactly their L2 samples, and the verdict on them is kept in the store.

use the_adapter::mat::Value;
use the_data::zuco::layout::{self};
use the_data::zuco::{CHECK_FILE, L2File, check_recording, checked, lower_file};
use the_data::zuco1::ZUCO1;
use the_ir::Recording;
use the_store::{Cancel, FileEntry, Key, Outcome, Store};

use crate::corpus::{Corpus, build, build_of, corpus, corpus_of, with_extra_sentence};
use crate::synthetic;
use crate::synthetic::{nan, on_pool, write_corpus_file};

#[test]
fn every_recording_holds_exactly_its_l2_samples_and_the_verdict_is_kept_in_the_store() {
  for corpus in [Corpus::Zuco1, Corpus::Zuco2] {
    let id = corpus.adapter().id();
    let work = tempfile::tempdir().unwrap();
    corpus_of(&work.path().join(id.as_str()), corpus);

    let store = Store::open(work.path().join("store")).unwrap();
    let summary = build_of(&store, &work.path().join(id.as_str()), corpus);
    let idle = Cancel::new();

    let artifacts: Vec<_> = summary
      .source
      .units
      .iter()
      .zip(&summary.units)
      .map(|(unit, built)| {
        (
          store.get(&built.recording).unwrap().unwrap(),
          store.get(&unit.native.unwrap()).unwrap().unwrap(),
        )
      })
      .collect();

    // A cancelled check stores nothing: the run after it still compares.
    let fired = Cancel::new();
    fired.cancel();

    let (recording, l2) = &artifacts[0];

    assert!(
      checked(&store, recording, l2, &fired).unwrap_err().is_cancelled(),
      "{id}"
    );

    for (recording, l2) in &artifacts {
      let (tally, outcome) = checked(&store, recording, l2, &idle).unwrap();

      assert_eq!(outcome, Outcome::Created, "{id}: the first check compares");
      assert!(tally.passed(), "{id}: {:#?}", tally.problems);

      // Every sample block of the file: each sentence buffer, each fixation's EEG matrix and each eye-tracking one.
      let report = L2File::report(&l2.dir).unwrap();
      let segments = &report.segments;

      let eeg_cells: u64 = ["slice", "prefix_slice", "own"]
        .iter()
        .filter_map(|kind| segments.eeg.get(*kind))
        .sum();

      let blocks = report.sentences_with_raw + eeg_cells + segments.et["samples"];
      let values = (report.samples.eeg_rows + report.samples.segment_rows) * 105 + report.samples.et_rows * 4;

      assert_eq!((tally.blocks, tally.values), (blocks, values), "{id}");

      let (again, outcome) = checked(&store, recording, l2, &idle).unwrap();

      assert_eq!(outcome, Outcome::Hit, "{id}: the second check reads the stored verdict");
      assert_eq!(again, tally, "{id}");

      // The verdict is one JSON file of an artifact keyed by the recording and its L2.
      let kept = store.get(&the_data::zuco::check_recipe(recording.key(), l2.key()).key());
      let kept = kept.unwrap().unwrap();

      assert_eq!(kept.manifest.files.len(), 1, "{id}");
      assert_eq!(kept.manifest.files[0].path, CHECK_FILE, "{id}");
    }

    // The other subject's file has the same sentences and other samples: no block of this recording equals it.
    let (recording, _) = &artifacts[0];
    let (_, other) = &artifacts[1];

    let tally = check_recording(
      &Recording::open(&recording.dir).unwrap(),
      &L2File::open(&other.dir).unwrap(),
      &idle,
    )
    .unwrap();

    assert!(!tally.passed() && tally.blocks == 0, "{id}: {tally:?}");

    assert!(
      tally
        .problems
        .iter()
        .all(|problem| problem.contains("differ from L2's")),
      "{id}"
    );

    // The same check on any number of threads gives the same tally, problems in the same order.
    let on = |threads: usize| {
      let (recording, l2) = (
        Recording::open(&recording.dir).unwrap(),
        L2File::open(&other.dir).unwrap(),
      );

      on_pool(threads, || check_recording(&recording, &l2, &idle)).unwrap()
    };

    assert_eq!(on(1), tally, "{id}");
    assert_eq!(on(4), tally, "{id}");
  }
}

#[test]
fn a_recording_checked_against_an_l2_with_a_block_it_lacks_names_that_block() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();
  let summary = build(&store, work.path());
  let recording = store.get(&summary.units[0].recording).unwrap().unwrap();
  let l2 = store.get(&summary.source.units[0].native.unwrap()).unwrap().unwrap();

  // The same file again, but for sentence 5, whose word field is a NaN placeholder instead of its word struct: its
  // L2 and its recording lack that sentence's fixations.
  let Value::Struct(mut sentences) = with_extra_sentence(7) else {
    unreachable!("the corpus is a struct array")
  };

  let fields = sentences.fields.len();
  let words = sentences.fields.iter().position(|f| f == "word").unwrap();
  sentences.values[5 * fields + words] = nan();

  let other = tempfile::tempdir().unwrap();
  write_corpus_file(other.path(), "resultsZAA_NR.mat", &Value::Struct(sentences));

  let other_store = Store::open(other.path().join("store")).unwrap();
  let other_summary = build(&other_store, other.path());
  let lesser = other_store.get(&other_summary.units[0].recording).unwrap().unwrap();

  // The recording without sentence 5's fixations lacks blocks its source's full L2 has, and holds nothing L2 lacks.
  let tally = check_recording(
    &Recording::open(&lesser.dir).unwrap(),
    &L2File::open(&l2.dir).unwrap(),
    &Cancel::new(),
  )
  .unwrap();

  assert!(!tally.passed());
  assert!(tally.blocks > 0, "the other sentences' blocks are equal");

  assert!(
    tally
      .problems
      .iter()
      .all(|p| p.contains("Fixation(5,") && p.ends_with("L2 samples with no IR extent")),
    "{:#?}",
    tally.problems
  );

  // And the other way round: the full recording holds extents the lesser L2 has no samples for.
  let lesser_l2 = other_store
    .get(&other_summary.source.units[0].native.unwrap())
    .unwrap()
    .unwrap();

  let tally = check_recording(
    &Recording::open(&recording.dir).unwrap(),
    &L2File::open(&lesser_l2.dir).unwrap(),
    &Cancel::new(),
  )
  .unwrap();

  assert!(
    tally
      .problems
      .iter()
      .all(|p| p.contains("Fixation(5,") && p.ends_with("an IR extent L2 has no samples for")),
    "{:#?}",
    tally.problems
  );

  assert_ne!(tally.problems.len(), 0, "sentence 5's fixations are missed");
}

#[test]
fn an_l2_opened_from_the_store_gives_the_lowering_each_columns_manifest_hash_and_one_opened_by_path_none() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();
  let summary = build(&store, work.path());
  let source = &summary.source.units[0];
  let mut l2 = store.get(&source.native.unwrap()).unwrap().unwrap();

  // Mark the manifest's hash of the sentence EEG, so a hash the lowering reuses is told apart from one it computes.
  let marked = Key::from(blake3::hash(b"marked"));
  let eeg = l2.manifest.files.iter_mut().find(|f| f.path == layout::EEG).unwrap();
  eeg.blake3 = marked;

  let from_store = L2File::from_artifact(&l2).unwrap();

  assert_eq!(from_store.entry(layout::EEG).map(|entry| entry.blake3), Some(marked));

  assert_eq!(
    from_store.entry(layout::ET),
    l2.manifest.files.iter().find(|f| f.path == layout::ET)
  );

  assert!(from_store.entry("samples/absent.npy").is_none());

  let unit = synthetic::unit(&source.name);
  let part = |entries: &[FileEntry]| entries.iter().find(|f| f.path == "streams/eeg/part-0.npy").cloned();

  let (_, entries) = lower_file(&ZUCO1, &from_store, &unit, &work.path().join("reused"), &Cancel::new()).unwrap();

  assert_eq!(
    part(&entries).map(|entry| entry.blake3),
    Some(marked),
    "the adopted part carries the manifest's hash: the column is not hashed again"
  );

  // Opened by path there is no manifest: the lowering hands the part over without a hash, for the store to compute.
  let by_path = L2File::open(&l2.dir).unwrap();

  assert!(by_path.entry(layout::EEG).is_none());

  let (_, entries) = lower_file(&ZUCO1, &by_path, &unit, &work.path().join("hashed"), &Cancel::new()).unwrap();

  assert_eq!(part(&entries), None);
}
