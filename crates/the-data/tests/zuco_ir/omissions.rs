//! Every omission is counted, and the adopted parts reuse their L2 hashes.

use the_data::zuco::L2File;
use the_data::zuco::layout::{EtKind, segment};
use the_ir::Recording;
use the_store::Store;

use crate::corpus::{Corpus, build, build_of, corpus, corpus_of};

#[test]
fn every_omission_is_counted_and_the_adopted_part_reuses_the_l2_hash() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());

  let store = Store::open(work.path().join("store")).unwrap();
  let summary = build(&store, work.path());

  let unit = &summary.source.units[0];
  let l2 = store.get(&unit.native.unwrap()).unwrap().unwrap();
  let recording_key = summary.units[0].recording;
  let recording = store.get(&recording_key).unwrap().unwrap();
  let hash = |files: &[the_store::FileEntry], path: &str| files.iter().find(|f| f.path == path).unwrap().blake3;

  assert_eq!(
    hash(&recording.manifest.files, "streams/eeg/part-0.npy"),
    hash(&l2.manifest.files, "samples/eeg.npy")
  );

  assert_eq!(
    hash(&recording.manifest.files, "streams/gaze/part-0.npy"),
    hash(&l2.manifest.files, "samples/et.npy")
  );

  let opened = Recording::open(&recording.dir).unwrap();
  let omissions = &opened.meta().provenance.omissions;

  let has = |prefix: &str| {
    omissions
      .iter()
      .any(|o| format!("{} {}", o.count, o.what).starts_with(prefix))
  };

  for prefix in [
    "1 sentences whose rawData is not",
    "1 sentences whose word field is not a struct",
    "1 words whose content is missing, empty or whitespace",
    "1 fixation EEG cells that are not",
    "1 fixation eye-tracking cells that are not",
    "6 values of omission rate",
  ] {
    assert!(has(prefix), "no {prefix:?} in {omissions:#?}");
  }

  // The EEG stream: the sentence buffers, the own segment and the prefix slice, each an adopted L2 column.
  let eeg = &opened.meta().streams[0];
  assert_eq!(eeg.parts.len(), 3);
  assert_eq!(eeg.spans, 5 + 1 + 1);

  assert_eq!(
    hash(&recording.manifest.files, "streams/eeg/part-1.npy"),
    hash(&l2.manifest.files, "samples/eeg_own.npy")
  );

  assert_eq!(
    hash(&recording.manifest.files, "streams/eeg/part-2.npy"),
    hash(&l2.manifest.files, "samples/eeg_prefix.npy")
  );

  // The gaze stream: et.npy adopted whole, one span per eye-tracking segment, and no segment copied beside it.
  let gaze = opened.meta().streams.iter().find(|s| s.name == "gaze").unwrap();

  let et_segments = L2File::open(&l2.dir)
    .unwrap()
    .segments()
    .iter()
    .filter(|r| r[segment::ET_KIND] == EtKind::Samples as i64)
    .count();

  assert!(et_segments > 1, "the corpus has several eye-tracking segments");
  assert_eq!(gaze.parts.len(), 1, "every gaze span points into the adopted et.npy");
  assert_eq!(gaze.spans, et_segments as u64);

  assert!(
    !recording
      .manifest
      .files
      .iter()
      .any(|f| f.path.starts_with("streams/gaze/part-") && f.path != "streams/gaze/part-0.npy"),
    "no gaze samples were copied into a part of their own"
  );
}

#[test]
fn zuco2_doubles_are_written_rounded_and_counted_and_its_omissions_match_zuco1s() {
  let work = tempfile::tempdir().unwrap();
  let files = corpus_of(work.path(), Corpus::Zuco2);
  let store = Store::open(work.path().join("store")).unwrap();
  let summary = build_of(&store, work.path(), Corpus::Zuco2);

  let unit = &summary.source.units[0];
  let l2 = L2File::open(store.get(&unit.native.unwrap()).unwrap().unwrap().dir).unwrap();

  assert_eq!(l2.precision(), the_adapter::samples::Precision::Double);

  let recording = Recording::open(store.get(&summary.units[0].recording).unwrap().unwrap().dir).unwrap();
  let meta = recording.meta();

  assert_eq!(meta.id.dataset, "zuco2");
  assert_eq!(meta.provenance.adapter, "the_data::zuco2");
  assert_eq!(meta.streams[0].montage.name, the_data::zuco2::MONTAGE_NAME);

  // Every EEG value lowered (sentence buffers, the own segment, the prefix slice whole) and every gaze value.
  let report = L2File::report(l2.dir()).unwrap();
  let eeg_values = (report.samples.eeg_rows + report.samples.eeg_own_rows + report.samples.eeg_prefix_rows) * 105;

  let rounded = meta
    .provenance
    .omissions
    .iter()
    .find(|o| o.what.contains("rounded to nearest single"))
    .unwrap();

  assert_eq!(rounded.count, eeg_values + report.samples.et_rows * 4);

  // The corpus's times (1000 + 2t ms, moved off the f32 grid) all change, each by under one f32 step at 1000 ms.
  let times = meta
    .provenance
    .omissions
    .iter()
    .find(|o| o.what.starts_with("gaze time values"))
    .unwrap();

  assert_eq!(times.count, report.samples.et_rows);

  // Written, not adopted: each stream is one written part holding every span, in the order zuco1 adopts them.
  let eeg = &meta.streams[0];
  assert_eq!((eeg.parts.len(), eeg.spans), (1, 5 + 1 + 1));

  let gaze = meta.streams.iter().find(|s| s.name == "gaze").unwrap();
  assert_eq!(gaze.parts.len(), 1);

  assert_eq!(
    gaze.rate_hz, 500.0,
    "measured from the doubles' 2 ms steps: {}",
    gaze.rate_source
  );

  // The same corpus as ZuCo 1.0 has the same omissions, but for the rounding and the sample class named.
  let work1 = tempfile::tempdir().unwrap();
  corpus(work1.path());

  let store1 = Store::open(work1.path().join("store")).unwrap();
  let summary1 = build(&store1, work1.path());
  let recording1 = Recording::open(store1.get(&summary1.units[0].recording).unwrap().unwrap().dir).unwrap();

  let theirs: Vec<String> = recording1
    .meta()
    .provenance
    .omissions
    .iter()
    .map(|o| format!("{} {}", o.count, o.what.replace("single matrix", "double matrix")))
    .collect();

  let ours: Vec<String> = meta
    .provenance
    .omissions
    .iter()
    .filter(|o| o != &rounded && o != &times)
    .map(|o| format!("{} {}", o.count, o.what))
    .collect();

  assert_eq!(ours, theirs);
  assert_eq!(files.len(), 2);
}
