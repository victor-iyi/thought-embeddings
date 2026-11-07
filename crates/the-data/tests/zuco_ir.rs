//! ZuCo lowered into THE-IR: a synthetic two-subject corpus built with the MAT test writer, run through
//! the engine (`the_ingest::build`) with the ZuCo adapter, and every sample, text and measure read back against the MAT values it came from.

#![allow(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

mod synthetic;

use std::collections::BTreeMap;
use std::path::Path;

use synthetic::{
  Noise, WORD, cell, corpus_value_seeded, double, nan, rows_of, single, structure, text, write_corpus_file,
};
use the_data::zuco1::layout::{EEG_CHANNELS, EtKind, segment};
use the_data::zuco1::{L2File, Zuco1};
use the_ingest::IngestError;
use the_ingest::mat::{Data, Struct, Value};
use the_ingest::{BuildSummary, Options};
use the_ir::layout::{NO_TEXT, event, event_text, extent};
use the_ir::{Capability, ContentId, EventKind, Recording, normalize};
use the_store::{Outcome, Store};

/// Sentence 5: a whitespace-only word, a slot with eye tracking but no EEG, and a NaN eye-tracking placeholder.
fn with_extra_sentence(seed: u64) -> Value {
  let Value::Struct(mut sentences) = corpus_value_seeded(seed) else {
    unreachable!("the corpus is a struct array")
  };
  let mut noise = Noise(seed + 1000);
  let buffer = noise.rows(6, EEG_CHANNELS);
  let words = structure(
    &WORD,
    vec![
      vec![
        text("  "),
        double([1, 1], vec![4.0]),
        cell(vec![single(105, rows_of(&buffer, 0, 2))]),
        cell(vec![single(4, noise.et(2))]),
        double([1, 1], vec![1.0]),
      ],
      vec![
        text("here"),
        Value::Empty,
        cell(vec![single(105, rows_of(&buffer, 3, 5))]),
        cell(vec![single(4, noise.et(3)), single(4, noise.et(2)), nan()]),
        double([1, 1], vec![3.0]),
      ],
    ],
  );
  sentences.values.extend([
    text("Extra words here"),
    single(105, buffer),
    words,
    double([1, 1], vec![0.0]),
  ]);
  sentences.dims = [1, 6].into();

  Value::Struct(sentences)
}

fn field<'a>(s: &'a Struct, element: usize, name: &str) -> Option<&'a Value> {
  let index = s.fields.iter().position(|f| f == name)?;
  s.values.get(element * s.fields.len() + index)
}

fn as_struct(value: &Value) -> Option<&Struct> {
  match value {
    Value::Struct(s) => Some(s),
    _ => None,
  }
}

/// The samples of a `channels x T` single matrix, time-major (the column-major MAT data as it is).
fn singles(value: Option<&Value>, channels: u32) -> Option<&[f32]> {
  match value? {
    Value::Numeric(n) if n.dims.len() == 2 && n.dims[0] == channels => match &n.real {
      Data::F32(data) if !data.is_empty() => Some(data),
      _ => None,
    },
    _ => None,
  }
}

fn cell_item(value: Option<&Value>, index: usize) -> Option<&Value> {
  match value? {
    Value::Cell(c) => c.items.get(index),
    _ => None,
  }
}

fn scalar(value: Option<&Value>) -> f32 {
  match value {
    Some(Value::Numeric(n)) if n.dims.iter().all(|&d| d == 1) => match &n.real {
      #[expect(clippy::cast_possible_truncation, reason = "features are f32")]
      Data::F64(data) => data[0] as f32,
      _ => f32::NAN,
    },
    _ => f32::NAN,
  }
}

fn content(value: Option<&Value>) -> Option<String> {
  match value? {
    Value::Char(c) => Some(c.text()).filter(|t| !normalize(t).is_empty()),
    _ => None,
  }
}

fn idx(value: i64) -> usize {
  usize::try_from(value).unwrap()
}

fn bits(samples: &[f32]) -> Vec<u32> {
  samples.iter().map(|v| v.to_bits()).collect()
}

fn corpus(dir: &Path) -> BTreeMap<String, Value> {
  std::fs::create_dir_all(dir).unwrap();
  let files = BTreeMap::from([
    ("resultsZAA_NR.mat".to_owned(), with_extra_sentence(7)),
    ("resultsZAB_NR.mat".to_owned(), with_extra_sentence(11)),
  ]);
  for (name, value) in &files {
    write_corpus_file(dir, name, value);
  }
  files
}

fn build(store: &Store, source: &Path) -> BuildSummary {
  the_ingest::build(store, &Zuco1, source, &Options::default()).unwrap()
}

/// Checks one recording against the MAT value it was lowered from, bit for bit.
fn check_recording(recording: &Recording, value: &Value) {
  let sentences = as_struct(value).unwrap();
  let events = recording.events().unwrap();
  let texts = recording.event_texts().unwrap();
  let eeg = recording.stream_index("eeg").unwrap();
  let gaze = recording.stream_index("gaze").unwrap();
  let mut extents: BTreeMap<(usize, usize), [i64; extent::WIDTH]> = BTreeMap::new();
  for row in recording.extents().unwrap() {
    let key = (idx(row[extent::EVENT]), idx(row[extent::STREAM]));
    assert!(extents.insert(key, *row).is_none(), "one extent per event and stream");
  }
  let samples = |event: usize, stream: usize| {
    extents
      .get(&(event, stream))
      .map(|row| bits(recording.extent_samples(row).unwrap()))
  };
  let text_of = |id: u64| (id != NO_TEXT).then(|| recording.texts().get(ContentId(id)).unwrap().1.to_owned());
  let features = recording.features().unwrap().unwrap();
  let names: Vec<&str> = recording.meta().features.iter().map(|f| f.name.as_str()).collect();
  assert_eq!(
    names,
    ["nFixations", "FFD"],
    "the measures the schema has, in declaration order"
  );

  let (mut seen_sentences, mut seen_fixations) = (0, 0);
  for (row, (event_row, ids)) in events.iter().zip(texts).enumerate() {
    let kind = EventKind::from_code(event_row[event::KIND]).unwrap();
    let parent = usize::try_from(event_row[event::PARENT]).ok();
    // The sentence index: the event's own ordinal, or its ancestors'.
    let sentence_of = |mut row: usize| loop {
      if events[row][event::KIND] == EventKind::Sentence.code() {
        break idx(events[row][event::ORDINAL]);
      }
      row = idx(events[row][event::PARENT]);
    };
    let s = sentence_of(row);
    assert_eq!(text_of(ids[event_text::TEXT]), content(field(sentences, s, "content")));
    match kind {
      EventKind::Sentence => {
        seen_sentences += 1;
        let raw = singles(field(sentences, s, "rawData"), 105);
        assert_eq!(samples(row, eeg), raw.map(bits), "sentence {s}");
      }
      EventKind::Word => {
        let w = idx(event_row[event::WORD_INDEX]);
        let words = as_struct(field(sentences, s, "word").unwrap()).unwrap();
        assert_eq!(text_of(ids[event_text::WORD]), content(field(words, w, "content")));
        let values = &features[row * 2..row * 2 + 2];
        let expected = [scalar(field(words, w, "nFixations")), scalar(field(words, w, "FFD"))];
        assert_eq!(bits(values), bits(&expected), "measures of sentence {s} word {w}");
      }
      EventKind::Fixation => {
        seen_fixations += 1;
        let (w, c) = (idx(event_row[event::WORD_INDEX]), idx(event_row[event::ORDINAL]));
        assert_eq!(events[parent.unwrap()][event::KIND], EventKind::Word.code());
        let words = as_struct(field(sentences, s, "word").unwrap()).unwrap();
        assert_eq!(text_of(ids[event_text::WORD]), content(field(words, w, "content")));
        let eeg_cell = singles(cell_item(field(words, w, "rawEEG"), c), 105);
        assert_eq!(
          samples(row, eeg),
          eeg_cell.map(bits),
          "EEG of sentence {s} word {w} cell {c}"
        );
        let et_cell = singles(cell_item(field(words, w, "rawET"), c), 4);
        assert_eq!(
          samples(row, gaze),
          et_cell.map(bits),
          "gaze of sentence {s} word {w} cell {c}"
        );
      }
      EventKind::WordOnset | EventKind::Trial => panic!("ZuCo has no {kind:?} events"),
    }
  }
  assert_eq!(seen_sentences, 6);
  assert_eq!(seen_fixations, 11, "every fixation slot of every word, EEG or not");
}

#[test]
fn a_built_dataset_reads_back_every_sample_text_and_measure_of_the_source() {
  let work = tempfile::tempdir().unwrap();
  let files = corpus(&work.path().join("zuco1"));
  let store = Store::open(work.path().join("store")).unwrap();

  let summary = build(&store, &work.path().join("zuco1"));

  let index = &summary.index;
  assert_eq!(index.recordings.len(), 2);
  assert_eq!(index.subjects, ["ZAA", "ZAB"]);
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

  let (key, dataset) = the_ingest::pinned_dataset(&store, "zuco1").unwrap().unwrap();
  assert_eq!(key, summary.key);
  for entry in &dataset.index().recordings {
    let recording = dataset.recording(&store, entry).unwrap();
    let name = &recording.meta().provenance.source;
    check_recording(&recording, &files[name]);
    let gaze = &recording.meta().streams[recording.stream_index("gaze").unwrap()];
    assert_eq!(gaze.rate_hz, 500.0, "measured from 2 ms steps: {}", gaze.rate_source);
  }
}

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
    .unwrap()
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
fn a_second_build_is_all_hits_with_the_same_key() {
  let work = tempfile::tempdir().unwrap();
  corpus(work.path());
  let store = Store::open(work.path().join("store")).unwrap();

  let first = build(&store, work.path());
  let second = build(&store, work.path());

  assert_eq!(first.lowered(), 2);
  assert_eq!(first.outcome, Outcome::Created);
  assert!(!first.nothing_done());
  assert!(second.nothing_done(), "{second:?}");
  assert!(
    second
      .units
      .iter()
      .all(|u| u.lowered == Outcome::Hit && u.native == Some(Outcome::Hit))
  );
  assert_eq!(second.key, first.key);
}

#[test]
fn an_unknown_dataset_is_a_typed_error_naming_the_implemented_ones() {
  let Err(error) = the_data::adapter("zuco9") else {
    panic!("zuco9 has no adapter");
  };

  assert!(matches!(&error, IngestError::UnknownDataset { dataset, .. } if dataset == "zuco9"));
  assert!(error.to_string().contains("zuco1"), "{error}");
}
