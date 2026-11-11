//! ZuCo lowered into THE-IR: a synthetic two-subject corpus built with the MAT test writers, run through the engine
//! (`the_ingest::build`) with the ZuCo 1.0 adapter (MAT v5, single) and the ZuCo 2.0 adapter (MAT v7.3, double), and
//! every sample, text and measure read back against the values the native reader gives for the source file: single
//! samples bit for bit, double ones as their nearest single.

#![allow(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

mod synthetic;

use std::collections::BTreeMap;
use std::path::Path;

use synthetic::{
  Noise, WORD, as_zuco2, cell, corpus_value_seeded, double, nan, rows_of, single, structure, text, write_corpus_file,
  write_corpus_file_v73,
};
use the_adapter::Adapter;
use the_adapter::mat::{Data, Struct, Value};
use the_adapter::mat73::Mat73File;
use the_data::zuco::L2File;
use the_data::zuco::layout::{EEG_CHANNELS, EtKind, segment};
use the_data::zuco1::ZUCO1;
use the_data::zuco2::ZUCO2;
use the_ingest::IngestError;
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

/// The bits of the `f32` samples THE-IR must hold for a `channels x T` sample matrix, time-major (the column-major
/// MAT data as it is): a single matrix's own, a double matrix's rounded to nearest; `None` for anything else.
fn singles(value: Option<&Value>, channels: u32) -> Option<Vec<u32>> {
  match value? {
    Value::Numeric(n) if n.dims.len() == 2 && n.dims[0] == channels => match &n.real {
      Data::F32(data) if !data.is_empty() => Some(bits(data)),
      #[expect(clippy::cast_possible_truncation, reason = "the rounding under test")]
      Data::F64(data) if !data.is_empty() => Some(data.iter().map(|&v| (v as f32).to_bits()).collect()),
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

/// Which corpus a synthetic source stands for.
#[derive(Clone, Copy)]
enum Corpus {
  /// ZuCo 1.0: MAT v5, single samples, subjects `Z..`.
  Zuco1,
  /// ZuCo 2.0: MAT v7.3, double samples, subjects `Y..`.
  Zuco2,
}

impl Corpus {
  fn adapter(self) -> &'static (dyn Adapter + Send) {
    match self {
      Self::Zuco1 => &ZUCO1,
      Self::Zuco2 => &ZUCO2,
    }
  }
}

/// Writes the two-subject corpus into `dir`; returns each file's `sentenceData` as the native reader reads it back.
fn corpus_of(dir: &Path, corpus: Corpus) -> BTreeMap<String, Value> {
  std::fs::create_dir_all(dir).unwrap();

  let mut files = BTreeMap::new();

  for (subject, seed) in [("AA", 7), ("AB", 11)] {
    let value = with_extra_sentence(seed);

    let read = match corpus {
      Corpus::Zuco1 => {
        let name = format!("resultsZ{subject}_NR.mat");
        write_corpus_file(dir, &name, &value);

        (name, value)
      }
      Corpus::Zuco2 => {
        let name = format!("resultsY{subject}_NR.mat");
        let path = write_corpus_file_v73(dir, &name, &as_zuco2(&value), seed == 11);

        let back = Mat73File::open(std::fs::File::open(path).unwrap())
          .unwrap()
          .read("sentenceData")
          .unwrap();

        assert_eq!(
          back.as_ref(),
          Some(&as_zuco2(&value)),
          "the v7.3 file reads back as written"
        );

        (name, back.unwrap())
      }
    };

    files.insert(read.0, read.1);
  }

  files
}

fn corpus(dir: &Path) -> BTreeMap<String, Value> {
  corpus_of(dir, Corpus::Zuco1)
}

fn build_of(store: &Store, source: &Path, corpus: Corpus) -> BuildSummary {
  the_ingest::build(store, corpus.adapter(), source, &Options::default()).unwrap()
}

fn build(store: &Store, source: &Path) -> BuildSummary {
  build_of(store, source, Corpus::Zuco1)
}

/// Checks one recording against the MAT value it was lowered from, bit for bit.
fn check_recording(recording: &Recording, value: &Value) {
  let sentences = as_struct(value).unwrap();
  let events = recording.events().unwrap();
  let texts = recording.event_texts().unwrap();
  let eeg = recording.stream_index("eeg").unwrap();
  let gaze = recording.stream_index("gaze").unwrap();
  // An event's extents in one stream, in table order (a prefix slice's head, then its tail), read end to end.
  let mut extents: BTreeMap<(usize, usize), Vec<[i64; extent::WIDTH]>> = BTreeMap::new();

  for row in recording.extents().unwrap() {
    let key = (idx(row[extent::EVENT]), idx(row[extent::STREAM]));
    extents.entry(key).or_default().push(*row);
  }

  let samples = |event: usize, stream: usize| {
    extents.get(&(event, stream)).map(|rows| {
      rows
        .iter()
        .flat_map(|row| bits(recording.extent_samples(row).unwrap()))
        .collect::<Vec<_>>()
    })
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
        assert_eq!(samples(row, eeg), raw, "sentence {s}");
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
        assert_eq!(samples(row, eeg), eeg_cell, "EEG of sentence {s} word {w} cell {c}");

        let et_cell = singles(cell_item(field(words, w, "rawET"), c), 4);
        assert_eq!(samples(row, gaze), et_cell, "gaze of sentence {s} word {w} cell {c}");
      }
      EventKind::WordOnset | EventKind::Trial => panic!("ZuCo has no {kind:?} events"),
    }
  }

  assert_eq!(seen_sentences, 6);
  assert_eq!(seen_fixations, 11, "every fixation slot of every word, EEG or not");
}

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
  let files = corpus_of(&work.path().join(id), corpus);
  let store = Store::open(work.path().join("store")).unwrap();

  let summary = build_of(&store, &work.path().join(id), corpus);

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
fn zuco2_doubles_are_written_rounded_and_counted_and_its_omissions_match_zuco1s() {
  let work = tempfile::tempdir().unwrap();
  let files = corpus_of(work.path(), Corpus::Zuco2);
  let store = Store::open(work.path().join("store")).unwrap();
  let summary = build_of(&store, work.path(), Corpus::Zuco2);

  let unit = &summary.source.units[0];
  let l2 = L2File::open(store.get(&unit.native.unwrap()).unwrap().unwrap().dir).unwrap();

  assert_eq!(l2.precision().unwrap(), the_adapter::samples::Precision::Double);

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
