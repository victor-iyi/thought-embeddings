//! Edge cases of the ZuCo adapter that a well-formed corpus never reaches: files without EEG or with too little eye
//! tracking to measure, fields the lowering leaves out, L2 tables that no longer hold together, and the adapter's own
//! guards (discovery, unit shape, parity input).
//!
//! Inconsistent L2 artifacts are made by parsing a synthetic file and then rewriting one table, so every refusal is
//! checked against the reader's real failure mode rather than a hand-built artifact.

#![allow(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

mod synthetic;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use synthetic::{Noise, WORD, cell, corpus_value, double, nan, single, structure, text, write_corpus_file};
use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{Numeric, Value};
use the_adapter::{Adapter, IngestError, Job, Lowering, Native, Unit};
use the_data::zuco::layout::{self, EtKind, SegmentKind, Source, kind, node, segment, sentence};
use the_data::zuco::{L2File, digest, lower_file};
use the_data::zuco1::ZUCO1;
use the_ir::layout::{event, extent};
use the_ir::{EventKind, Recording};
use the_store::{Cancel, Npy, NpyDtype, NpyWriter};

/// The unit every lowering here stands for.
fn unit() -> Unit {
  Unit {
    name: "resultsZAA_NR.mat".to_owned(),
    subject: "ZAA".to_owned(),
    session: None,
    task: Some("NR".to_owned()),
    files: vec!["resultsZAA_NR.mat".to_owned()],
    bytes: 0,
  }
}

/// Writes `value` as a results file in `work` and parses it into L2 at `work/l2`; returns the artifact directory.
fn parsed(work: &Path, value: &Value) -> PathBuf {
  let source = write_corpus_file(work, "resultsZAA_NR.mat", value);
  let dir = work.join("l2");
  let file = fs::File::open(&source).unwrap();
  the_data::zuco1::write_l2(file, &source, &dir, &Cancel::new(), &mut |_| {}).unwrap();

  dir
}

/// Lowers the artifact in `l2` into `work/ir`.
fn lower(work: &Path, l2: &Path) -> Result<Recording, IngestError> {
  let out = work.join("ir");
  lower_file(&ZUCO1, &L2File::open(l2)?, &unit(), &[], &out, &Cancel::new())?;

  Ok(Recording::open(&out).unwrap())
}

/// Rewrites the `(n, W)` table `relative` of the artifact in `dir` through `edit`.
fn rewrite<T: NpyDtype, const W: usize>(dir: &Path, relative: &str, edit: impl FnOnce(&mut Vec<[T; W]>))
where
  [T; W]: bytemuck::Pod,
{
  let mut rows: Vec<[T; W]> = {
    let npy = Npy::open(dir.join(relative)).unwrap();
    bytemuck::cast_slice(npy.as_slice::<T>().unwrap()).to_vec()
  };

  edit(&mut rows);
  fs::remove_file(dir.join(relative)).unwrap();

  NpyWriter::<T>::write_array(
    dir,
    relative,
    &[rows.len() as u64, W as u64],
    bytemuck::cast_slice(&rows),
  )
  .unwrap();
}

/// The `Layout` error's reason, failing the test for any other outcome.
fn layout_reason<T: std::fmt::Debug>(result: Result<T, IngestError>) -> String {
  match result {
    Err(IngestError::Layout { reason, .. }) => reason,
    other => panic!("expected a layout error, got {other:?}"),
  }
}

/// `"<count> <what>"` for every omission of `recording`.
fn omissions(recording: &Recording) -> Vec<String> {
  recording
    .meta()
    .provenance
    .omissions
    .iter()
    .map(|o| format!("{} {}", o.count, o.what))
    .collect()
}

/// Whether some omission starts with `prefix`.
fn omits(recording: &Recording, prefix: &str) -> bool {
  omissions(recording).iter().any(|o| o.starts_with(prefix))
}

/// Each fixation event's EEG and gaze samples (as bits), keyed by (sentence, word, cell).
type FixationSamples = BTreeMap<(i64, i64, i64), [Option<Vec<u32>>; 2]>;

/// Every fixation of `recording` with the samples its EEG and gaze extents hold, an event's extents in one stream
/// laid end to end.
fn fixations(recording: &Recording) -> FixationSamples {
  let events = recording.events().unwrap();
  let streams = ["eeg", "gaze"].map(|name| recording.stream_index(name).and_then(|i| i64::try_from(i).ok()));
  let mut out = FixationSamples::new();

  for (row, e) in events.iter().enumerate() {
    if e[event::KIND] != EventKind::Fixation.code() {
      continue;
    }

    let word = &events[usize::try_from(e[event::PARENT]).unwrap()];
    let sentence = &events[usize::try_from(word[event::PARENT]).unwrap()];
    let mut samples = [None, None];

    for x in recording.extents().unwrap() {
      if x[extent::EVENT] == i64::try_from(row).unwrap()
        && let Some(slot) = streams.iter().position(|&s| s == Some(x[extent::STREAM]))
      {
        // A prefix slice has two extents, head then tail, in table order: together, its samples.
        samples[slot]
          .get_or_insert_with(Vec::new)
          .extend(recording.extent_samples(x).unwrap().iter().map(|v| v.to_bits()));
      }
    }

    out.insert(
      (sentence[event::ORDINAL], e[event::WORD_INDEX], e[event::ORDINAL]),
      samples,
    );
  }

  out
}

/// What [`fixations`] must find, read from the L2 segment table: every slot inside a word, with the samples its row
/// points at.
fn expected_fixations(l2: &L2File) -> FixationSamples {
  let bits = |bytes: &[u8]| -> Vec<u32> {
    bytes
      .as_chunks::<4>()
      .0
      .iter()
      .map(|b| u32::from_le_bytes(*b))
      .collect()
  };

  let count = |row: &[i64; segment::WIDTH], column| u64::try_from(row[column]).unwrap_or(0);
  let mut out = FixationSamples::new();

  for row in l2.segments().unwrap() {
    let eeg = match SegmentKind::from_code(row[segment::KIND]).unwrap() {
      SegmentKind::Slice => Some(
        l2.eeg_bytes(count(row, segment::START), count(row, segment::ROWS_IN))
          .unwrap(),
      ),
      SegmentKind::Own => Some(
        l2.eeg_own_bytes(count(row, segment::OWN_START), count(row, segment::OWN_ROWS))
          .unwrap(),
      ),
      SegmentKind::PrefixSlice => Some(
        l2.eeg_prefix_bytes(
          count(row, segment::PREFIX_START),
          count(row, segment::ROWS_IN) + count(row, segment::OWN_ROWS),
        )
        .unwrap(),
      ),
      SegmentKind::Absent | SegmentKind::Other => None,
    };

    let gaze = (EtKind::from_code(row[segment::ET_KIND]) == Some(EtKind::Samples)).then(|| {
      l2.et_bytes(count(row, segment::ET_START), count(row, segment::ET_ROWS))
        .unwrap()
    });

    out.insert(
      (row[segment::SENTENCE], row[segment::WORD], row[segment::CELL]),
      [eeg.map(bits), gaze.map(bits)],
    );
  }

  out
}

/// A one-word sentence whose word has `fields` (of [`WORD`]'s order) set to `values`.
fn word_sentence(content: &str, raw: Value, word_fields: &[&str], word: Vec<Value>) -> Vec<Value> {
  vec![
    text(content),
    raw,
    structure(word_fields, vec![word]),
    double([1, 1], vec![0.0]),
  ]
}

#[test]
fn a_file_without_any_eeg_lowers_its_events_and_gaze_with_no_eeg_stream() {
  let work = tempfile::tempdir().unwrap();
  let mut noise = Noise(3);

  let sentences = (0..2)
    .map(|s| {
      word_sentence(
        &format!("sentence {s}"),
        nan(),
        &WORD,
        vec![
          text("word"),
          double([1, 1], vec![1.0]),
          double([1, 0], vec![]),
          cell(vec![single(4, noise.et(3))]),
          double([1, 1], vec![1.0]),
        ],
      )
    })
    .collect();

  let l2 = parsed(work.path(), &structure(&synthetic::SENTENCE, sentences));

  let recording = lower(work.path(), &l2).unwrap();

  assert_eq!(recording.stream_index("eeg"), None, "no sentence or segment has EEG");
  assert!(recording.stream_index("gaze").is_some());

  assert!(
    omits(&recording, "2 sentences whose rawData is not"),
    "{:#?}",
    omissions(&recording)
  );

  let found = fixations(&recording);
  assert_eq!(found.len(), 2);

  assert!(
    found
      .values()
      .all(|[eeg, gaze]| eeg.is_none() && gaze.as_ref().is_some_and(|g| g.len() == 12))
  );

  assert_eq!(found, expected_fixations(&L2File::open(&l2).unwrap()));
}

#[test]
fn eye_tracking_without_two_samples_in_any_segment_gives_no_gaze_stream_and_says_why() {
  let work = tempfile::tempdir().unwrap();
  let mut noise = Noise(5);
  let buffer = noise.rows(4, layout::EEG_CHANNELS);

  let sentence = word_sentence(
    "one sample each",
    single(105, buffer.clone()),
    &WORD,
    vec![
      text("word"),
      double([1, 1], vec![1.0]),
      cell(vec![single(105, synthetic::rows_of(&buffer, 1, 3))]),
      cell(vec![single(4, noise.et(1)), single(4, noise.et(1))]),
      double([1, 1], vec![2.0]),
    ],
  );

  let l2 = parsed(work.path(), &structure(&synthetic::SENTENCE, vec![sentence]));

  let recording = lower(work.path(), &l2).unwrap();

  assert_eq!(recording.stream_index("gaze"), None);
  assert!(recording.stream_index("eeg").is_some());

  assert!(
    omits(&recording, "2 eye-tracking segments: no segment has two samples"),
    "{:#?}",
    omissions(&recording)
  );

  let found = fixations(&recording);
  assert!(found.values().all(|[_, gaze]| gaze.is_none()));
  assert!(found[&(0, 0, 0)][0].is_some(), "the EEG view is kept");
}

#[test]
fn overlapping_eye_tracking_segments_each_get_exactly_their_own_samples() {
  let work = tempfile::tempdir().unwrap();
  let l2 = parsed(work.path(), &corpus_value());

  // Point a later eye-tracking segment back into an earlier one's rows: L2 never writes that, the lowering copes.
  rewrite::<i64, { segment::WIDTH }>(&l2, layout::SEGMENTS, |rows| {
    let samples: Vec<usize> = (0..rows.len())
      .filter(|&r| rows[r][segment::ET_KIND] == EtKind::Samples as i64)
      .collect();

    let (first, later) = (samples[0], samples[2]);
    rows[later][segment::ET_START] = rows[first][segment::ET_START] + 1;
    rows[later][segment::ET_ROWS] = 2;
  });

  let recording = lower(work.path(), &l2).unwrap();

  let gaze = recording.stream_index("gaze").unwrap();

  assert!(
    recording.meta().streams[gaze].parts.len() > 1,
    "the overlapping segment is copied into a part"
  );

  assert_eq!(fixations(&recording), expected_fixations(&L2File::open(&l2).unwrap()));
}

#[test]
fn a_segment_table_that_contradicts_the_sentence_buffers_is_refused() {
  let work = tempfile::tempdir().unwrap();
  let l2 = parsed(work.path(), &corpus_value());

  let slice = {
    let file = L2File::open(&l2).unwrap();

    file
      .segments()
      .unwrap()
      .iter()
      .position(|r| r[segment::KIND] == SegmentKind::Slice as i64)
      .unwrap()
  };

  let original = fs::read(l2.join(layout::SEGMENTS)).unwrap();

  // Sentence 4 of the corpus has no EEG to slice.
  rewrite::<i64, { segment::WIDTH }>(&l2, layout::SEGMENTS, |rows| rows[slice][segment::BUFFER] = 4);

  let reason = layout_reason(lower(work.path(), &l2));
  assert!(reason.contains("slices sentence 4, which has no EEG"), "{reason}");

  fs::write(l2.join(layout::SEGMENTS), &original).unwrap();

  rewrite::<i64, { segment::WIDTH }>(&l2, layout::SEGMENTS, |rows| {
    rows[slice][segment::BUFFER] = 1;
    rows[slice][segment::START] = 0;
  });

  let reason = layout_reason(lower(work.path(), &l2));
  assert!(reason.contains("starts before its buffer"), "{reason}");
}

#[test]
fn a_fixation_slot_outside_every_word_gets_no_event_and_is_counted() {
  // Sentence 0 has two words: index 2 is the first one past its end, 99 far past it.
  for word in [2, 99] {
    let work = tempfile::tempdir().unwrap();
    let l2 = parsed(work.path(), &corpus_value());
    let before = fixations(&lower(work.path(), &l2).unwrap());
    fs::remove_dir_all(work.path().join("ir")).unwrap();

    rewrite::<i64, { segment::WIDTH }>(&l2, layout::SEGMENTS, |rows| {
      assert_eq!(rows[0][segment::SENTENCE], 0);

      rows[0][segment::WORD] = word;
    });

    let recording = lower(work.path(), &l2).unwrap();

    assert!(
      omits(&recording, "1 fixation slots outside any word"),
      "word {word}: {:#?}",
      omissions(&recording)
    );

    let after = fixations(&recording);
    assert_eq!(after.len(), before.len() - 1, "word {word}");

    let mut expected = expected_fixations(&L2File::open(&l2).unwrap());
    expected.retain(|&(s, w, _), _| (s, w) != (0, word));

    assert_eq!(after, expected, "word {word}");
  }
}

#[test]
fn band_powers_unknown_fields_and_non_scalar_measures_are_counted_not_lowered() {
  let work = tempfile::tempdir().unwrap();
  let names = ["content", "FFD", "FFD_t1", "TRT_g2_diff", "mystery", "nFixations"];

  let one_word = |ffd: Value| {
    vec![
      text("w"),
      ffd,
      double([1, 1], vec![0.5]),
      double([1, 1], vec![0.25]),
      text("?"),
      double([1, 1], vec![1.0]),
    ]
  };

  let sentences = vec![
    word_sentence("a", nan(), &names, one_word(double([1, 2], vec![1.0, 2.0]))),
    word_sentence("b", nan(), &names, one_word(double([1, 1], vec![7.0]))),
  ];

  let l2 = parsed(work.path(), &structure(&synthetic::SENTENCE, sentences));

  let recording = lower(work.path(), &l2).unwrap();

  for prefix in [
    "4 values of word band power",
    "2 values of sentenceData.word.mystery not lowered",
    "1 word measure values with more than one element",
    "2 values of omission rate",
  ] {
    assert!(
      omits(&recording, prefix),
      "no {prefix:?} in {:#?}",
      omissions(&recording)
    );
  }

  let names: Vec<&str> = recording.meta().features.iter().map(|f| f.name.as_str()).collect();
  assert_eq!(names, ["nFixations", "FFD"], "measures only, in declaration order");

  let features = recording.features().unwrap().unwrap();
  let events = recording.events().unwrap();

  let words: Vec<usize> = (0..events.len())
    .filter(|&r| events[r][event::KIND] == EventKind::Word.code())
    .collect();

  assert!(features[words[0] * 2 + 1].is_nan(), "a 1 x 2 FFD is left NaN");
  assert_eq!(features[words[1] * 2 + 1], 7.0);
  assert_eq!(features[words[1] * 2], 1.0);
}

#[test]
fn a_cancelled_lowering_stops_with_a_cancellation_error() {
  let work = tempfile::tempdir().unwrap();
  let l2 = parsed(work.path(), &corpus_value());
  let cancel = Cancel::new();
  cancel.cancel();

  let error = lower_file(
    &ZUCO1,
    &L2File::open(&l2).unwrap(),
    &unit(),
    &[],
    &work.path().join("ir"),
    &cancel,
  )
  .unwrap_err();

  assert!(error.is_cancelled(), "{error}");

  assert!(
    !work.path().join("ir").join(the_ir::layout::RECORDING_JSON).exists(),
    "a cancelled lowering finishes no recording"
  );
}

#[test]
fn opening_an_artifact_names_what_is_missing_or_malformed() {
  let work = tempfile::tempdir().unwrap();

  assert!(matches!(
    L2File::open(work.path().join("absent")),
    Err(IngestError::Io { .. })
  ));

  assert!(matches!(
    L2File::report(work.path().join("absent")),
    Err(IngestError::Io { .. })
  ));

  let l2 = parsed(work.path(), &corpus_value());
  fs::write(l2.join(layout::REPORT), b"{").unwrap();

  assert!(matches!(L2File::report(&l2), Err(IngestError::Json { .. })));

  fs::write(l2.join(layout::SCHEMA), b"{\"paths\": 3}").unwrap();
  assert!(matches!(L2File::open(&l2), Err(IngestError::Json { .. })));

  let again = work.path().join("again");
  fs::create_dir_all(&again).unwrap();

  let l2 = parsed(&again, &corpus_value());
  fs::remove_file(l2.join(layout::ET)).unwrap();

  assert!(
    matches!(L2File::open(&l2), Err(IngestError::Store(_))),
    "a missing table"
  );
}

#[test]
fn a_reference_to_samples_that_are_not_there_is_a_layout_error_not_a_panic() {
  let work = tempfile::tempdir().unwrap();
  let dir = parsed(work.path(), &corpus_value());

  // Every slot of the corpus has eye tracking; mark one as a placeholder.
  rewrite::<i64, { segment::WIDTH }>(&dir, layout::SEGMENTS, |rows| {
    rows[0][segment::ET_KIND] = EtKind::Other as i64;
  });

  let l2 = L2File::open(&dir).unwrap();
  let segments = l2.segments().unwrap();

  let find =
    |pred: &dyn Fn(&[i64; segment::WIDTH]) -> bool| u32::try_from(segments.iter().position(pred).unwrap()).unwrap();

  let other_eeg = find(&|r| r[segment::KIND] == SegmentKind::Other as i64);
  let absent_et = find(&|r| r[segment::ET_KIND] != EtKind::Samples as i64);

  let with = |source: Source, reference: u32| {
    let mut row = [layout::NO_REF; node::WIDTH];
    row[node::REF] = reference;

    let mut kinds = [0; kind::WIDTH];
    kinds[kind::SOURCE] = source as u8;

    l2.value_bytes(&row, kinds).map(|bytes| bytes.len())
  };

  assert_eq!(with(Source::None, layout::NO_REF).unwrap(), 0);
  assert!(layout_reason(with(Source::Segment, other_eeg)).contains("holds no samples"));
  assert!(layout_reason(with(Source::Et, absent_et)).contains("holds no eye tracking"));
  assert!(layout_reason(with(Source::Segment, 10_000)).contains("segment 10000 out of range"));
  assert!(layout_reason(with(Source::Sentence, 5)).contains("sentence 5 out of range"));
  assert!(layout_reason(with(Source::Block, u32::MAX)).contains("out of range"));

  let mut kinds = [0; kind::WIDTH];
  kinds[kind::SOURCE] = 9;

  assert!(layout_reason(l2.value_bytes(&[0; node::WIDTH], kinds)).contains("unknown source code"));

  let rows = l2.sentences().unwrap()[0][sentence::ROWS];

  assert_eq!(
    l2.eeg_bytes(0, rows).unwrap().len(),
    usize::try_from(rows).unwrap() * 105 * 4
  );

  assert!(layout_reason(l2.eeg_bytes(0, 10_000)).contains("out of range"));

  assert!(
    layout_reason(l2.et_bytes(u64::MAX, 1)).contains("out of range"),
    "overflow is caught"
  );

  assert!(layout_reason(l2.eeg_own_bytes(1, u64::MAX)).contains("out of range"));
  assert!(layout_reason(l2.eeg_prefix_bytes(10_000, 1)).contains("out of range"));
}

#[test]
fn a_sample_bearing_segment_whose_start_is_none_is_a_layout_error_not_row_zero() {
  let work = tempfile::tempdir().unwrap();
  let dir = parsed(work.path(), &corpus_value());
  let original = L2File::open(&dir).unwrap().segments().unwrap().to_vec();
  let position = |kind: SegmentKind| original.iter().position(|r| r[segment::KIND] == kind as i64).unwrap();

  let et = original
    .iter()
    .position(|r| r[segment::ET_KIND] == EtKind::Samples as i64)
    .unwrap();

  // One sample-bearing segment of each kind, and the column naming where its samples start.
  let cases = [
    (Source::Segment, position(SegmentKind::Slice), segment::START),
    (Source::Segment, position(SegmentKind::Own), segment::OWN_START),
    (
      Source::Segment,
      position(SegmentKind::PrefixSlice),
      segment::PREFIX_START,
    ),
    (Source::Et, et, segment::ET_START),
  ];

  for (source, row, column) in cases {
    rewrite::<i64, { segment::WIDTH }>(&dir, layout::SEGMENTS, |rows| {
      rows.clone_from(&original);
      rows[row][column] = layout::NONE;
    });

    let l2 = L2File::open(&dir).unwrap();
    let mut node_row = [layout::NO_REF; node::WIDTH];
    node_row[node::REF] = u32::try_from(row).unwrap();

    let mut kinds = [0; kind::WIDTH];
    kinds[kind::SOURCE] = source as u8;

    let reason = layout_reason(l2.value_bytes(&node_row, kinds));

    assert!(
      reason.contains(&format!("segment {row} has -1 in column {column}")),
      "{reason}"
    );

    assert!(digest(&l2, &Cancel::new()).is_err(), "the digest refuses it too");
  }
}

#[test]
fn a_block_naming_an_unknown_frame_is_refused() {
  let work = tempfile::tempdir().unwrap();
  let l2 = parsed(work.path(), &corpus_value());
  rewrite::<u64, { layout::block::WIDTH }>(&l2, layout::FIELDS_BLOCKS, |rows| rows[0][layout::block::FRAME] = 7);

  let reason = layout_reason(L2File::open(&l2).unwrap().block(0));

  assert!(reason.contains("block 0 names frame 7"), "{reason}");
}

#[test]
fn a_scalar_whose_bytes_do_not_fit_its_class_is_refused() {
  let work = tempfile::tempdir().unwrap();
  let value = structure(&["x"], vec![vec![double([1, 1], vec![2.5])]]);
  let l2 = parsed(work.path(), &value);

  // Relabel the double as an int32: its block still holds 8 bytes.
  rewrite::<u8, { kind::WIDTH }>(&l2, layout::FIELDS_KINDS, |rows| {
    let last = rows.len() - 1;
    rows[last][kind::CLASS] = the_adapter::mat::NumericClass::Int32.code();
  });

  let file = L2File::open(&l2).unwrap();
  let (nodes, kinds) = (file.nodes().unwrap(), file.kinds().unwrap());

  let reason = layout_reason(file.scalar(nodes.last().unwrap(), *kinds.last().unwrap()));

  assert!(reason.contains("holds 8 bytes"), "{reason}");
}

#[test]
fn the_digest_refuses_tables_that_disagree() {
  let work = tempfile::tempdir().unwrap();
  let value = structure(&["x", "y"], vec![vec![double([1, 1], vec![2.5]), text("hi")]]);
  let l2 = parsed(work.path(), &value);
  let original = fs::read(l2.join(layout::FIELDS_DIMS)).unwrap();

  // Widen the double's dims to 1 x 2: its block holds one element.
  let double_dims = {
    let file = L2File::open(&l2).unwrap();
    let path = file.patterns().iter().position(|p| p == "sentenceData.x").unwrap();

    let row = file
      .nodes()
      .unwrap()
      .iter()
      .find(|r| r[node::PATH] as usize == path)
      .unwrap();

    row[node::DIMS_START] as usize + 1
  };

  let mut dims: Vec<u32> = Npy::open(l2.join(layout::FIELDS_DIMS))
    .unwrap()
    .as_slice::<u32>()
    .unwrap()
    .to_vec();

  dims[double_dims] = 2;
  fs::remove_file(l2.join(layout::FIELDS_DIMS)).unwrap();
  NpyWriter::write_array(&l2, layout::FIELDS_DIMS, &[dims.len() as u64], &dims).unwrap();

  let reason = layout_reason(digest(&L2File::open(&l2).unwrap(), &Cancel::new()));
  assert!(reason.contains("holds 8 bytes but its dims need 16"), "{reason}");

  fs::write(l2.join(layout::FIELDS_DIMS), &original).unwrap();

  rewrite::<u8, { kind::WIDTH }>(&l2, layout::FIELDS_KINDS, |rows| {
    rows.pop();
  });

  let reason = layout_reason(digest(&L2File::open(&l2).unwrap(), &Cancel::new()));
  assert!(reason.contains("index rows but"), "{reason}");
}

#[test]
fn discovery_reads_the_matlab_files_folder_when_there_is_one_and_skips_everything_else() {
  let work = tempfile::tempdir().unwrap();
  let flat = work.path().join("flat");
  fs::create_dir_all(flat.join("resultsZZZ_NR.mat")).unwrap();
  fs::write(flat.join("resultsZAB_NR.mat"), b"12345").unwrap();
  fs::write(flat.join("notes.txt"), b"").unwrap();

  let units = ZUCO1.discover(&flat).unwrap();

  assert_eq!(units.len(), 1, "a folder named like a results file is not one");

  assert_eq!(
    (units[0].files.as_slice(), units[0].bytes),
    (&["resultsZAB_NR.mat".to_owned()][..], 5)
  );

  assert_eq!(
    (units[0].subject.as_str(), units[0].task.as_deref()),
    ("ZAB", Some("NR"))
  );

  let nested = work.path().join("nested");
  fs::create_dir_all(nested.join(the_data::zuco::MATLAB_FILES)).unwrap();
  fs::write(nested.join("Matlab files/resultsZJS_TSR.mat"), b"1").unwrap();
  fs::write(nested.join("resultsZAB_SR.mat"), b"ignored: the nested folder wins").unwrap();

  let units = ZUCO1.discover(&nested).unwrap();

  let files: Vec<&str> = units.iter().flat_map(|u| u.files.iter().map(String::as_str)).collect();
  assert_eq!(files, ["Matlab files/resultsZJS_TSR.mat"]);

  assert!(matches!(
    ZUCO1.discover(&work.path().join("absent")),
    Err(IngestError::Io { .. })
  ));
}

#[test]
fn the_adapter_refuses_a_unit_it_cannot_parse_or_lower() {
  let work = tempfile::tempdir().unwrap();
  let cancel = Cancel::new();
  let progress = |_: u64| {};
  let job = Job::new(&cancel, &progress);

  let error = Native::parse(&ZUCO1, &unit(), &mut [], work.path(), &job).unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("has 0 files")),
    "{error}"
  );

  let store = the_store::Store::open(work.path().join("store")).unwrap();
  let value = corpus_value();

  for name in ["resultsZAA_NR.mat", "resultsZAB_NR.mat"] {
    write_corpus_file(work.path(), name, &value);
  }

  let mut two = ["resultsZAA_NR.mat", "resultsZAB_NR.mat"]
    .map(|name| the_adapter::Source::open(&store, work.path(), name, true).unwrap());

  let error = Native::parse(&ZUCO1, &unit(), &mut two, &work.path().join("l2"), &job).unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("has 2 files")),
    "{error}"
  );

  let input = Lowering {
    unit: &unit(),
    native: None,
  };

  let error = ZUCO1.lower(&input, &mut [], work.path(), &job).unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("L2 artifact")),
    "{error}"
  );

  let empty = write_mat(&[], WriteOptions::default()).unwrap();

  let error = the_data::zuco1::write_l2(
    std::io::Cursor::new(empty),
    "x.mat".as_ref(),
    work.path(),
    &cancel,
    &mut |_| {},
  )
  .unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("no variable")),
    "{error}"
  );
}

#[test]
fn the_parity_comparison_reports_both_sides_and_refuses_what_is_not_a_digest() {
  let parity = Native::parity(&ZUCO1).unwrap();
  let ours = br#"{"a": {"blake3": "00", "count": 1}, "b": {"blake3": "11", "count": 2}}"#;
  let theirs = br#"{"a": {"blake3": "00", "count": 1}, "b": {"blake3": "11", "count": 3}}"#;

  let same = parity.compare(ours, ours).unwrap();
  let differs = parity.compare(ours, theirs).unwrap();

  assert!(same.pass && same.mismatched == 0 && same.matched == 2);
  assert!(!differs.pass && differs.matched == 1 && differs.mismatched == 1);

  let report: the_adapter::parity::ParityReport = serde_json::from_slice(&differs.report).unwrap();
  assert_eq!(report.patterns["b"].agreement, the_adapter::parity::Agreement::Differs);
  assert_eq!(differs.report.last(), Some(&b'\n'));

  let nothing = parity.compare(b"{}", b"{}").unwrap();

  assert!(
    !nothing.pass && nothing.matched == 0 && nothing.mismatched == 0,
    "comparing two empty digests proves nothing, so it is no pass"
  );

  for (a, b) in [(&b"not json"[..], &ours[..]), (&ours[..], &b"[1]"[..])] {
    assert!(matches!(parity.compare(a, b), Err(IngestError::Json { .. })));
  }
}

#[test]
fn a_numeric_value_never_lands_in_a_sample_file_unless_its_pattern_and_shape_say_so() {
  let work = tempfile::tempdir().unwrap();

  // A `rawData` of doubles and one of the wrong channel count: both stay generic values, and the sentence has no EEG.
  let sentences = vec![
    word_sentence("a", double([105, 2], vec![0.5; 210]), &["content"], vec![text("w")]),
    word_sentence("b", single(104, vec![0.5; 208]), &["content"], vec![text("w")]),
    word_sentence(
      "c",
      Value::Numeric(Numeric::new([105, 1], the_adapter::mat::Data::F32(vec![1.0; 105]))),
      &["content"],
      vec![text("w")],
    ),
  ];

  let dir = parsed(work.path(), &structure(&synthetic::SENTENCE, sentences));

  let l2 = L2File::open(&dir).unwrap();
  let has_raw: Vec<u64> = l2.sentences().unwrap().iter().map(|r| r[sentence::HAS_RAW]).collect();

  assert_eq!(has_raw, [0, 0, 1]);
  assert_eq!(L2File::report(&dir).unwrap().samples.eeg_rows, 1);
}
