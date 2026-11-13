//! Files the lowering must cope with or refuse: no EEG, too little eye tracking to measure, eye-tracking segments that
//! overlap, a segment table that contradicts the buffers, fields it leaves out, and a cancel.
//!
//! Every case runs on both corpora: ZuCo 1.0's single samples are adopted as they are, ZuCo 2.0's doubles are rounded
//! and written, and the two paths share nothing below the segment table.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use the_adapter::IngestError;
use the_adapter::mat::Value;
use the_adapter::samples::Precision;
use the_data::zuco::layout::{self, EtKind, SegmentKind, segment};
use the_data::zuco::{Corpus, L2File, lower_file};
use the_ir::layout::{event, extent};
use the_ir::{EventKind, Recording};
use the_store::Cancel;

use crate::synthetic::{self, Noise, WORD, cell, corpus_value, double, nan, single, structure, text};
use crate::{CORPORA, layout_reason, parsed_as, rewrite, unit, word_sentence};

/// Lowers the artifact in `l2` as `corpus` into `work/ir`.
fn lower(corpus: &Corpus, work: &Path, l2: &Path) -> Result<Recording, IngestError> {
  let out = work.join("ir");
  lower_file(corpus, &L2File::open(l2)?, &unit(), &out, &Cancel::new())?;

  Ok(Recording::open(&out).unwrap())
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
/// points at as THE-IR holds them (a single's own bits, a double rounded to the nearest single).
fn expected_fixations(l2: &L2File) -> FixationSamples {
  let bits = |bytes: &[u8]| -> Vec<u32> {
    match l2.precision() {
      Precision::Single => bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect(),
      #[expect(clippy::cast_possible_truncation, reason = "the rounding under test")]
      Precision::Double => bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| (f64::from_le_bytes(*b) as f32).to_bits())
        .collect(),
    }
  };

  let count = |row: &[i64; segment::WIDTH], column| u64::try_from(row[column]).unwrap_or(0);
  let mut out = FixationSamples::new();

  for row in l2.segments() {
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

#[test]
fn a_well_formed_file_lowers_every_fixation_to_exactly_the_samples_its_segment_row_points_at() {
  for corpus in CORPORA {
    let work = tempfile::tempdir().unwrap();
    let l2 = parsed_as(corpus, work.path(), &corpus_value());
    let recording = lower(corpus, work.path(), &l2).unwrap();
    let file = L2File::open(&l2).unwrap();

    assert_eq!(file.precision(), corpus.precision, "{}", corpus.dataset);
    assert_eq!(fixations(&recording), expected_fixations(&file), "{}", corpus.dataset);
  }
}

#[test]
fn a_file_without_any_eeg_lowers_its_events_and_gaze_with_no_eeg_stream() {
  for corpus in CORPORA {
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

    let l2 = parsed_as(corpus, work.path(), &structure(&synthetic::SENTENCE, sentences));

    let recording = lower(corpus, work.path(), &l2).unwrap();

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
}

#[test]
fn eye_tracking_without_two_samples_in_any_segment_gives_no_gaze_stream_and_says_why() {
  for corpus in CORPORA {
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

    let l2 = parsed_as(corpus, work.path(), &structure(&synthetic::SENTENCE, vec![sentence]));

    let recording = lower(corpus, work.path(), &l2).unwrap();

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
}

#[test]
fn overlapping_eye_tracking_segments_each_get_exactly_their_own_samples() {
  for corpus in CORPORA {
    let work = tempfile::tempdir().unwrap();
    let l2 = parsed_as(corpus, work.path(), &corpus_value());

    // Point a later eye-tracking segment back into an earlier one's rows: L2 never writes that, the lowering copes.
    rewrite::<i64, { segment::WIDTH }>(&l2, layout::SEGMENTS, |rows| {
      let samples: Vec<usize> = (0..rows.len())
        .filter(|&r| rows[r][segment::ET_KIND] == EtKind::Samples as i64)
        .collect();

      let (first, later) = (samples[0], samples[2]);
      rows[later][segment::ET_START] = rows[first][segment::ET_START] + 1;
      rows[later][segment::ET_ROWS] = 2;
    });

    let recording = lower(corpus, work.path(), &l2).unwrap();

    let gaze = recording.stream_index("gaze").unwrap();
    let parts = recording.meta().streams[gaze].parts.len();

    // Beside the adopted column, the overlapping segment is copied into a part; a double file's gaze is one written
    // part anyway, and the copy is appended to it.
    match corpus.precision {
      Precision::Single => assert_eq!(parts, 2, "the adopted column and the copy"),
      Precision::Double => assert_eq!(parts, 1, "every span is written into one part"),
    }

    assert_eq!(
      fixations(&recording),
      expected_fixations(&L2File::open(&l2).unwrap()),
      "{}",
      corpus.dataset
    );
  }
}

#[test]
fn a_segment_table_that_contradicts_the_sentence_buffers_is_refused() {
  for corpus in CORPORA {
    let work = tempfile::tempdir().unwrap();
    let l2 = parsed_as(corpus, work.path(), &corpus_value());

    let slice = {
      let file = L2File::open(&l2).unwrap();

      file
        .segments()
        .iter()
        .position(|r| r[segment::KIND] == SegmentKind::Slice as i64)
        .unwrap()
    };

    let original = fs::read(l2.join(layout::SEGMENTS)).unwrap();

    // Sentence 4 of the corpus has no EEG to slice.
    rewrite::<i64, { segment::WIDTH }>(&l2, layout::SEGMENTS, |rows| rows[slice][segment::BUFFER] = 4);

    let reason = layout_reason(lower(corpus, work.path(), &l2));
    assert!(reason.contains("slices sentence 4, which has no EEG"), "{reason}");

    fs::write(l2.join(layout::SEGMENTS), &original).unwrap();

    rewrite::<i64, { segment::WIDTH }>(&l2, layout::SEGMENTS, |rows| {
      rows[slice][segment::BUFFER] = 1;
      rows[slice][segment::START] = 0;
    });

    let reason = layout_reason(lower(corpus, work.path(), &l2));
    assert!(reason.contains("starts before its buffer"), "{reason}");
  }
}

#[test]
fn a_prefix_slice_with_no_rows_of_its_own_is_refused() {
  for corpus in CORPORA {
    let work = tempfile::tempdir().unwrap();
    let l2 = parsed_as(corpus, work.path(), &corpus_value());

    // The prefix slice's tail is what sets it apart from a slice: without one its own span holds only the head.
    rewrite::<i64, { segment::WIDTH }>(&l2, layout::SEGMENTS, |rows| {
      let prefix = rows
        .iter()
        .position(|r| r[segment::KIND] == SegmentKind::PrefixSlice as i64)
        .unwrap();

      rows[prefix][segment::OWN_ROWS] = 0;
    });

    let reason = layout_reason(lower(corpus, work.path(), &l2));

    assert!(
      reason.contains("has no tail past its 2-row head"),
      "{}: {reason}",
      corpus.dataset
    );
  }
}

#[test]
fn a_fixation_slot_outside_every_word_gets_no_event_and_is_counted() {
  for corpus in CORPORA {
    // Sentence 0 has two words: index 2 is the first one past its end, 99 far past it.
    for word in [2, 99] {
      let work = tempfile::tempdir().unwrap();
      let l2 = parsed_as(corpus, work.path(), &corpus_value());
      let before = fixations(&lower(corpus, work.path(), &l2).unwrap());
      fs::remove_dir_all(work.path().join("ir")).unwrap();

      rewrite::<i64, { segment::WIDTH }>(&l2, layout::SEGMENTS, |rows| {
        assert_eq!(rows[0][segment::SENTENCE], 0);

        rows[0][segment::WORD] = word;
      });

      let recording = lower(corpus, work.path(), &l2).unwrap();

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
}

#[test]
fn band_powers_unknown_fields_and_non_scalar_measures_are_counted_not_lowered() {
  for corpus in CORPORA {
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

    let l2 = parsed_as(corpus, work.path(), &structure(&synthetic::SENTENCE, sentences));

    let recording = lower(corpus, work.path(), &l2).unwrap();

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
}

#[test]
fn a_cancelled_lowering_stops_with_a_cancellation_error() {
  for corpus in CORPORA {
    let work = tempfile::tempdir().unwrap();
    let l2 = parsed_as(corpus, work.path(), &corpus_value());
    let cancel = Cancel::new();
    cancel.cancel();

    let error = lower_file(
      corpus,
      &L2File::open(&l2).unwrap(),
      &unit(),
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
}

#[test]
fn a_file_of_no_sentences_parses_to_an_artifact_of_no_rows_and_lowers_to_a_recording_of_nothing() {
  use the_adapter::mat::{Dims, Struct};

  // A struct array of no elements, as a row (`1x0`) and as MATLAB's `struct([])` (`0x0`), with and without fields.
  for dims in [[1_u32, 0], [0, 0]] {
    for fields in [&synthetic::SENTENCE[..], &[]] {
      let empty = Value::Struct(Struct {
        dims: Dims::from(dims),
        fields: fields.iter().map(|&field| field.to_owned()).collect(),
        values: Vec::new(),
      });

      for corpus in CORPORA {
        let work = tempfile::tempdir().unwrap();
        let l2 = parsed_as(corpus, work.path(), &empty);
        let opened = L2File::open(&l2).unwrap();
        let report = L2File::report(&l2).unwrap();
        let context = format!("{} {dims:?} with {} fields", corpus.dataset, fields.len());

        assert_eq!((report.sentences, report.words), (0, 0), "{context}");
        assert_eq!((opened.sentences().len(), opened.segments().len()), (0, 0), "{context}");
        assert_eq!(opened.dims(), dims, "{context}: the root keeps its dims");

        // No sentence, so no stream and no event: the recording holds nothing, and says so by being empty.
        let recording = lower(corpus, work.path(), &l2).unwrap();

        assert_eq!(recording.events().unwrap().len(), 0, "{context}");
        assert!(recording.meta().streams.is_empty(), "{context}");
      }
    }
  }
}
