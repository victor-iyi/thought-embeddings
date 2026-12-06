//! Unit tests of the lowering as a whole, on a two-sentence file parsed into L2 as each corpus stores it.
//!
//! They cover its three cancellation points, the bound on a word struct's size, texts that are no stimulus, the gaze
//! scan on any pool, a lowering that writes the same bytes on any pool, and how it reads a segment row's counts.

use std::path::Path;

use the_adapter::IngestError;
use the_adapter::mat::{Dims, Struct, Value};
use the_adapter::samples::RoundingLoss;
use the_ir::Recording;
use the_ir::layout::{NO_TEXT, event_text};
use the_store::{Cancel, NpyWriter};

use super::fields::read_fields;
use super::plan::Plan;
use super::streams::scan_gaze;
use super::{Polls, count, lower_file, lower_polling};
use crate::support::{TestResult, fired, pool};
use crate::zuco::adapter::Corpus;
use crate::zuco::l2::L2File;
use crate::zuco::layout::{self, EEG_CHANNELS, segment};
use crate::zuco::testing::{cell, double, parsed, single, structure, text, unit};
use crate::zuco1::ZUCO1;
use crate::zuco2::ZUCO2;

/// Two sentences, each with a four-row `rawData` and one word fixated once (two rows found in no buffer).
fn two_sentences() -> Value {
  // Distinct, exactly representable values, so no fixation can be found in a buffer it was not cut from.
  let samples = |rows: u16, seed: f32| {
    let values = rows * u16::try_from(EEG_CHANNELS).unwrap_or(u16::MAX);

    single(EEG_CHANNELS, (0..values).map(|i| seed + f32::from(i)).collect())
  };

  let sentence = |content: &str, seed: f32| {
    let words = structure(
      &["content", "rawEEG"],
      vec![vec![text(content), cell(vec![samples(2, seed + 0.5)])]],
    );

    vec![text(content), samples(4, seed), words]
  };

  structure(
    &["content", "rawData", "word"],
    vec![sentence("one", 0.0), sentence("two", 1000.0)],
  )
}

/// [`two_sentences`] as `corpus` stores it, parsed into L2 under `work`.
fn two_sentence_l2(corpus: &Corpus, work: &Path) -> Result<L2File, IngestError> {
  parsed(corpus, &two_sentences(), work)
}

#[test]
fn the_fields_scan_alone_stops_on_a_fired_cancel() -> TestResult {
  let work = tempfile::tempdir()?;
  let l2 = two_sentence_l2(&ZUCO1, work.path())?;

  assert_eq!(read_fields(&l2, 2, &Cancel::new())?.sentences.len(), 2);

  let Err(error) = read_fields(&l2, 2, &fired()) else {
    panic!("a fired cancel lets the scan finish");
  };

  assert!(error.is_cancelled(), "{error}");

  Ok(())
}

#[test]
fn each_later_stage_stops_on_its_own_fired_cancel_and_finishes_no_recording() -> TestResult {
  // Single samples are adopted and double ones converted: the stream stage polls on both paths.
  for corpus in [&ZUCO1, &ZUCO2] {
    let work = tempfile::tempdir()?;
    let l2 = two_sentence_l2(corpus, work.path())?;
    let unit = unit("resultsZAB_NR.mat");
    let (idle, fired) = (Cancel::new(), fired());

    let polls = |streams, sentences| Polls {
      scan: &idle,
      streams,
      sentences,
    };

    // Unfired, every poll lets the lowering finish, so each refusal below is one stage's alone.
    let finished = work.path().join("finished");
    lower_polling(corpus, &l2, &unit, &finished, &polls(&idle, &idle))?;

    assert!(finished.join(the_ir::layout::RECORDING_JSON).is_file());

    for (stage, polls) in [("streams", polls(&fired, &idle)), ("sentences", polls(&idle, &fired))] {
      let dir = work.path().join(stage);

      let Err(error) = lower_polling(corpus, &l2, &unit, &dir, &polls) else {
        panic!("{}: a fired {stage} cancel lets the lowering finish", corpus.dataset);
      };

      assert!(error.is_cancelled(), "{}, {stage}: {error}", corpus.dataset);

      assert!(
        !dir.join(the_ir::layout::RECORDING_JSON).exists(),
        "{}, {stage}: a cancelled lowering finishes no recording",
        corpus.dataset
      );
    }
  }

  Ok(())
}

#[test]
fn a_recording_lowered_from_doubles_holds_every_run_whole_and_in_span_order() -> TestResult {
  let work = tempfile::tempdir()?;
  let l2 = two_sentence_l2(&ZUCO2, work.path())?;
  let dir = work.path().join("ir");
  let idle = Cancel::new();

  let polls = Polls {
    scan: &idle,
    streams: &idle,
    sentences: &idle,
  };

  lower_polling(&ZUCO2, &l2, &unit("resultsYAB_NR.mat"), &dir, &polls)?;

  // The eeg stream is one written part: the two sentence buffers, then the two own segments, in that order.
  let recording = Recording::open(&dir)?;
  let part = recording.part(0, 0)?;
  let source = two_sentences();

  let Value::Struct(sentences) = &source else {
    panic!("the source is a struct array");
  };

  let singles = |value: &Value| match value {
    Value::Numeric(numeric) => match &numeric.real {
      the_adapter::mat::Data::F32(data) => data.clone(),
      other => panic!("not single samples: {other:?}"),
    },
    other => panic!("not a matrix: {other:?}"),
  };

  let fixation = |words: &Value| match words {
    Value::Struct(element) => match &element.values[1] {
      Value::Cell(cell) => singles(&cell.items[0]),
      other => panic!("not a cell: {other:?}"),
    },
    other => panic!("not a word struct: {other:?}"),
  };

  let expected: Vec<f32> = [
    singles(&sentences.values[1]),
    singles(&sentences.values[4]),
    fixation(&sentences.values[2]),
    fixation(&sentences.values[5]),
  ]
  .concat();

  assert_eq!(part.len(), expected.len());
  assert!(part.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()));

  Ok(())
}

#[test]
fn a_word_struct_claiming_more_elements_than_rows_follow_it_is_refused_not_allocated() -> TestResult {
  let work = tempfile::tempdir()?;
  let dir = two_sentence_l2(&ZUCO1, work.path())?.dir().to_path_buf();

  // Every value becomes `1 x 1000` or `(2^32 - 1) x (2^32 - 1)`: the word struct has one field value per element and
  // only a handful of rows follow it, so both counts are refused before anything is allocated for them.
  let dims = the_store::Npy::open(dir.join(layout::FIELDS_DIMS))?.len();

  for (claimed, second) in [
    ("claims 1000 elements", 1000),
    ("claims 18446744065119617025 elements", u32::MAX),
  ] {
    let first = if second == u32::MAX { u32::MAX } else { 1 };
    let damaged: Vec<u32> = (0..dims).map(|i| if i % 2 == 0 { first } else { second }).collect();
    std::fs::remove_file(dir.join(layout::FIELDS_DIMS))?;
    NpyWriter::write_array(&dir, layout::FIELDS_DIMS, &[dims as u64], &damaged)?;

    let Err(IngestError::Layout { reason, .. }) = read_fields(&L2File::open(&dir)?, 2, &Cancel::new()) else {
      panic!("a word struct larger than the rows that follow it is allocated");
    };

    assert!(reason.contains(claimed), "{reason}");
    assert!(reason.contains("rows follow it"), "{reason}");
  }

  Ok(())
}

#[test]
fn a_whitespace_text_is_read_as_no_stimulus_once_and_counted_as_missing() -> TestResult {
  let work = tempfile::tempdir()?;

  let words = structure(&["content"], vec![vec![text("  ")], vec![text("cat")]]);
  let sentences = structure(&["content", "word"], vec![vec![text(" \t"), words]]);
  let l2 = parsed(&ZUCO1, &sentences, work.path())?;

  let fields = read_fields(&l2, 1, &Cancel::new())?;
  let sentence = &fields.sentences[0];

  assert_eq!(sentence.text, None, "whitespace is no stimulus");

  assert_eq!(
    sentence.words.iter().map(|w| w.text.as_deref()).collect::<Vec<_>>(),
    [None, Some("cat")]
  );

  // The recording's provenance counts each of them once, and only the word with a text carries a word id.
  let dir = work.path().join("ir");
  let (meta, _) = lower_file(&ZUCO1, &l2, &unit("resultsZAB_NR.mat"), &dir, &Cancel::new())?;

  let counted = |what: &str| {
    meta
      .provenance
      .omissions
      .iter()
      .find(|omission| omission.what.starts_with(what))
      .map(|omission| omission.count)
  };

  assert_eq!(
    counted("sentences whose content is missing, empty or whitespace"),
    Some(1)
  );

  assert_eq!(counted("words whose content is missing, empty or whitespace"), Some(1));

  let recording = Recording::open(&dir)?;
  let texts = recording.event_texts()?;

  assert!(
    texts.iter().all(|row| row[event_text::TEXT] == NO_TEXT),
    "the whitespace sentence gives no event a text"
  );

  assert_eq!(
    texts.iter().filter(|row| row[event_text::WORD] != NO_TEXT).count(),
    1,
    "only the word with a text carries a word id"
  );

  Ok(())
}

#[test]
fn the_gaze_scan_gives_the_rate_and_rounding_loss_of_one_pass_over_the_times_on_any_pool() -> TestResult {
  // More segments than three scan tasks hold, so a pool with threads to spare scans them in several pieces. Each has
  // three samples 2 ms apart, at times that are no `f32`.
  const SEGMENTS: u16 = 3 * 256 + 5;

  let times = |segment: u16| [0.1, 2.1, 4.1].map(|t| t + 6.0 * f64::from(segment));

  let cells = (0..SEGMENTS)
    .map(|segment| {
      let samples = times(segment)
        .into_iter()
        .flat_map(|t| [t, 100.0, 200.0, 3.5])
        .collect();

      double([4, 3], samples)
    })
    .collect();

  let words = structure(&["content", "rawET"], vec![vec![text("cat"), cell(cells)]]);
  let sentences = structure(&["content", "word"], vec![vec![text("A cat."), words]]);

  let work = tempfile::tempdir()?;
  let l2 = parsed(&ZUCO2, &sentences, work.path())?;
  let plan = Plan::of(l2.segments());

  assert_eq!(plan.et.len(), usize::from(SEGMENTS));

  // The same scan, written out: every step within a segment, their median, and each time's change when rounded.
  let mut steps: Vec<f64> = (0..SEGMENTS)
    .flat_map(|segment| {
      let [a, b, c] = times(segment);

      [b - a, c - b]
    })
    .collect();

  steps.sort_by(f64::total_cmp);

  let median = steps[steps.len() / 2];

  #[expect(clippy::cast_possible_truncation, reason = "the rounding whose loss is measured")]
  let losses: Vec<f64> = (0..SEGMENTS)
    .flat_map(times)
    .map(|t| (t - f64::from(t as f32)).abs())
    .collect();

  let expected_loss = RoundingLoss {
    changed: losses.iter().filter(|&&lost| lost > 0.0).count() as u64,
    max_abs: losses.iter().copied().fold(0.0, f64::max),
  };

  assert_eq!(
    expected_loss.changed,
    3 * u64::from(SEGMENTS),
    "no time is an f32, so every one changes"
  );

  for threads in [1, 4] {
    let scan = pool(threads)?.install(|| scan_gaze(&l2, &plan))?;

    assert_eq!(
      scan.rate,
      Some((1000.0 / median, median, steps.len())),
      "{threads} threads"
    );

    assert_eq!(scan.time_loss, expected_loss, "{threads} threads");
  }

  Ok(())
}

// The fields read and the gaze scan run side by side; on a pool of one they run one after the other.
#[test]
fn a_lowering_writes_the_same_files_on_a_pool_of_one_as_on_a_pool_of_four() -> TestResult {
  for corpus in [&ZUCO1, &ZUCO2] {
    let work = tempfile::tempdir()?;
    let l2 = two_sentence_l2(corpus, work.path())?;
    let unit = unit("resultsZAB_NR.mat");

    let lowered = |threads: usize| -> Result<_, Box<dyn std::error::Error>> {
      let dir = work.path().join(format!("on-{threads}"));
      let (meta, entries) = pool(threads)?.install(|| lower_file(corpus, &l2, &unit, &dir, &Cancel::new()))?;

      Ok((serde_json::to_string(&meta)?, entries))
    };

    assert_eq!(lowered(1)?, lowered(4)?, "{}", corpus.dataset);
  }

  Ok(())
}

#[test]
fn a_negative_count_or_offset_reads_as_zero() {
  let mut row = [layout::NONE; segment::WIDTH];
  row[segment::OWN_ROWS] = 5;

  assert_eq!(count(&row, segment::OWN_ROWS), 5);
  assert_eq!(count(&row, segment::OWN_START), 0);
}

#[test]
fn a_word_struct_without_fields_gets_no_words_whatever_its_dims_claim() -> TestResult {
  let work = tempfile::tempdir()?;

  // A word struct array of three elements that holds no field to read them from.
  let hollow = Value::Struct(Struct {
    dims: Dims::from([1_u32, 3]),
    fields: Vec::new(),
    values: Vec::new(),
  });

  let sentences = structure(&["content", "word"], vec![vec![text("one"), hollow]]);
  let dir = parsed(&ZUCO1, &sentences, work.path())?.dir().to_path_buf();

  // Damage the dims column so every value claims `1 x (2^31 - 1)`: only a result file that lies reaches this far.
  let dims = the_store::Npy::open(dir.join(layout::FIELDS_DIMS))?.len();
  let damaged: Vec<u32> = (0..dims).map(|i| if i % 2 == 0 { 1 } else { u32::MAX >> 1 }).collect();
  std::fs::remove_file(dir.join(layout::FIELDS_DIMS))?;
  NpyWriter::write_array(&dir, layout::FIELDS_DIMS, &[dims as u64], &damaged)?;

  let l2 = L2File::open(&dir)?;
  let fields = read_fields(&l2, 1, &Cancel::new())?;

  assert!(fields.sentences[0].words.is_empty(), "no word is allocated for a claim");
  assert!(fields.sentences[0].word_struct);
  assert_eq!(fields.fieldless_words, 1);

  let ir = work.path().join("ir");
  let (meta, _) = lower_file(&ZUCO1, &l2, &unit("resultsZAB_NR.mat"), &ir, &Cancel::new())?;

  let counted = meta
    .provenance
    .omissions
    .iter()
    .find(|omission| omission.what == "word structs without fields: no word events")
    .map(|omission| omission.count);

  assert_eq!(counted, Some(1), "the omission is stated");

  Ok(())
}

#[test]
fn values_of_a_pattern_no_group_names_are_counted_once_per_value_under_its_pattern() -> TestResult {
  let work = tempfile::tempdir()?;

  let sentence = |content: &str| vec![text(content), text("x")];
  let sentences = structure(&["content", "extra"], vec![sentence("one"), sentence("two")]);
  let l2 = parsed(&ZUCO1, &sentences, work.path())?;

  let fields = read_fields(&l2, 2, &Cancel::new())?;

  assert_eq!(
    fields.unnamed.iter().map(|(p, n)| (p.as_str(), *n)).collect::<Vec<_>>(),
    [("sentenceData.extra", 2)]
  );

  Ok(())
}
