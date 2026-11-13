//! Fixation segments placed against sentence buffers: every kind and alignment, and the last sentence's, which only the
//! finish step can place.

use the_data::zuco::layout::{self, ALIGNMENT_NONE, EEG_CHANNELS, NONE, segment};
use the_data::zuco::{L2File, SegmentKind};

use crate::rebuild::rebuild;
use crate::synthetic::{self, Noise, corpus_value, rows_of, single, structure, text, write_corpus_file};
use crate::{parse_to, read_back};

#[test]
fn every_segment_kind_and_alignment_is_recorded() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let out = work.path().join("l2");
  let report = parse_to(&out, &source);

  let eeg = &report.segments.eeg;
  assert_eq!(eeg.get("slice"), Some(&4), "{eeg:?}");
  assert_eq!(eeg.get("prefix_slice"), Some(&1));
  assert_eq!(eeg.get("own"), Some(&1));
  assert_eq!(eeg.get("other"), Some(&1), "the 1 x 1 NaN placeholder");

  let alignment = &report.segments.alignment;
  assert_eq!(alignment.get("0"), Some(&3), "{alignment:?}");
  assert_eq!(alignment.get("+1"), Some(&1));
  assert_eq!(alignment.get("-1"), Some(&1));
  assert_eq!(alignment.get("none"), Some(&1));
  assert_eq!(report.segments.shifted_sentences.get("+1"), Some(&vec![2]));
  assert_eq!(report.segments.shifted_sentences.get("-1"), Some(&vec![2]));

  let l2 = L2File::open(&out).unwrap();
  let segments = l2.segments();

  let shifted = segments
    .iter()
    .find(|s| s[segment::SENTENCE] == 2 && s[segment::CELL] == 0)
    .unwrap();

  assert_eq!(shifted[segment::BUFFER], 3);
  assert_eq!(shifted[segment::ALIGNMENT], 1);

  let prefix = segments
    .iter()
    .find(|s| s[segment::KIND] == SegmentKind::PrefixSlice as i64)
    .unwrap();

  assert_eq!((prefix[segment::ROWS_IN], prefix[segment::OWN_ROWS]), (2, 3));
  assert_eq!((prefix[segment::PREFIX_START], prefix[segment::OWN_START]), (0, NONE));

  let own = segments
    .iter()
    .find(|s| s[segment::KIND] == SegmentKind::Own as i64)
    .unwrap();

  assert_eq!(
    (
      own[segment::OWN_START],
      own[segment::OWN_ROWS],
      own[segment::PREFIX_START]
    ),
    (0, 4, NONE)
  );

  let placeholder = segments
    .iter()
    .find(|s| s[segment::KIND] == SegmentKind::Other as i64)
    .unwrap();

  assert_eq!(placeholder[segment::ALIGNMENT], ALIGNMENT_NONE);
  assert_eq!(placeholder[segment::CELL], 1, "cell order is kept");

  // Own rows: the 4-row own segment; prefix rows: the prefix slice whole, its 2-row head and 3-row tail.
  assert_eq!(report.samples.eeg_own_rows, 4);
  assert_eq!(report.samples.eeg_prefix_rows, 5);
  assert_eq!(report.samples.segment_rows, 3 + 5 + 4 + 3 + 2 + 2);
  assert_eq!(report.sentences, 5);
  assert_eq!(report.sentences_with_raw, 4);
}

#[test]
fn the_last_sentence_finds_its_eeg_in_the_previous_buffer_and_a_sentence_shifted_twice_is_listed_once() {
  let mut noise = Noise(11);
  let buffers: Vec<Vec<f32>> = [6, 10, 5].iter().map(|&t| noise.rows(t, EEG_CHANNELS)).collect();

  let one_word = |content: &str, eeg: Vec<Vec<f32>>| {
    structure(
      &["content", "rawEEG"],
      vec![vec![
        text(content),
        synthetic::cell(eeg.into_iter().map(|rows| single(105, rows)).collect()),
      ]],
    )
  };

  let sentence = |content: &str, buffer: &[f32], words| vec![text(content), single(105, buffer.to_vec()), words];

  // Sentence 0: two fixations in sentence 1's buffer (+1); sentence 1: one in its own; sentence 2, the last: one in
  // sentence 1's buffer (-1), which only the finish step can place.
  let value = structure(
    &["content", "rawData", "word"],
    vec![
      sentence(
        "a",
        &buffers[0],
        one_word("a", vec![rows_of(&buffers[1], 0, 2), rows_of(&buffers[1], 3, 5)]),
      ),
      sentence("b", &buffers[1], one_word("b", vec![rows_of(&buffers[1], 5, 8)])),
      sentence("c", &buffers[2], one_word("c", vec![rows_of(&buffers[1], 6, 9)])),
    ],
  );

  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &value);
  let out = work.path().join("l2");

  let report = parse_to(&out, &source);

  let alignment = &report.segments.alignment;
  assert_eq!(alignment.get("+1"), Some(&2), "{alignment:?}");
  assert_eq!(alignment.get("0"), Some(&1), "{alignment:?}");
  assert_eq!(alignment.get("-1"), Some(&1), "{alignment:?}");

  let shifted = &report.segments.shifted_sentences;

  assert_eq!(
    shifted.get("+1"),
    Some(&vec![0]),
    "two segments, one sentence: {shifted:?}"
  );

  assert_eq!(shifted.get("-1"), Some(&vec![2]), "{shifted:?}");
  assert_eq!(report.samples.eeg_own_rows, 0, "every segment was found in a buffer");

  let l2 = L2File::open(&out).unwrap();

  let last = l2
    .segments()
    .iter()
    .find(|s| s[segment::SENTENCE] == 2)
    .copied()
    .unwrap();

  assert_eq!(last[segment::KIND], SegmentKind::Slice as i64);
  assert_eq!((last[segment::ALIGNMENT], last[segment::BUFFER]), (-1, 1));

  let buffer_start = i64::try_from(l2.sentences()[1][layout::sentence::EEG_START]).unwrap();
  assert_eq!((last[segment::START], last[segment::ROWS_IN]), (buffer_start + 6, 3));
  assert_eq!(rebuild(&out), read_back(&source));
}
