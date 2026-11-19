//! One pass over the segment table that gathers what every later step of the lowering asks of it: which rows hold
//! samples of their own, in what order the streams take them, each word's fixations, and the counts the omissions
//! report.

use super::count;
use crate::zuco::layout::{EtKind, SegmentKind, segment};

/// What the lowering needs from the segment table, gathered once.
pub(super) struct Plan<'a> {
  /// The segment table.
  segments: &'a [[i64; segment::WIDTH]],
  /// Rows of own segments, by their start in `eeg_own`.
  pub(super) own: Vec<usize>,
  /// Rows of prefix slices, by their start in `eeg_prefix`.
  pub(super) prefix: Vec<usize>,
  /// Rows with eye-tracking samples, by their start in `et`.
  pub(super) et: Vec<usize>,
  /// Every row by (sentence, word, cell): a word's fixation slots lie together, in cell order.
  order: Vec<usize>,
  /// Slots whose EEG is not a sample matrix.
  pub(super) eeg_other: usize,
  /// Slots whose eye tracking is not a sample matrix.
  pub(super) et_other: usize,
  /// EEG rows of every own segment.
  pub(super) own_rows: u64,
  /// EEG rows of every prefix slice, whole: head and tail.
  pub(super) prefix_rows: u64,
  /// Eye-tracking rows of every segment with samples.
  pub(super) et_rows: u64,
  /// The sentence and alignment of every segment found in a neighbouring sentence's buffer, in row order.
  pub(super) shifted: Vec<(i64, i64)>,
}

impl<'a> Plan<'a> {
  /// Reads `segments` once.
  pub(super) fn of(segments: &'a [[i64; segment::WIDTH]]) -> Self {
    let mut plan = Self {
      segments,
      own: Vec::new(),
      prefix: Vec::new(),
      et: Vec::new(),
      order: (0..segments.len()).collect(),
      eeg_other: 0,
      et_other: 0,
      own_rows: 0,
      prefix_rows: 0,
      et_rows: 0,
      shifted: Vec::new(),
    };

    for (r, row) in segments.iter().enumerate() {
      match SegmentKind::from_code(row[segment::KIND]) {
        Some(SegmentKind::Own) => {
          plan.own.push(r);
          plan.own_rows += count(row, segment::OWN_ROWS);
        }
        Some(SegmentKind::PrefixSlice) => {
          plan.prefix.push(r);
          plan.prefix_rows += count(row, segment::ROWS_IN) + count(row, segment::OWN_ROWS);
        }
        Some(SegmentKind::Other) => plan.eeg_other += 1,
        Some(SegmentKind::Absent | SegmentKind::Slice) | None => {}
      }

      match EtKind::from_code(row[segment::ET_KIND]) {
        Some(EtKind::Samples) => {
          plan.et.push(r);
          plan.et_rows += count(row, segment::ET_ROWS);
        }
        Some(EtKind::Other) => plan.et_other += 1,
        Some(EtKind::Absent) | None => {}
      }

      if matches!(row[segment::ALIGNMENT], -1 | 1) {
        plan.shifted.push((row[segment::SENTENCE], row[segment::ALIGNMENT]));
      }
    }

    sort_by(&mut plan.own, |r| segments[r][segment::OWN_START]);
    sort_by(&mut plan.prefix, |r| segments[r][segment::PREFIX_START]);
    sort_by(&mut plan.et, |r| segments[r][segment::ET_START]);
    sort_by(&mut plan.order, |r| word_cell(&segments[r]));

    plan
  }

  /// Segment row `r`.
  pub(super) fn row(&self, r: usize) -> &'a [i64; segment::WIDTH] {
    &self.segments[r]
  }

  /// The fixation slots of word `word` of sentence `sentence`: their segment rows, in cell order.
  pub(super) fn fixations(&self, sentence: usize, word: usize) -> &[usize] {
    let key = (
      i64::try_from(sentence).unwrap_or(i64::MAX),
      i64::try_from(word).unwrap_or(i64::MAX),
    );

    let of = |r: &usize| (self.segments[*r][segment::SENTENCE], self.segments[*r][segment::WORD]);
    let start = self.order.partition_point(|r| of(r) < key);
    let len = self.order[start..].partition_point(|r| of(r) == key);

    &self.order[start..start + len]
  }

  /// Fixation slots whose (sentence, word) `has_word` does not know: they belong to no word, so they get no event.
  pub(super) fn orphans(&self, has_word: impl Fn(i64, i64) -> bool) -> usize {
    self
      .segments
      .iter()
      .filter(|row| !has_word(row[segment::SENTENCE], row[segment::WORD]))
      .count()
  }
}

/// A segment row's place among the fixation slots: its sentence, word and cell.
fn word_cell(row: &[i64; segment::WIDTH]) -> (i64, i64, i64) {
  (row[segment::SENTENCE], row[segment::WORD], row[segment::CELL])
}

// The L2 writer emits rows in every one of these orders already, so the sort is normally skipped. When it runs it is
// stable: rows with equal keys keep their table order.
/// Sorts `rows` by `key`, unless they are sorted already.
fn sort_by<K: Ord>(rows: &mut [usize], key: impl Fn(usize) -> K) {
  if !rows.is_sorted_by_key(|&r| key(r)) {
    rows.sort_by_key(|&r| key(r));
  }
}

#[cfg(test)]
mod tests;
