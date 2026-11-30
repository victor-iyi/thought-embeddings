//! The search the parse makes for each fixation's EEG, alone: every segment of the synthetic file placed against its
//! own sentence's buffer and both neighbours', as the L2 writer places it.
//!
//! The rows run the same placements two ways. `zuco/place/strided` searches each buffer by striding down its first
//! channel, one row apart, for every segment. `zuco/place/indexed` copies each buffer's first channel out once and
//! scans that contiguous column, as the writer does. Both give every placement the shape says, checked before any
//! clock starts and again on every iteration.

use the::data::zuco::layout::EEG_CHANNELS;
use the::data::zuco::{Placement, RowIndex, place, place_indexed};

use super::shape::{Fixation, Part, Shape};
use crate::error::{BenchError, check};
use crate::suites::signal::signal;

/// The buffers and segments of a file of one shape, in `single` samples.
pub(super) struct Searches {
  /// Each sentence's EEG, time-major.
  buffers: Vec<Vec<f32>>,
  /// Each fixation's EEG: its sentence, its samples, and where the shape put them.
  segments: Vec<(usize, Vec<f32>, Placement)>,
}

impl Searches {
  /// The buffers and segments of `shape`, made as the synthetic results file makes them.
  pub(super) fn of(shape: Shape) -> Self {
    let buffers: Vec<Vec<f32>> = (0..shape.sentences)
      .map(|sentence| signal(shape.rows * EEG_CHANNELS, shape.seed(sentence, Part::Eeg)))
      .collect();

    let rows = shape.fixation_rows;
    let mut segments = Vec::new();

    for (sentence, eeg) in buffers.iter().enumerate() {
      for word in 0..shape.words {
        let own = || signal(rows * EEG_CHANNELS, shape.seed(sentence, Part::Own(word)));
        let onset = shape.onset(word);
        let head = shape.prefix_rows();

        let (samples, placement) = match shape.fixation(sentence, word) {
          Fixation::Slice => (
            eeg[onset * EEG_CHANNELS..(onset + rows) * EEG_CHANNELS].to_vec(),
            Placement::Slice {
              buffer: 0,
              start: onset,
            },
          ),
          Fixation::PrefixSlice => {
            let mut samples = eeg[eeg.len() - head * EEG_CHANNELS..].to_vec();
            samples.extend_from_slice(&own()[head * EEG_CHANNELS..]);

            let placement = Placement::PrefixSlice {
              buffer: 0,
              start: shape.rows - head,
              rows_in: head,
            };

            (samples, placement)
          }
          Fixation::Own => (own(), Placement::Own),
          Fixation::Placeholder | Fixation::None => continue,
        };

        segments.push((sentence, samples, placement));
      }
    }

    Self { buffers, segments }
  }

  /// Bytes of the sentence buffers searched.
  pub(super) fn buffer_bytes(&self) -> u64 {
    self
      .buffers
      .iter()
      .map(|buffer| size_of_val(buffer.as_slice()) as u64)
      .sum()
  }

  /// Segments placed per iteration.
  pub(super) fn segments(&self) -> u64 {
    self.segments.len() as u64
  }

  /// Places every segment against its own buffer, the next and the previous, striding down each.
  ///
  /// # Errors
  ///
  /// [`BenchError::Check`] if a segment is not placed where the shape put it.
  pub(super) fn strided(&self) -> Result<(), BenchError> {
    for (sentence, samples, expected) in &self.segments {
      let candidates = self
        .around(*sentence)
        .map(|at| at.map(|at| self.buffers[at].as_slice()));

      check(
        place(samples, &candidates, EEG_CHANNELS) == *expected,
        "every segment is placed where the shape put it",
      )?;
    }

    Ok(())
  }

  /// Indexes every buffer once, then places every segment against its own buffer, the next and the previous.
  ///
  /// # Errors
  ///
  /// [`BenchError::Check`] if a segment is not placed where the shape put it.
  pub(super) fn indexed(&self) -> Result<(), BenchError> {
    // One buffer at a time, as the writer indexes each when it reads it.
    let indexes: Vec<RowIndex<f32>> = self.buffers.iter().map(|b| RowIndex::of(b, EEG_CHANNELS)).collect();

    for (sentence, samples, expected) in &self.segments {
      let candidates = self
        .around(*sentence)
        .map(|at| at.map(|at| (self.buffers[at].as_slice(), &indexes[at])));

      check(
        place_indexed(samples, &candidates, EEG_CHANNELS) == *expected,
        "every segment is placed where the shape put it",
      )?;
    }

    Ok(())
  }

  /// Sentence `sentence`'s own buffer, the next and the previous, where they exist.
  fn around(&self, sentence: usize) -> [Option<usize>; 3] {
    let exists = |at: usize| (at < self.buffers.len()).then_some(at);

    [
      exists(sentence),
      sentence.checked_add(1).and_then(exists),
      sentence.checked_sub(1).and_then(exists),
    ]
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn both_searches_place_every_segment_of_the_quick_file_where_the_shape_put_it() -> crate::testing::TestResult {
    let searches = Searches::of(Shape::QUICK);

    assert!(searches.segments() > 0);

    searches.strided()?;
    searches.indexed()?;

    Ok(())
  }
}
