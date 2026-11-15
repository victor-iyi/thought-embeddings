//! [`Source`]: where one selected recording's epoch samples are read from (the mapped parts, or the resampled
//! artifact) and how its channels are kept.

use std::sync::Arc;

use the_ir::{IrError, Recording, layout::span};

use crate::epochs::segment;
use crate::error::ViewError;
use crate::resample::Resampled;
use crate::signal::Kept;
use crate::table::at;

/// One selected recording, ready to read: its stream, its kept channels and, when resampled, the resampled samples.
#[derive(Debug, Clone)]
pub(crate) struct Source {
  /// The recording's position in the dataset index.
  pub(crate) position: usize,
  /// The stream's index in the recording.
  pub(crate) stream: usize,
  /// The recording.
  pub(crate) recording: Arc<Recording>,
  /// Values per input row.
  pub(crate) channels: usize,
  /// The kept channels and their reference.
  pub(crate) kept: Kept,
  /// The resampled stream, when the frame's rate is not the recording's.
  pub(crate) resampled: Option<Arc<Resampled>>,
  /// The recording's subject as an index into the frame's subjects, or `u32::MAX` for an aggregate recording.
  pub(crate) subject: u32,
}

impl Source {
  /// The input rows segment `row` covers, `rows x channels` row-major f32, as a slice of the mapped part or of the
  /// resampled artifact: nothing is copied.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] if the segment names a part, span or rows the stream lacks.
  pub(crate) fn rows(&self, row: &[i64; segment::WIDTH]) -> Result<&[f32], ViewError> {
    let invalid = || ViewError::Ir(IrError::invalid(self.recording.dir(), format!("segment {row:?}")));

    let Some(resampled) = &self.resampled else {
      let part = self.recording.part(self.stream, at(row[segment::PART]))?;
      let start = at(row[segment::START]).checked_mul(self.channels).ok_or_else(invalid)?;
      let len = at(row[segment::ROWS]).checked_mul(self.channels).ok_or_else(invalid)?;

      return part
        .get(start..start.checked_add(len).ok_or_else(invalid)?)
        .ok_or_else(invalid);
    };

    let (first, count) = self.mapped(resampled, row).ok_or_else(invalid)?;

    resampled.rows(first, count)
  }

  /// Every row of span `span` at the frame's rate, `rows x channels` row-major f32, without a copy.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] if the stream has no such span.
  pub(crate) fn span_rows(&self, span: usize) -> Result<&[f32], ViewError> {
    let Some(resampled) = &self.resampled else {
      return Ok(self.recording.span_samples(self.stream, span)?);
    };

    let (first, rows) = resampled.span(span).ok_or_else(|| {
      ViewError::Ir(IrError::invalid(
        self.recording.dir(),
        format!("span {span} is not resampled"),
      ))
    })?;

    resampled.rows(first, rows)
  }

  /// Where segment `row` lies in its span at the frame's rate: its first row counted from the span's start, and its
  /// row count; `None` if it names a span the stream lacks.
  pub(crate) fn local(&self, row: &[i64; segment::WIDTH]) -> Option<(usize, usize)> {
    let index = at(row[segment::SPAN]);
    let span = *self.recording.spans(self.stream).ok()?.get(index)?;

    match &self.resampled {
      None => Some((
        at(row[segment::START].checked_sub(span[span::START])?),
        at(row[segment::ROWS]),
      )),
      Some(resampled) => {
        let (first, count) = self.mapped(resampled, row)?;

        Some((first.checked_sub(resampled.span(index)?.0)?, count))
      }
    }
  }

  /// The number of rows segment `row` reads, after resampling; `None` if it names a span the stream lacks.
  pub(crate) fn len(&self, row: &[i64; segment::WIDTH]) -> Option<usize> {
    match &self.resampled {
      None => Some(at(row[segment::ROWS])),
      Some(resampled) => self.mapped(resampled, row).map(|(_, count)| count),
    }
  }

  /// A segment's first resampled row and row count: its rows counted from its span's start, mapped by the ratio.
  fn mapped(&self, resampled: &Resampled, row: &[i64; segment::WIDTH]) -> Option<(usize, usize)> {
    let index = at(row[segment::SPAN]);
    let spans = self.recording.spans(self.stream).ok()?;
    let span = spans.get(index)?;
    let offset = row[segment::START].checked_sub(span[span::START])?;

    resampled.map(
      index,
      u64::try_from(offset).ok()?,
      u64::try_from(row[segment::ROWS]).ok()?,
    )
  }
}
