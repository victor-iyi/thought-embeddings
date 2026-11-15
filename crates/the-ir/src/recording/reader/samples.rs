//! The samples of an opened recording: its parts, its spans, and the slices that spans and extents cover.

use super::Recording;
use crate::error::IrError;
use crate::layout::{self, extent, span};
use crate::recording::rules::fits_in;
use crate::tables::typed;

impl Recording {
  /// Part `part` of stream `stream`: its samples, `rows x channels` time-major, without a copy.
  ///
  /// A part may hold rows no span covers.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown stream or part, and [`IrError::Store`] if the samples are not f32.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
  /// let recording = the_ir::testing::one_trial(dir.path())?;
  /// assert_eq!(recording.part(0, 0)?.len(), 3 * 2);
  /// assert!(recording.part(0, 1).is_err());
  /// # Ok(())
  /// # }
  /// ```
  pub fn part(&self, stream: usize, part: usize) -> Result<&[f32], IrError> {
    let npy = self
      .streams
      .get(stream)
      .and_then(|stream| stream.parts.get(part))
      .ok_or_else(|| IrError::invalid(&self.dir, format!("no part {part} in stream {stream}")))?;

    Ok(npy.as_slice()?)
  }

  /// The spans table of stream `stream`, columns in [`span`], sorted by part and start.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown stream or a table of the wrong shape.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
  /// let recording = the_ir::testing::one_trial(dir.path())?;
  /// // Part 0, from row 0, 3 rows, starting at 0 ns.
  /// assert_eq!(recording.spans(0)?, [[0, 0, 3, 0]]);
  /// assert!(recording.spans(1).is_err());
  /// # Ok(())
  /// # }
  /// ```
  pub fn spans(&self, stream: usize) -> Result<&[[i64; span::WIDTH]], IrError> {
    let found = self
      .streams
      .get(stream)
      .ok_or_else(|| IrError::invalid(&self.dir, format!("no stream {stream}")))?;

    typed(&self.dir, layout::SpansPath(&found.meta.name), &found.spans)
  }

  /// The samples of span `span` of stream `stream`, `rows x channels` time-major, without a copy.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown stream or span, and [`IrError::Store`] if the samples are not f32.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
  /// let recording = the_ir::testing::one_trial(dir.path())?;
  /// assert_eq!(recording.span_samples(0, 0)?, [0.0, 0.1, 1.0, 1.1, 2.0, 2.1]);
  /// assert!(recording.span_samples(0, 1).is_err());
  /// # Ok(())
  /// # }
  /// ```
  pub fn span_samples(&self, stream: usize, span: usize) -> Result<&[f32], IrError> {
    let row = *self
      .spans(stream)?
      .get(span)
      .ok_or_else(|| IrError::invalid(&self.dir, format!("no span {span} in stream {stream}")))?;

    self.slice(stream, &row, 0, row[span::ROWS])
  }

  /// The samples an extent covers, `duration x channels` time-major, without a copy.
  ///
  /// `extent` is usually a row of [`extents`](Self::extents); one built by hand is checked the same way.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if the extent does not name a span of a stream or leaves its span (an empty or negative
  /// range, or one past the span's end), and [`IrError::Store`] if the samples are not f32.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
  /// let recording = the_ir::testing::one_trial(dir.path())?;
  /// assert_eq!(recording.extent_samples(&recording.extents()?[0])?, [1.0, 1.1, 2.0, 2.1]);
  /// assert!(recording.extent_samples(&[0, 0, 0, 2, 2]).is_err(), "rows 2..4 leave the span");
  /// # Ok(())
  /// # }
  /// ```
  pub fn extent_samples(&self, extent: &[i64; extent::WIDTH]) -> Result<&[f32], IrError> {
    let invalid = || IrError::invalid(&self.dir, format!("extent {extent:?} names no span or leaves it"));
    let stream = usize::try_from(extent[extent::STREAM]).map_err(|_| invalid())?;
    let span_index = usize::try_from(extent[extent::SPAN]).map_err(|_| invalid())?;
    let span = *self.spans(stream)?.get(span_index).ok_or_else(invalid)?;
    let (onset, duration) = (extent[extent::ONSET], extent[extent::DURATION]);

    // Without this, an extent past its span would read the next span's samples from the same part.
    if !fits_in(onset, duration, span[span::ROWS]) {
      return Err(invalid());
    }

    self.slice(stream, &span, onset, duration)
  }

  /// Rows `onset..onset + rows` of `span`, counted from the span's start, as a slice of the part that holds it.
  ///
  /// `span` is a row of the spans table of stream `stream`: part, start row, rows, start time.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if the range is negative or leaves the part, and [`IrError::Store`] if the part is not
  /// f32.
  fn slice(&self, stream: usize, span: &[i64; span::WIDTH], onset: i64, rows: i64) -> Result<&[f32], IrError> {
    let invalid = || IrError::invalid(&self.dir, format!("rows {onset}+{rows} of span {span:?}"));
    let part = usize::try_from(span[span::PART]).map_err(|_| invalid())?;

    let channels = self
      .streams
      .get(stream)
      .ok_or_else(invalid)?
      .meta
      .montage
      .channels
      .len();

    let first = span[span::START]
      .checked_add(onset)
      .and_then(|first| usize::try_from(first).ok())
      .ok_or_else(invalid)?;

    let rows = usize::try_from(rows).map_err(|_| invalid())?;

    let range = first
      .checked_add(rows)
      .and_then(|end| Some(first.checked_mul(channels)?..end.checked_mul(channels)?))
      .ok_or_else(invalid)?;

    self.part(stream, part)?.get(range).ok_or_else(invalid)
  }
}
