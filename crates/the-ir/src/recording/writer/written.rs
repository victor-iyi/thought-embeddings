//! A stream's written part: spans appended to it whole, from one slice, or piece by piece through a [`SpanWriter`].

use std::path::Path;

use the_store::NpyWriter;

use super::samples::{push_span, stream_mut};
use super::{RecordingWriter, StreamWriter};
use crate::error::IrError;
use crate::layout;
use crate::recording::event::{SpanId, StreamId};
use crate::recording::rules::follows;

/// One span being written piece by piece, from [`RecordingWriter::begin_span`].
///
/// [`write`](Self::write) sends each piece straight to disk, so a span of any length is written without ever being
/// held whole; [`finish`](Self::finish) records the span. The recording writer is borrowed for as long as this
/// value lives, so no event, extent or other span can be added until the span is finished.
///
/// A span that is dropped without `finish`, or whose `finish` is refused, leaves its stream unfinished:
/// [`RecordingWriter::finish`] then refuses the whole recording.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// let (mut writer, eeg) = the_ir::testing::writer_with_eeg(dir.path())?;
///
/// // A continuous session of two channels arrives in blocks; a block need not end on a row.
/// let blocks: [&[f32]; 3] = [&[0.0, 0.1, 1.0], &[1.1, 2.0, 2.1, 3.0], &[3.1]];
/// let mut span = writer.begin_span(eeg, Some(0))?;
///
/// for block in blocks {
///   span.write(block)?;
/// }
///
/// let span = span.finish()?;
/// assert_eq!(writer.span_rows(eeg, span), Some(4));
/// # Ok(())
/// # }
/// ```
#[must_use = "a span that is begun and not finished stops its recording from being finished"]
pub struct SpanWriter<'w> {
  /// The recording writer's directory, named in errors.
  dir: &'w Path,
  /// The stream the span belongs to; its written part is open.
  stream: &'w mut StreamWriter,
  /// The part the samples go into.
  part: usize,
  /// The span's first row in that part.
  start: u64,
  /// Values written so far, over every channel.
  values: u64,
  /// The span's first sample in nanoseconds from the recording's start, when the source says.
  start_ns: Option<i64>,
}

impl SpanWriter<'_> {
  /// Appends `samples` to the span: time-major values in each channel's [`Unit`](crate::Unit).
  ///
  /// A call may end in the middle of a row; the span must hold whole rows only when it is finished.
  ///
  /// See the [`SpanWriter`] example.
  ///
  /// # Errors
  ///
  /// [`IrError::Store`] if the samples cannot be written.
  pub fn write(&mut self, samples: &[f32]) -> Result<(), IrError> {
    let (_, npy) = self
      .stream
      .open
      .as_mut()
      .ok_or_else(|| IrError::invalid(self.dir, "the stream's written part is not open"))?;

    npy.write(samples)?;
    self.values += samples.len() as u64;

    Ok(())
  }

  /// Records the span over everything written and returns its index.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if nothing was written or the values do not make whole rows of the stream's channels. The
  /// stream then stays unfinished, and [`RecordingWriter::finish`] refuses the recording.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let (mut writer, eeg) = the_ir::testing::writer_with_eeg(dir.path())?;
  /// let mut span = writer.begin_span(eeg, None)?;
  /// span.write(&[0.0, 0.1, 1.0])?;
  /// assert!(span.finish().is_err(), "three values are not whole rows of two channels");
  /// assert!(writer.finish().is_err(), "the stream holds a span that was never finished");
  /// # Ok(())
  /// # }
  /// ```
  pub fn finish(self) -> Result<SpanId, IrError> {
    let channels = self.stream.channels as u64;

    if self.values == 0 || !self.values.is_multiple_of(channels) {
      return Err(IrError::invalid(
        self.dir,
        format!(
          "a span of {} values is not a whole, non-empty number of {channels}-channel rows",
          self.values
        ),
      ));
    }

    let rows = self.values / channels;
    self.stream.meta.parts[self.part] += rows;
    self.stream.unfinished = false;

    Ok(push_span(self.stream, self.part, self.start, rows, self.start_ns))
  }
}

impl RecordingWriter {
  /// Appends a span of time-major samples (`rows x channels`) to the stream's written part and returns its index.
  ///
  /// `samples` holds whole rows of the stream's channels, in each channel's [`Unit`](crate::Unit); `start_ns` is the
  /// span's first sample in nanoseconds from the recording's start, or `None` when the source does not say. A span
  /// too long to hold in one slice is written in pieces with [`begin_span`](Self::begin_span) instead.
  ///
  /// The first span written on a stream opens its written part, after any parts adopted so far; spans must keep
  /// (part, row) order, so a stream cannot append once a later adopted part has a span.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown stream, an empty span, a length that is not a whole number of rows, a
  /// negative start time, a stream whose last span lies in a later part, or a stream left unfinished by a
  /// [`SpanWriter`]: a span refused this way leaves the writer as it was. [`IrError::Store`] if the samples cannot be
  /// written: the stream is then unfinished, as after a dropped [`SpanWriter`].
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let (mut writer, eeg) = the_ir::testing::writer_with_eeg(dir.path())?;
  ///
  /// // Two channels, so four values are two rows.
  /// let first = writer.append_span(eeg, &[0.0, 0.1, 1.0, 1.1], Some(0))?;
  /// let second = writer.append_span(eeg, &[2.0, 2.1], None)?;
  /// assert_eq!((writer.span_rows(eeg, first), writer.span_rows(eeg, second)), (Some(2), Some(1)));
  /// assert!(writer.append_span(eeg, &[3.0], None).is_err(), "half a row");
  /// # Ok(())
  /// # }
  /// ```
  pub fn append_span(&mut self, stream: StreamId, samples: &[f32], start_ns: Option<i64>) -> Result<SpanId, IrError> {
    let channels = stream_mut(&self.dir, &mut self.streams, stream)?.channels;

    // Refused before the span is begun, so a slice of the wrong length leaves the stream as it was.
    if samples.is_empty() || !samples.len().is_multiple_of(channels) {
      return Err(IrError::invalid(
        &self.dir,
        format!(
          "a span of {} values is not a whole, non-empty number of {channels}-channel rows",
          samples.len()
        ),
      ));
    }

    let mut span = self.begin_span(stream, start_ns)?;
    span.write(samples)?;

    span.finish()
  }

  /// Begins a span on the stream's written part, to be written in pieces and finished with [`SpanWriter::finish`].
  ///
  /// Use it for a span that should not be held in memory whole (a continuous session is one span);
  /// [`append_span`](Self::append_span) is the same thing for a span already in one slice. `start_ns` is the span's
  /// first sample in nanoseconds from the recording's start, or `None` when the source does not say.
  ///
  /// See the [`SpanWriter`] example.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown stream, a negative start time, a stream whose last span lies in a later part,
  /// or a stream left unfinished by an earlier [`SpanWriter`]; [`IrError::Store`] if the part cannot be created.
  pub fn begin_span(&mut self, stream: StreamId, start_ns: Option<i64>) -> Result<SpanWriter<'_>, IrError> {
    let dir = self.dir.as_path();
    let writer = stream_mut(dir, &mut self.streams, stream)?;

    if writer.unfinished {
      return Err(IrError::invalid(
        dir,
        format!(
          "stream {} has a span that was begun and never finished",
          writer.meta.name
        ),
      ));
    }

    // `NONE` marks an unknown start in the table, so a known one cannot be negative.
    if let Some(start_ns) = start_ns
      && start_ns < 0
    {
      return Err(IrError::invalid(
        dir,
        format!("a span cannot start at {start_ns} ns, before its recording starts"),
      ));
    }

    let (part, start) = match &writer.open {
      Some((part, _)) => (*part, writer.meta.parts[*part]),
      None => (writer.meta.parts.len(), 0),
    };

    if !follows(writer.last, part, start) {
      return Err(IrError::invalid(
        dir,
        format!("appending to part {part} after a span of a later part would break the (part, row) order"),
      ));
    }

    if writer.open.is_none() {
      let npy = NpyWriter::create(
        dir,
        &layout::part_path(&writer.meta.name, part),
        &[writer.channels as u64],
      )?;

      writer.open = Some((part, npy));
      writer.meta.parts.push(0);
    }

    writer.unfinished = true;

    Ok(SpanWriter {
      dir,
      stream: writer,
      part,
      start,
      values: 0,
      start_ns,
    })
  }
}
