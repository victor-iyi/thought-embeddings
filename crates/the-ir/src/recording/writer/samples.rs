//! Streams and their adopted parts: adding a stream, taking a file of samples whole, and laying spans over it.

use std::fs;
use std::path::Path;

use the_store::{Dtype, FileEntry, Npy};

use super::{RecordingWriter, StreamWriter};
use crate::error::IrError;
use crate::ids::StreamName;
use crate::layout::{self, NONE, StreamKind, span};
use crate::montage::Montage;
use crate::recording::event::{PartId, SpanId, StreamId};
use crate::recording::meta::StreamMeta;
use crate::recording::rules::{check_stream, follows, to_i64};

impl RecordingWriter {
  /// Adds a stream whose samples have one column per channel of `montage`, and returns its index.
  ///
  /// * `name` is unique in the recording and made of `[a-z0-9_]`, since it names the stream's folder (`eeg`, `gaze`).
  /// * `kind` says what the stream carries; only [`StreamKind::Neural`] counts towards neural capabilities.
  /// * `rate_hz` is the samples per second, finite and positive, and `rate_source` where that rate comes from (the
  ///   source's header, its documentation, a measurement).
  /// * `montage` lists the channels, one per sample column; at least one.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for a repeated or unsafe name, a rate that is not finite and positive, or a montage
  /// without channels.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{StreamId, StreamKind};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let mut writer = the_ir::testing::writer(dir.path())?;
  /// let montage = the_ir::testing::eeg(2, false);
  ///
  /// let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage.clone())?;
  /// assert_eq!(eeg, StreamId(0));
  /// assert!(writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage.clone()).is_err(), "taken");
  /// assert!(writer.add_stream("../meg", StreamKind::Neural, 500.0, "header", montage.clone()).is_err(), "unsafe");
  /// assert!(writer.add_stream("meg", StreamKind::Neural, f64::NAN, "header", montage).is_err(), "no rate");
  /// # Ok(())
  /// # }
  /// ```
  pub fn add_stream(
    &mut self,
    name: &str,
    kind: StreamKind,
    rate_hz: f64,
    rate_source: &str,
    montage: Montage,
  ) -> Result<StreamId, IrError> {
    let taken = self.streams.iter().any(|s| s.meta.name == name);
    let channels = montage.channels.len();
    check_stream(&self.dir, name, taken, rate_hz, channels)?;

    // Checked just above, so this conversion cannot refuse it.
    let name = StreamName::try_from(name)?;

    self.streams.push(StreamWriter {
      meta: StreamMeta {
        name,
        kind,
        rate_hz,
        rate_source: rate_source.to_owned(),
        montage,
        parts: Vec::new(),
        rows: 0,
        spans: 0,
      },
      channels,
      open: None,
      last: None,
      spans: Vec::new(),
      unfinished: false,
    });

    Ok(StreamId(self.streams.len() - 1))
  }

  /// Adopts `source`, an NPY file of `rows x channels` f32, as a new part of the stream.
  ///
  /// The file is taken whole, so no sample is written a second time. Add spans over the part with
  /// [`add_span`](Self::add_span).
  ///
  /// The file comes in through [`std::fs::copy`]. That is a copy-on-write clone on APFS (`fclonefileat`) and on
  /// Linux filesystems that reflink (btrfs, XFS), and a full in-kernel copy elsewhere (ext4). Sharing is per clone:
  /// if the source is later re-published (a re-parse whose output early cutoff keeps), the two files hold the same
  /// bytes on separate blocks until something re-clones them.
  ///
  /// `entry` is the source's own manifest entry, when it comes from a published artifact. Its hash is then reused
  /// instead of reading the bytes again, so it must describe exactly these bytes.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown stream, a file that is not f32 of the stream's width, or an entry whose size
  /// differs from the file's (checked before the copy and again after it); [`IrError::Store`] if it cannot be mapped
  /// and [`IrError::Io`] if its size cannot be read or it cannot be copied.
  /// On an error the writer is unchanged: no part is added, and what the failed copy left of the part file is
  /// removed.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::PartId;
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let (mut writer, eeg) = the_ir::testing::writer_with_eeg(dir.path())?;
  ///
  /// // `part.npy` holds 3 rows of the stream's 2 channels.
  /// let source = tempfile::tempdir()?;
  /// the_store::NpyWriter::write_array(source.path(), "part.npy", &[3, 2], &[0.0_f32; 6])?;
  ///
  /// let part = writer.adopt_part(eeg, &source.path().join("part.npy"), None)?;
  /// assert_eq!(part, PartId(0));
  /// let span = writer.add_span(eeg, part, 0, 3, None)?;
  /// assert_eq!(writer.span_rows(eeg, span), Some(3));
  /// # Ok(())
  /// # }
  /// ```
  pub fn adopt_part(&mut self, stream: StreamId, source: &Path, entry: Option<&FileEntry>) -> Result<PartId, IrError> {
    let dir = self.dir.as_path();
    let writer = stream_mut(dir, &mut self.streams, stream)?;
    let npy = Npy::open(source)?;
    let channels = writer.channels as u64;

    let rows = match npy.shape() {
      &[rows, width] if npy.dtype() == Dtype::F32 && width == channels => rows,
      shape => {
        return Err(IrError::invalid(
          dir,
          format!(
            "{} is {:?} of shape {shape:?}, not f32 rows of {channels}",
            source.display(),
            npy.dtype()
          ),
        ));
      }
    };

    drop(npy);

    // A wrong entry is refused before anything is written. The size is checked again after the copy, which reads
    // the file as it is then.
    if let Some(entry) = entry {
      let bytes = fs::metadata(source).map_err(|error| IrError::io(source, error))?.len();

      if entry.bytes != bytes {
        return Err(wrong_size(dir, source, bytes, entry));
      }
    }

    let part = writer.meta.parts.len();
    let relative = layout::part_path(&writer.meta.name, part);
    let target = dir.join(&relative);

    if let Some(parent) = target.parent() {
      fs::create_dir_all(parent).map_err(|source| IrError::io(parent, source))?;
    }

    // Best effort in both refusals below: a stray file in a staging directory is discarded with it, and the next
    // adoption of this part overwrites it.
    let bytes = match fs::copy(source, &target) {
      Ok(bytes) => bytes,
      Err(error) => {
        let _ = fs::remove_file(&target);

        return Err(IrError::io(&target, error));
      }
    };

    if let Some(entry) = entry
      && entry.bytes != bytes
    {
      let _ = fs::remove_file(&target);

      return Err(wrong_size(dir, source, bytes, entry));
    }

    writer.meta.parts.push(rows);

    if let Some(entry) = entry {
      self.adopted.push(FileEntry {
        path: relative,
        bytes,
        blake3: entry.blake3,
      });
    }

    Ok(PartId(part))
  }

  /// Adds a span over rows `start..start + rows` of an adopted part.
  ///
  /// Spans come in (part, row) order and never overlap. `part` comes from [`adopt_part`](Self::adopt_part); the span
  /// holds at least one row and ends inside the part. `start_ns` is the span's first sample in nanoseconds from the
  /// recording's start, or `None` when unknown. Rows of a part no span covers are unreachable, so an adopted file
  /// may hold rows the adapter reassembled elsewhere.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown stream or part, the part [`append_span`](Self::append_span) writes, an empty
  /// span, a negative start time, or a span that overlaps an earlier span or leaves the part.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let (mut writer, eeg) = the_ir::testing::writer_with_eeg(dir.path())?;
  /// let source = tempfile::tempdir()?;
  /// the_store::NpyWriter::write_array(source.path(), "part.npy", &[3, 2], &[0.0_f32; 6])?;
  /// let part = writer.adopt_part(eeg, &source.path().join("part.npy"), None)?;
  ///
  /// // The part holds 3 rows.
  /// writer.add_span(eeg, part, 0, 2, None)?;
  /// assert!(writer.add_span(eeg, part, 1, 1, None).is_err(), "overlaps the first span");
  /// assert!(writer.add_span(eeg, part, 2, 0, None).is_err(), "empty");
  /// assert!(writer.add_span(eeg, part, 2, 2, None).is_err(), "leaves the part");
  /// writer.add_span(eeg, part, 2, 1, None)?;
  /// # Ok(())
  /// # }
  /// ```
  pub fn add_span(
    &mut self,
    stream: StreamId,
    part: PartId,
    start: u64,
    rows: u64,
    start_ns: Option<i64>,
  ) -> Result<SpanId, IrError> {
    let dir = self.dir.as_path();
    let writer = stream_mut(dir, &mut self.streams, stream)?;
    let written = writer.open.as_ref().map(|(open, _)| *open);

    let Some(&size) = writer.meta.parts.get(part.0) else {
      return Err(IrError::invalid(
        dir,
        format!("no part {} in stream {}", part.0, stream.0),
      ));
    };

    if written == Some(part.0) {
      return Err(IrError::invalid(dir, "spans of the written part come from append_span"));
    }

    if rows == 0 || !follows(writer.last, part.0, start) || start.checked_add(rows).is_none_or(|last| last > size) {
      return Err(IrError::invalid(
        dir,
        format!(
          "span {start}+{rows} of part {} (of {size} rows) is empty, leaves the part, or does not follow the last \
           span in (part, row) order",
          part.0
        ),
      ));
    }

    if let Some(start_ns) = start_ns
      && start_ns < 0
    {
      return Err(IrError::invalid(
        dir,
        format!("a span cannot start at {start_ns} ns, before its recording starts"),
      ));
    }

    Ok(push_span(writer, part.0, start, rows, start_ns))
  }

  /// The rows of span `span` of stream `stream`, already added, or `None` for an unknown stream or span.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{SpanId, StreamId};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let (mut writer, eeg) = the_ir::testing::writer_with_eeg(dir.path())?;
  /// let span = writer.append_span(eeg, &[0.0; 2 * 5], None)?;
  /// assert_eq!(writer.span_rows(eeg, span), Some(5));
  /// assert_eq!(writer.span_rows(eeg, SpanId(1)), None);
  /// assert_eq!(writer.span_rows(StreamId(1), span), None);
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn span_rows(&self, stream: StreamId, span: SpanId) -> Option<u64> {
    let row = self.streams.get(stream.0)?.spans.get(span.0)?;

    u64::try_from(row[span::ROWS]).ok()
  }
}

// Takes the writer's fields apart, so a caller keeps `dir` borrowed for its errors while it changes the stream: no
// method clones the directory path to name it.
/// The writer of `stream` among `streams`.
///
/// # Errors
///
/// [`IrError::Invalid`] at `dir` if the recording has no such stream.
pub(super) fn stream_mut<'s>(
  dir: &Path,
  streams: &'s mut [StreamWriter],
  stream: StreamId,
) -> Result<&'s mut StreamWriter, IrError> {
  streams
    .get_mut(stream.0)
    .ok_or_else(|| IrError::invalid(dir, format!("no stream {}", stream.0)))
}

/// Records a span of `rows` rows from row `start` of `part`, already checked, and returns its index.
///
/// The stream's counts and last span are updated; `rows` is at least 1 and the span lies inside the part.
pub(super) fn push_span(
  writer: &mut StreamWriter,
  part: usize,
  start: u64,
  rows: u64,
  start_ns: Option<i64>,
) -> SpanId {
  writer.last = Some((part, start + rows));

  writer.spans.push([
    to_i64(part as u64),
    to_i64(start),
    to_i64(rows),
    start_ns.unwrap_or(NONE),
  ]);

  writer.meta.rows += rows;
  writer.meta.spans += 1;

  SpanId(writer.spans.len() - 1)
}

/// The refusal of an adopted `source` of `bytes` bytes whose manifest `entry` gives another size.
fn wrong_size(dir: &Path, source: &Path, bytes: u64, entry: &FileEntry) -> IrError {
  IrError::invalid(
    dir,
    format!("{} has {bytes} bytes, its entry says {}", source.display(), entry.bytes),
  )
}
