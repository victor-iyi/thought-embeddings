//! The recording writer: its state, how a recording is started, and how its tables are written at the end.

mod events;
mod samples;
mod written;

use std::path::{Path, PathBuf};

use the_store::{FileEntry, NpyWriter};

pub use self::written::SpanWriter;
use super::meta::{FeatureSpec, Provenance, RecordingCounts, RecordingId, RecordingMeta, StreamMeta};
use super::rules::check_features;
use crate::error::IrError;
use crate::json::write_json;
use crate::layout::{
  self, EVENT_TEXTS, EVENTS, EXTENTS, FEATURES, IR_VERSION, RECORDING_JSON, SignalForm, event, event_text, extent, span,
};
use crate::text::TextTable;

/// A stream being written: its description so far, its open part and its spans.
struct StreamWriter {
  /// The description [`RecordingWriter::finish`] stores; its part sizes and counts grow as spans are added.
  meta: StreamMeta,
  /// Columns per sample row: the montage's channel count, never 0.
  channels: usize,
  /// The part [`RecordingWriter::append_span`] and [`RecordingWriter::begin_span`] write into, once it exists.
  open: Option<(usize, NpyWriter<f32>)>,
  /// The last span's part and end row: every new span must follow it in (part, row) order, as readers require.
  last: Option<(usize, u64)>,
  /// The spans table, in the order added.
  spans: Vec<[i64; span::WIDTH]>,
  /// Whether a span was begun and has not been finished: its samples are in the part, but no span covers them yet.
  unfinished: bool,
}

/// Writes one recording into a directory (a store producer's staging directory), checking every invariant as it goes.
///
/// Samples go to disk as they are added; the event, extent, feature and text tables are held in memory and written
/// by [`finish`](Self::finish), together with [`RECORDING_JSON`]. A writer dropped before `finish` leaves partial
/// files behind, which is why it writes into a staging directory the store discards.
///
/// # Examples
///
/// ```
/// use the_ir::{
///   Channel, ChannelKind, DatasetId, Event, EventKind, Level, Montage, Provenance, RecordingId, RecordingWriter,
///   SignalForm, StreamKind, SubjectId, TaskId, Unit,
/// };
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// let id = RecordingId::new(DatasetId::from_static("demo"), SubjectId::new("S01"), TaskId::new("cued"));
/// let provenance = Provenance::new("the_data::demo", 1, "S01.csv");
/// let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
///
/// let montage = Montage::new("one electrode", vec![Channel::new("Oz", ChannelKind::Eeg, Unit::Microvolt)]);
/// let eeg = writer.add_stream("eeg", StreamKind::Neural, 100.0, "declared", montage)?;
/// let span = writer.append_span(eeg, &[0.0, 1.0, 2.0, 3.0, 4.0], Some(0))?;
///
/// let label = writer.text(Level::Label, "house")?;
/// let trial = writer.add_event(Event { text: Some(label), ..Event::new(EventKind::Trial) })?;
/// writer.add_extent(trial, eeg, span, 1, 3)?;
///
/// let (meta, _entries) = writer.finish()?;
/// assert_eq!((meta.streams[0].rows, meta.counts.events["trial"]), (5, 1));
/// # Ok(())
/// # }
/// ```
pub struct RecordingWriter {
  /// The directory the recording is written into.
  dir: PathBuf,
  /// Who and what the recording is.
  id: RecordingId,
  /// How the signal was released.
  form: SignalForm,
  /// Where it came from.
  provenance: Provenance,
  /// The declared feature columns, with unique non-empty names.
  features: Vec<FeatureSpec>,
  /// The streams, in index order.
  streams: Vec<StreamWriter>,
  /// Manifest entries of adopted parts whose hash the caller supplied.
  adopted: Vec<FileEntry>,
  /// The events table, parents before children.
  events: Vec<[i64; event::WIDTH]>,
  /// The event texts table, row for row with `events`.
  event_texts: Vec<[u64; event_text::WIDTH]>,
  /// The extents table.
  extents: Vec<[i64; extent::WIDTH]>,
  /// Feature values, `events x features` row-major, NaN until set.
  values: Vec<f32>,
  /// Every text an event names.
  texts: TextTable,
}

impl RecordingWriter {
  /// Starts a recording in `dir`, released as `form`, with the given feature columns.
  ///
  /// Nothing is written until the first span; `dir` must exist and should be empty (usually a store producer's
  /// staging directory). `features` are the per-event feature columns, in [`FEATURES`] column order; set their values
  /// with [`set_feature`](Self::set_feature).
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if two features share a name or a name is empty.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{
  ///   DatasetId, EventKind, FeatureSpec, Provenance, RecordingId, RecordingWriter, SignalForm, SubjectId, TaskId,
  /// };
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let id = RecordingId::new(DatasetId::from_static("demo"), SubjectId::new("S1"), TaskId::new("reading"));
  /// let provenance = Provenance::new("the_data::demo", 1, "S1.mat");
  /// let trt = FeatureSpec {
  ///   name: "TRT".into(),
  ///   event: EventKind::Word,
  ///   unit: "ms".into(),
  ///   description: "total reading time".into(),
  /// };
  ///
  /// let twice = vec![trt.clone(), trt.clone()];
  /// let refused = RecordingWriter::create(dir.path(), id.clone(), SignalForm::Continuous, provenance.clone(), twice);
  /// assert!(refused.is_err(), "two features named TRT");
  /// let writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![trt])?;
  /// # Ok(())
  /// # }
  /// ```
  pub fn create(
    dir: &Path,
    id: RecordingId,
    form: SignalForm,
    provenance: Provenance,
    features: Vec<FeatureSpec>,
  ) -> Result<Self, IrError> {
    check_features(dir, &features)?;

    Ok(Self {
      dir: dir.to_path_buf(),
      id,
      form,
      provenance,
      features,
      streams: Vec::new(),
      adopted: Vec::new(),
      events: Vec::new(),
      event_texts: Vec::new(),
      extents: Vec::new(),
      values: Vec::new(),
      texts: TextTable::new(),
    })
  }

  /// Writes the tables and [`RECORDING_JSON`], and returns the description with the files' entries.
  ///
  /// There is an entry for every file the writer hashed as it wrote it: the written sample parts, every table and
  /// the description itself. An adopted part has one when the caller supplied it; the store hashes any other file
  /// (an adopted part without an entry). [`FEATURES`] is written only when features were declared.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for a stream without spans or with a span that was begun and never finished,
  /// [`IrError::Store`] or [`IrError::Io`] if a file cannot be written, and [`IrError::Json`] if the description
  /// cannot be serialised.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::StreamKind;
  /// use the_ir::layout::{EVENTS, RECORDING_JSON};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let mut writer = the_ir::testing::writer(dir.path())?;
  /// writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", the_ir::testing::eeg(2, false))?;
  /// assert!(writer.finish().is_err(), "a stream without spans");
  ///
  /// let (mut writer, eeg) = the_ir::testing::writer_with_eeg(dir.path())?;
  /// writer.append_span(eeg, &[0.0; 2 * 3], None)?;
  /// let (meta, entries) = writer.finish()?;
  /// assert_eq!((meta.streams[0].rows, meta.streams[0].spans), (3, 1));
  /// assert!(entries.iter().any(|entry| entry.path == EVENTS));
  /// assert!(entries.iter().any(|entry| entry.path == RECORDING_JSON));
  /// assert!(dir.path().join(RECORDING_JSON).is_file());
  /// # Ok(())
  /// # }
  /// ```
  pub fn finish(self) -> Result<(RecordingMeta, Vec<FileEntry>), IrError> {
    let mut entries = self.adopted;
    let mut streams = Vec::new();

    for writer in self.streams {
      if writer.unfinished {
        return Err(IrError::invalid(
          &self.dir,
          format!(
            "stream {} has a span that was begun and never finished",
            writer.meta.name
          ),
        ));
      }

      if writer.spans.is_empty() {
        return Err(IrError::invalid(
          &self.dir,
          format!("stream {} has no spans", writer.meta.name),
        ));
      }

      if let Some((_, npy)) = writer.open {
        entries.push(npy.finish()?);
      }

      entries.push(NpyWriter::write_rows(
        &self.dir,
        &layout::spans_path(&writer.meta.name),
        &writer.spans,
      )?);

      streams.push(writer.meta);
    }

    // Each table is small next to the samples, and the store's writer already hashes a large one on another core
    // while it writes it, so the tables are written one after another.
    entries.push(NpyWriter::write_rows(&self.dir, EVENTS, &self.events)?);
    entries.push(NpyWriter::write_rows(&self.dir, EVENT_TEXTS, &self.event_texts)?);
    entries.push(NpyWriter::write_rows(&self.dir, EXTENTS, &self.extents)?);

    if !self.features.is_empty() {
      entries.push(NpyWriter::write_array(
        &self.dir,
        FEATURES,
        &[self.events.len() as u64, self.features.len() as u64],
        &self.values,
      )?);
    }

    entries.extend(self.texts.write(&self.dir)?);

    let counts = RecordingCounts::of(&self.events, self.extents.len(), &self.texts);

    let meta = RecordingMeta {
      ir_version: IR_VERSION,
      id: self.id,
      form: self.form,
      streams,
      features: self.features,
      counts,
      provenance: self.provenance,
    };

    // Hashed from the bytes in memory, so the store does not read the description back to hash it.
    entries.push(write_json(&self.dir, RECORDING_JSON, &meta)?);

    Ok((meta, entries))
  }
}

#[cfg(test)]
mod tests {
  use std::fs;

  use crate::{DatasetId, SubjectId, TaskId};

  use super::*;

  #[test]
  fn finishing_where_the_directory_became_a_file_reports_the_failure() -> Result<(), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let dir = root.path().join("gone");
    fs::create_dir(&dir)?;

    let id = RecordingId::new(DatasetId::from_static("d"), SubjectId::new("s"), TaskId::new("t"));
    let provenance = Provenance::new("a", 1, "s");
    let writer = RecordingWriter::create(&dir, id, SignalForm::Continuous, provenance, vec![])?;

    // Writers create missing folders, so put a file where the directory was.
    fs::remove_dir(&dir)?;
    fs::write(&dir, b"")?;

    assert!(matches!(writer.finish(), Err(IrError::Store(_) | IrError::Io { .. })));

    Ok(())
  }
}
