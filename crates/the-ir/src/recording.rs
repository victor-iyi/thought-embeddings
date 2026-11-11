//! One recording (a subject, session, task and run) in the IR: streams of samples, events, extents and features.
//!
//! A [`RecordingWriter`] builds a recording in a directory, refusing anything that would break an invariant as it is
//! added; [`Recording::open`] maps the tables back without copying and checks every invariant once, so the accessors
//! after it can trust what they read.
//!
//! ```
//! use the_ir::{
//!   Channel, ChannelKind, ChannelStatus, Event, EventKind, Level, Montage, Provenance, Recording, RecordingId,
//!   RecordingWriter, SignalForm, StreamKind, Unit,
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let dir = tempfile::tempdir()?;
//! let id = RecordingId {
//!   dataset: "demo".into(),
//!   subject: "S01".into(),
//!   session: None,
//!   task: "cued".into(),
//!   run: None,
//!   aggregate: false,
//! };
//! let provenance = Provenance {
//!   adapter: "doc".into(),
//!   adapter_version: 1,
//!   source: "memory".into(),
//!   omissions: vec![],
//!   notes: vec![],
//! };
//! let montage = Montage {
//!   name: "one".into(),
//!   frame: None,
//!   provenance: None,
//!   positions_source: "none".into(),
//!   reference: None,
//!   channels: vec![Channel {
//!     name: "Oz".into(),
//!     kind: ChannelKind::Eeg,
//!     unit: Unit::Microvolt,
//!     position: None,
//!     orientation: None,
//!     status: ChannelStatus::Good,
//!   }],
//! };
//! let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
//! let eeg = writer.add_stream("eeg", StreamKind::Neural, 100.0, "declared", montage)?;
//! let span = writer.append_span(eeg, &[0.0, 1.0, 2.0, 3.0, 4.0], Some(0))?;
//! let label = writer.text(Level::Label, "house")?;
//! let trial = writer.add_event(Event { text: Some(label), ..Event::new(EventKind::Trial) })?;
//! writer.add_extent(trial, eeg, span, 1, 3)?;
//! writer.finish()?;
//!
//! let recording = Recording::open(dir.path())?;
//! assert_eq!(recording.extent_samples(&recording.extents()?[0])?, [1.0, 2.0, 3.0]);
//! assert_eq!(recording.meta().counts.events["trial"], 1);
//! # Ok(())
//! # }
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use the_store::{Dtype, FileEntry, Npy, NpyWriter};

use crate::error::IrError;
use crate::layout::{
  self, EVENT_TEXTS, EVENTS, EXTENTS, EventKind, FEATURES, IR_VERSION, NO_TEXT, NONE, RECORDING_JSON, Role, SignalForm,
  StreamKind, Timing, event, event_text, extent, span,
};
use crate::montage::Montage;
use crate::text::{ContentId, Level, TextTable, typed};

/// One stream's description, as stored in [`RECORDING_JSON`]: a sampled signal with its channels and how its
/// samples are laid out on disk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamMeta {
  /// The stream's name, unique in the recording (`eeg`, `meg`, `gaze`); it names its folder.
  pub name: String,
  /// What it carries.
  pub kind: StreamKind,
  /// Samples per second; finite and positive.
  pub rate_hz: f64,
  /// Where the rate comes from: the source's header, its documentation, or a measurement on the data.
  pub rate_source: String,
  /// Its channels, one per sample column.
  pub montage: Montage,
  /// Rows of each part file ([`layout::part_path`]), in part order.
  pub parts: Vec<u64>,
  /// Sample rows covered by spans: the stream's usable samples, which may be fewer than the parts hold.
  pub rows: u64,
  /// The number of spans.
  pub spans: u64,
}

/// A per-event value the source provides, stored as a column of [`FEATURES`], in declaration order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureSpec {
  /// The column name, such as `TRT`.
  pub name: String,
  /// The kind of event that carries it; other events hold NaN.
  pub event: EventKind,
  /// Its unit, as the source states it.
  pub unit: String,
  /// What it measures.
  pub description: String,
}

/// Where a recording came from, and what of the source it does not hold.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
  /// The adapter that lowered it, as `crate::module`.
  pub adapter: String,
  /// The adapter's version; a new version re-lowers.
  pub adapter_version: u32,
  /// The source file or folder, relative to the dataset's source root.
  pub source: String,
  /// What the adapter left out of the source, and why: the IR never drops data silently.
  pub omissions: Vec<Omission>,
  /// Facts about the source a reader of this recording must know that are not omissions (a source storing some
  /// fixations' EEG in the next sentence's buffer, say).
  #[serde(default)]
  pub notes: Vec<String>,
}

/// Something of the source the adapter did not lower, counted, so a reader sees what is missing and how much.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Omission {
  /// How many values, cells or items.
  pub count: u64,
  /// What they are, why they were left out, and where they still are.
  pub what: String,
}

/// Who and what a recording is; unique within its dataset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordingId {
  /// The dataset's id.
  pub dataset: String,
  /// The subject's code, as the source gives it.
  pub subject: String,
  /// The session, if the source has sessions.
  pub session: Option<String>,
  /// The task or condition (`NR`, `SR`, `listening`).
  pub task: String,
  /// The run, if the source splits a session into runs.
  pub run: Option<String>,
  /// Whether this is an aggregate over subjects (a released grand average): it then counts as no subject, so
  /// nothing scored per subject can run on it.
  #[serde(default)]
  pub aggregate: bool,
}

/// Row counts of a recording, checked against its tables on [`Recording::open`], so a summary read from
/// [`RECORDING_JSON`] alone is true.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordingCounts {
  /// Events by [`EventKind::name`]; kinds without events are absent.
  pub events: BTreeMap<String, u64>,
  /// Extent rows.
  pub extents: u64,
  /// Text units by [`Level::name`]; levels without units are absent.
  pub texts: BTreeMap<String, u64>,
}

/// A recording's description: the contents of [`RECORDING_JSON`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordingMeta {
  /// The IR version it was written with; [`Recording::open`] reads only [`IR_VERSION`].
  pub ir_version: u32,
  /// Who and what.
  pub id: RecordingId,
  /// How the signal was released: continuous, segmented by the source, or epoched.
  pub form: SignalForm,
  /// The streams, in index order: a [`StreamId`] or an extent's stream column indexes this list.
  pub streams: Vec<StreamMeta>,
  /// The feature columns, in [`FEATURES`] column order.
  pub features: Vec<FeatureSpec>,
  /// Row counts.
  pub counts: RecordingCounts,
  /// Where it came from.
  pub provenance: Provenance,
}

/// A stream's index in its recording, as [`RecordingWriter::add_stream`] returns it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamId(pub usize);

/// A part's index in its stream, as [`RecordingWriter::adopt_part`] returns it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PartId(pub usize);

/// A span's index in its stream, as [`RecordingWriter::append_span`] and [`RecordingWriter::add_span`] return it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpanId(pub usize);

/// An event's row in [`EVENTS`], as [`RecordingWriter::add_event`] returns it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EventId(pub usize);

/// An event to add with [`RecordingWriter::add_event`]; start from [`Event::new`] and set what applies.
///
/// ```
/// use the_ir::{Event, EventKind, Timing};
///
/// let fixation = Event { ordinal: 2, timing: Timing::EyeTracker, ..Event::new(EventKind::Fixation) };
/// assert_eq!((fixation.parent, fixation.ordinal), (None, 2));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Event {
  /// What happened.
  pub kind: EventKind,
  /// The enclosing event, which must already be written and of a kind that may enclose this one: a word or word
  /// onset in a sentence, a fixation on a word, a trial in a trial.
  pub parent: Option<EventId>,
  /// The text presented (from [`RecordingWriter::text`]).
  pub text: Option<ContentId>,
  /// The word's position in its text, from 0.
  pub word_index: Option<u32>,
  /// The word (from [`RecordingWriter::text`] at [`Level::Word`]).
  pub word: Option<ContentId>,
  /// Order among siblings of the same kind and parent, from 0.
  pub ordinal: u32,
  /// How the source knows when it happened.
  pub timing: Timing,
  /// Its part among concurrent stimuli.
  pub role: Role,
}

impl Event {
  /// An event of `kind` with nothing else set: no parent, texts or word index, ordinal 0, [`Timing::Unknown`] and
  /// [`Role::Sole`].
  ///
  /// # Arguments
  ///
  /// * `kind` - what happened; every other field takes its "not stated" value.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Event, EventKind, Role, Timing};
  ///
  /// let word = Event::new(EventKind::Word);
  /// assert_eq!((word.parent, word.text, word.ordinal), (None, None, 0));
  /// assert_eq!((word.timing, word.role), (Timing::Unknown, Role::Sole));
  /// ```
  #[must_use]
  pub const fn new(kind: EventKind) -> Self {
    Self {
      kind,
      parent: None,
      text: None,
      word_index: None,
      word: None,
      ordinal: 0,
      timing: Timing::Unknown,
      role: Role::Sole,
    }
  }
}

/// A stream being written: its description so far, its open part and its spans.
struct StreamWriter {
  /// The description [`RecordingWriter::finish`] stores; its part sizes and counts grow as spans are added.
  meta: StreamMeta,
  /// Columns per sample row: the montage's channel count, never 0.
  channels: usize,
  /// The part [`RecordingWriter::append_span`] writes into, once it exists.
  open: Option<(usize, NpyWriter<f32>)>,
  /// The last span's part and end row: every new span must follow it in (part, row) order, as readers require.
  last: Option<(usize, u64)>,
  /// The spans table, in the order added.
  spans: Vec<[i64; span::WIDTH]>,
}

/// Writes one recording into a directory (a store producer's staging directory), checking every invariant as it goes.
///
/// Samples go to disk as they are added; the event, extent, feature and text tables are held in memory and written
/// by [`finish`](Self::finish), together with [`RECORDING_JSON`]. A writer dropped before `finish` leaves partial
/// files behind, which is why it writes into a staging directory the store discards.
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
  /// Nothing is written until the first span; `dir` must exist and should be empty.
  ///
  /// # Arguments
  ///
  /// * `dir` - the directory to write into, usually a store producer's staging directory.
  /// * `id` - who and what the recording is.
  /// * `form` - how the source released the signal.
  /// * `provenance` - the adapter, the source, and what of it was left out.
  /// * `features` - the per-event feature columns, in [`FEATURES`] column order; set values with
  ///   [`set_feature`](Self::set_feature).
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if two features share a name or a name is empty.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let trt = FeatureSpec { name: "TRT".into(), event: EventKind::Word, unit: "ms".into(),
  /// #   description: "total reading time".into() };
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

  /// Adds a stream whose samples have one column per channel of `montage`, and returns its index.
  ///
  /// # Arguments
  ///
  /// * `name` - unique in the recording and made of `[a-z0-9_]`, since it names the stream's folder (`eeg`, `gaze`).
  /// * `kind` - what the stream carries; only [`StreamKind::Neural`] counts towards neural capabilities.
  /// * `rate_hz` - samples per second, finite and positive.
  /// * `rate_source` - where the rate comes from (the source's header, its documentation, a measurement).
  /// * `montage` - the channels, one per sample column; at least one.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for a repeated or unsafe name, a rate that is not finite and positive, or a montage
  /// without channels.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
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

    self.streams.push(StreamWriter {
      meta: StreamMeta {
        name: name.to_owned(),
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
    });

    Ok(StreamId(self.streams.len() - 1))
  }

  /// The writer of `stream`.
  ///
  /// # Arguments
  ///
  /// * `stream` - the stream's index, as [`add_stream`](Self::add_stream) returned it.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if the recording has no such stream.
  fn stream_mut(&mut self, stream: StreamId) -> Result<&mut StreamWriter, IrError> {
    let dir = &self.dir;

    self
      .streams
      .get_mut(stream.0)
      .ok_or_else(|| IrError::invalid(dir, format!("no stream {}", stream.0)))
  }

  /// Appends a span of time-major samples (`rows x channels`) to the stream's written part and returns its index.
  ///
  /// The first call on a stream opens its written part, after any parts adopted so far; spans must keep (part, row)
  /// order, so a stream cannot append once a later adopted part has a span.
  ///
  /// # Arguments
  ///
  /// * `stream` - a stream of this writer.
  /// * `samples` - whole rows of the stream's channels, time-major, in each channel's [`Unit`](crate::Unit).
  /// * `start_ns` - the span's first sample in nanoseconds from the recording's start, or `None` when the source
  ///   does not say.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown stream, an empty span, a length that is not a whole number of rows, or a
  /// stream whose last span lies in a later part; [`IrError::Store`] if the samples cannot be written.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
  /// # let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage)?;
  /// // Two channels, so four values are two rows.
  /// let first = writer.append_span(eeg, &[0.0, 0.1, 1.0, 1.1], Some(0))?;
  /// let second = writer.append_span(eeg, &[2.0, 2.1], None)?;
  /// assert_eq!((writer.span_rows(eeg, first), writer.span_rows(eeg, second)), (Some(2), Some(1)));
  /// assert!(writer.append_span(eeg, &[3.0], None).is_err(), "half a row");
  /// # Ok(())
  /// # }
  /// ```
  pub fn append_span(&mut self, stream: StreamId, samples: &[f32], start_ns: Option<i64>) -> Result<SpanId, IrError> {
    let dir = self.dir.clone();
    let writer = self.stream_mut(stream)?;

    if samples.is_empty() || !samples.len().is_multiple_of(writer.channels) {
      return Err(IrError::invalid(
        &dir,
        format!(
          "a span of {} values is not a whole, non-empty number of {}-channel rows",
          samples.len(),
          writer.channels
        ),
      ));
    }

    let (part, start) = match &writer.open {
      Some((part, _)) => (*part, writer.meta.parts[*part]),
      None => (writer.meta.parts.len(), 0),
    };

    if !follows(writer.last, part, start) {
      return Err(IrError::invalid(
        &dir,
        format!("appending to part {part} after a span of a later part would break the (part, row) order"),
      ));
    }

    if writer.open.is_none() {
      let npy = NpyWriter::create(
        &dir,
        &layout::part_path(&writer.meta.name, part),
        &[writer.channels as u64],
      )?;

      writer.open = Some((part, npy));
      writer.meta.parts.push(0);
    }

    let Some((_, npy)) = writer.open.as_mut() else {
      unreachable!("the written part was opened above")
    };

    npy.write(samples)?;

    let rows = (samples.len() / writer.channels) as u64;
    writer.meta.parts[part] += rows;

    Ok(push_span(writer, part, start, rows, start_ns))
  }

  /// Adopts `source`, an NPY file of `rows x channels` f32, as a new part of the stream, through [`std::fs::copy`]:
  /// a copy-on-write clone on APFS (`fclonefileat`) and on Linux filesystems that reflink (btrfs, XFS), and a full
  /// in-kernel copy elsewhere (ext4).
  ///
  /// Add spans over the part with [`add_span`](Self::add_span). Sharing is per clone: if the source is later
  /// re-published (a re-parse whose output early cutoff keeps), the two files hold the same bytes on separate blocks
  /// until something re-clones them.
  ///
  /// # Arguments
  ///
  /// * `stream` - a stream of this writer.
  /// * `source` - an NPY file of f32 with one column per channel of the stream.
  /// * `entry` - the source's own manifest entry, when it comes from a published artifact: its hash is then reused
  ///   instead of reading the bytes again, so it must describe exactly these bytes.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown stream, a file that is not f32 of the stream's width, or an entry whose size
  /// differs from the file's; [`IrError::Store`] if it cannot be mapped and [`IrError::Io`] if it cannot be copied.
  /// On an error the writer is unchanged: no part is added.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
  /// # let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage)?;
  /// # let source = tempfile::tempdir()?;
  /// # the_store::NpyWriter::write_array(source.path(), "part.npy", &[3, 2], &[0.0_f32; 6])?;
  /// // `part.npy` holds 3 rows of the stream's 2 channels.
  /// let part = writer.adopt_part(eeg, &source.path().join("part.npy"), None)?;
  /// assert_eq!(part, PartId(0));
  /// let span = writer.add_span(eeg, part, 0, 3, None)?;
  /// assert_eq!(writer.span_rows(eeg, span), Some(3));
  /// # Ok(())
  /// # }
  /// ```
  pub fn adopt_part(&mut self, stream: StreamId, source: &Path, entry: Option<&FileEntry>) -> Result<PartId, IrError> {
    let dir = self.dir.clone();
    let writer = self.stream_mut(stream)?;
    let npy = Npy::open(source)?;
    let channels = writer.channels as u64;

    let rows = match npy.shape() {
      &[rows, width] if npy.dtype() == Dtype::F32 && width == channels => rows,
      shape => {
        return Err(IrError::invalid(
          &dir,
          format!(
            "{} is {:?} of shape {shape:?}, not f32 rows of {channels}",
            source.display(),
            npy.dtype()
          ),
        ));
      }
    };

    drop(npy);

    let part = writer.meta.parts.len();
    let relative = layout::part_path(&writer.meta.name, part);
    let target = dir.join(&relative);

    if let Some(parent) = target.parent() {
      fs::create_dir_all(parent).map_err(|source| IrError::io(parent, source))?;
    }

    let bytes = fs::copy(source, &target).map_err(|error| IrError::io(&target, error))?;

    if let Some(entry) = entry
      && entry.bytes != bytes
    {
      // Best effort: a stray file in a staging directory is discarded with it, and the next adoption overwrites it.
      let _ = fs::remove_file(&target);

      return Err(IrError::invalid(
        &dir,
        format!("{} has {bytes} bytes, its entry says {}", source.display(), entry.bytes),
      ));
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

  /// Adds a span over rows `start..start + rows` of an adopted part; spans come in (part, row) order, never overlapping.
  ///
  /// Rows of a part no span covers are unreachable, so an adopted file may hold rows the adapter reassembled
  /// elsewhere.
  ///
  /// # Arguments
  ///
  /// * `stream` - a stream of this writer.
  /// * `part` - a part of `stream` from [`adopt_part`](Self::adopt_part).
  /// * `start` - the span's first row in the part.
  /// * `rows` - the span's length in rows; at least 1, and the span must end inside the part.
  /// * `start_ns` - the span's first sample in nanoseconds from the recording's start, or `None` when unknown.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown stream or part, the part [`append_span`](Self::append_span) writes, an empty
  /// span, or one that overlaps an earlier span or leaves the part.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
  /// # let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage)?;
  /// # let source = tempfile::tempdir()?;
  /// # the_store::NpyWriter::write_array(source.path(), "part.npy", &[3, 2], &[0.0_f32; 6])?;
  /// # let part = writer.adopt_part(eeg, &source.path().join("part.npy"), None)?;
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
    let dir = self.dir.clone();
    let writer = self.stream_mut(stream)?;
    let written = writer.open.as_ref().map(|(open, _)| *open);

    let Some(&size) = writer.meta.parts.get(part.0) else {
      return Err(IrError::invalid(
        &dir,
        format!("no part {} in stream {}", part.0, stream.0),
      ));
    };

    if written == Some(part.0) {
      return Err(IrError::invalid(
        &dir,
        "spans of the written part come from append_span",
      ));
    }

    if rows == 0 || !follows(writer.last, part.0, start) || start.checked_add(rows).is_none_or(|last| last > size) {
      return Err(IrError::invalid(
        &dir,
        format!(
          "span {start}+{rows} of part {} (of {size} rows) is empty, leaves the part, or does not follow the last \
           span in (part, row) order",
          part.0
        ),
      ));
    }

    Ok(push_span(writer, part.0, start, rows, start_ns))
  }

  /// The rows of a span already added, or `None` for an unknown stream or span.
  ///
  /// # Arguments
  ///
  /// * `stream` - a stream of this writer.
  /// * `span` - a span of `stream`, as [`append_span`](Self::append_span) or [`add_span`](Self::add_span) returned
  ///   it.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
  /// # let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage)?;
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

  /// Registers a text unit and returns its id, for an [`Event`]'s `text` or `word`.
  ///
  /// # Arguments
  ///
  /// * `level` - what kind of unit the text is; an event's `word` must be at [`Level::Word`].
  /// * `text` - the text as the source gives it; it is stored normalised.
  ///
  /// # Errors
  ///
  /// As [`TextTable::insert`].
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
  /// # let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage)?;
  /// let word = writer.text(Level::Word, " cat ")?;
  /// assert_eq!(word, ContentId::of(Level::Word, "cat"));
  /// assert!(writer.text(Level::Word, "\n").is_err(), "empty once normalised");
  /// # Ok(())
  /// # }
  /// ```
  pub fn text(&mut self, level: Level, text: &str) -> Result<ContentId, IrError> {
    self.texts.insert(level, text)
  }

  /// Adds an event and returns its row; every declared feature starts as NaN.
  ///
  /// # Arguments
  ///
  /// * `event` - the event; its parent must already be written, and its texts registered with
  ///   [`text`](Self::text).
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if the parent is not an earlier row or is of a kind that cannot enclose the event, the
  /// word is not a word-level text, or a text or word was not registered.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
  /// # let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage)?;
  /// let text = writer.text(Level::Sentence, "a cat")?;
  /// let sentence = writer.add_event(Event { text: Some(text), ..Event::new(EventKind::Sentence) })?;
  /// let word = writer.add_event(Event { parent: Some(sentence), word_index: Some(1), ..Event::new(EventKind::Word) })?;
  /// assert_eq!((sentence, word), (EventId(0), EventId(1)));
  /// let stray = Event { parent: Some(sentence), ..Event::new(EventKind::Fixation) };
  /// assert!(writer.add_event(stray).is_err(), "a fixation sits on a word, not a sentence");
  /// # Ok(())
  /// # }
  /// ```
  pub fn add_event(&mut self, event: Event) -> Result<EventId, IrError> {
    if let Some(parent) = event.parent
      && parent.0 >= self.events.len()
    {
      return Err(IrError::invalid(
        &self.dir,
        format!("parent event {} is not written yet", parent.0),
      ));
    }

    let parent = event
      .parent
      .and_then(|p| EventKind::from_code(self.events[p.0][event::KIND]));

    if !parent_fits(event.kind, parent) {
      return Err(IrError::invalid(
        &self.dir,
        format!("a {} event cannot sit under {parent:?}", event.kind.name()),
      ));
    }

    if let Some(word) = event.word
      && self.texts.get(word).is_some_and(|(level, _)| level != Level::Word)
    {
      return Err(IrError::invalid(
        &self.dir,
        format!("word {:016x} is not a word-level text", word.0),
      ));
    }

    for id in [event.text, event.word].into_iter().flatten() {
      if !self.texts.contains(id) {
        return Err(IrError::invalid(
          &self.dir,
          format!("text {:016x} is not registered", id.0),
        ));
      }
    }

    self.events.push([
      event.kind.code(),
      event.parent.map_or(NONE, |p| to_i64(p.0 as u64)),
      event.word_index.map_or(NONE, i64::from),
      i64::from(event.ordinal),
      event.timing.code(),
      event.role.code(),
    ]);

    self
      .event_texts
      .push([event.text.map_or(NO_TEXT, |t| t.0), event.word.map_or(NO_TEXT, |w| w.0)]);

    self.values.extend(std::iter::repeat_n(f32::NAN, self.features.len()));

    Ok(EventId(self.events.len() - 1))
  }

  /// Records that `event` covers `duration` samples of a span, starting `onset` samples into it.
  ///
  /// An event may have several extents, typically one per stream (its EEG and its gaze).
  ///
  /// # Arguments
  ///
  /// * `event` - an event already added.
  /// * `stream` - a stream of this writer.
  /// * `span` - a span of `stream`.
  /// * `onset` - the first covered sample, counted from the span's start.
  /// * `duration` - the samples covered; at least 1, and the extent must end inside the span.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown event, stream or span, an empty extent, or one that leaves its span.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
  /// # let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage)?;
  /// let span = writer.append_span(eeg, &[0.0; 2 * 4], None)?;
  /// let trial = writer.add_event(Event::new(EventKind::Trial))?;
  /// writer.add_extent(trial, eeg, span, 1, 3)?;
  /// assert!(writer.add_extent(trial, eeg, span, 2, 3).is_err(), "rows 2..5 leave a 4-row span");
  /// assert!(writer.add_extent(trial, eeg, span, 0, 0).is_err(), "empty");
  /// # Ok(())
  /// # }
  /// ```
  pub fn add_extent(
    &mut self,
    event: EventId,
    stream: StreamId,
    span: SpanId,
    onset: u64,
    duration: u64,
  ) -> Result<(), IrError> {
    if event.0 >= self.events.len() {
      return Err(IrError::invalid(&self.dir, format!("no event {}", event.0)));
    }

    let rows = self
      .span_rows(stream, span)
      .ok_or_else(|| IrError::invalid(&self.dir, format!("no span {} in stream {}", span.0, stream.0)))?;

    if duration == 0 || onset.checked_add(duration).is_none_or(|end| end > rows) {
      return Err(IrError::invalid(
        &self.dir,
        format!(
          "extent {onset}+{duration} of event {} leaves its {rows}-row span",
          event.0
        ),
      ));
    }

    self.extents.push([
      to_i64(event.0 as u64),
      to_i64(stream.0 as u64),
      to_i64(span.0 as u64),
      to_i64(onset),
      to_i64(duration),
    ]);

    Ok(())
  }

  /// Sets feature `feature` (an index into the declared features) of `event`; setting it again overwrites it.
  ///
  /// # Arguments
  ///
  /// * `event` - an event already added, of the kind the feature belongs to.
  /// * `feature` - the feature's index in the list given to [`create`](Self::create).
  /// * `value` - the value, in the feature's unit; NaN marks it absent.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown event or feature, or an event of another kind than the feature's.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let trt = FeatureSpec { name: "TRT".into(), event: EventKind::Word, unit: "ms".into(),
  /// #   description: "total reading time".into() };
  /// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![trt])?;
  /// let sentence = writer.add_event(Event::new(EventKind::Sentence))?;
  /// let word = writer.add_event(Event { parent: Some(sentence), ..Event::new(EventKind::Word) })?;
  /// writer.set_feature(word, 0, 240.0)?;
  /// assert!(writer.set_feature(sentence, 0, 1.0).is_err(), "TRT belongs to words");
  /// assert!(writer.set_feature(word, 1, 1.0).is_err(), "only one feature is declared");
  /// # Ok(())
  /// # }
  /// ```
  pub fn set_feature(&mut self, event: EventId, feature: usize, value: f32) -> Result<(), IrError> {
    let spec = self
      .features
      .get(feature)
      .ok_or_else(|| IrError::invalid(&self.dir, format!("no feature {feature}")))?;

    let row = self
      .events
      .get(event.0)
      .ok_or_else(|| IrError::invalid(&self.dir, format!("no event {}", event.0)))?;

    if row[event::KIND] != spec.event.code() {
      return Err(IrError::invalid(
        &self.dir,
        format!("feature {} belongs to {} events", spec.name, spec.event.name()),
      ));
    }

    self.values[event.0 * self.features.len() + feature] = value;

    Ok(())
  }

  /// Writes the tables and [`RECORDING_JSON`], returning the description and the entries of the files it hashed as
  /// it wrote them (adopted parts with a known entry included); the store hashes any other file.
  ///
  /// [`FEATURES`] is written only when features were declared.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for a stream without spans, [`IrError::Store`] or [`IrError::Io`] if a file cannot be
  /// written, and [`IrError::Json`] if the description cannot be serialised.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let mut writer = RecordingWriter::create(dir.path(), id.clone(), SignalForm::Continuous, provenance.clone(), vec![])?;
  /// # writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage.clone())?;
  /// assert!(writer.finish().is_err(), "a stream without spans");
  ///
  /// let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
  /// let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage)?;
  /// writer.append_span(eeg, &[0.0; 2 * 3], None)?;
  /// let (meta, entries) = writer.finish()?;
  /// assert_eq!((meta.streams[0].rows, meta.streams[0].spans), (3, 1));
  /// assert!(entries.iter().any(|entry| entry.path == the_ir::layout::EVENTS));
  /// assert!(dir.path().join(the_ir::layout::RECORDING_JSON).is_file());
  /// # Ok(())
  /// # }
  /// ```
  pub fn finish(self) -> Result<(RecordingMeta, Vec<FileEntry>), IrError> {
    let mut entries = self.adopted;
    let mut streams = Vec::new();

    for writer in self.streams {
      if writer.spans.is_empty() {
        return Err(IrError::invalid(
          &self.dir,
          format!("stream {} has no spans", writer.meta.name),
        ));
      }

      if let Some((_, npy)) = writer.open {
        entries.push(npy.finish()?);
      }

      entries.push(NpyWriter::write_array(
        &self.dir,
        &layout::spans_path(&writer.meta.name),
        &[writer.spans.len() as u64, span::WIDTH as u64],
        writer.spans.as_flattened(),
      )?);

      streams.push(writer.meta);
    }

    entries.push(NpyWriter::write_array(
      &self.dir,
      EVENTS,
      &[self.events.len() as u64, event::WIDTH as u64],
      self.events.as_flattened(),
    )?);

    entries.push(NpyWriter::write_array(
      &self.dir,
      EVENT_TEXTS,
      &[self.event_texts.len() as u64, event_text::WIDTH as u64],
      self.event_texts.as_flattened(),
    )?);

    entries.push(NpyWriter::write_array(
      &self.dir,
      EXTENTS,
      &[self.extents.len() as u64, extent::WIDTH as u64],
      self.extents.as_flattened(),
    )?);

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

    let path = self.dir.join(RECORDING_JSON);

    let mut text = serde_json::to_vec_pretty(&meta).map_err(|source| IrError::Json {
      path: path.clone(),
      source,
    })?;

    text.push(b'\n');
    fs::write(&path, text).map_err(|source| IrError::io(&path, source))?;

    Ok((meta, entries))
  }
}

impl RecordingCounts {
  /// The counts of an events table, an extents table of `extents` rows, and a text table.
  ///
  /// # Arguments
  ///
  /// * `events` - the events table; a kind code no [`EventKind`] has is counted as `unknown`.
  /// * `extents` - the number of extent rows.
  /// * `texts` - the recording's text units, counted by level.
  fn of(events: &[[i64; event::WIDTH]], extents: usize, texts: &TextTable) -> Self {
    // Counted by code into fixed slots (the last for unknown kinds), then named once per non-empty slot: the same
    // maps as counting by name, without a String and a string-keyed search per row.
    let mut by_kind = [0_u64; EventKind::ALL.len() + 1];

    for row in events {
      let slot = EventKind::from_code(row[event::KIND]).map_or(EventKind::ALL.len(), |kind| usize::from(kind as u8));
      by_kind[slot] += 1;
    }

    let mut by_level = [0_u64; Level::ALL.len()];

    for (_, level, _) in texts.iter() {
      by_level[usize::from(level.code())] += 1;
    }

    let names = EventKind::ALL.iter().map(|kind| kind.name()).chain(["unknown"]);

    Self {
      events: named(names.zip(by_kind)),
      extents: extents as u64,
      texts: named(Level::ALL.iter().map(|level| level.name()).zip(by_level)),
    }
  }
}

/// The non-zero counts of `counts`, keyed by name: the form [`RecordingCounts`] stores.
///
/// # Arguments
///
/// * `counts` - each name with its count; a name with count 0 is left out.
fn named<'a>(counts: impl Iterator<Item = (&'a str, u64)>) -> BTreeMap<String, u64> {
  counts
    .filter(|&(_, count)| count > 0)
    .map(|(name, count)| (name.to_owned(), count))
    .collect()
}

/// Whether `name` can name a stream: non-empty and made of `[a-z0-9_]`, so it is a safe folder name everywhere.
///
/// # Arguments
///
/// * `name` - a proposed or stored stream name.
fn is_safe_name(name: &str) -> bool {
  !name.is_empty()
    && name
      .chars()
      .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// Checks one stream's description as [`RecordingWriter::add_stream`] does.
///
/// # Arguments
///
/// * `dir` - the writer's or artifact's directory, named in the error.
/// * `name` - the stream's name, which must be `[a-z0-9_]+` because it names a folder.
/// * `taken` - whether an earlier stream of the recording already has `name`.
/// * `rate_hz` - the sampling rate, which must be finite and positive.
/// * `channels` - the montage's channel count, which must be at least one.
///
/// # Errors
///
/// [`IrError::Invalid`] at `dir` for a repeated or unsafe name, a rate that is not finite and positive, or no
/// channels, checked in that order.
fn check_stream(dir: &Path, name: &str, taken: bool, rate_hz: f64, channels: usize) -> Result<(), IrError> {
  if taken || !is_safe_name(name) {
    return Err(IrError::invalid(
      dir,
      format!("stream name {name:?} is repeated or not [a-z0-9_]+"),
    ));
  }

  if !(rate_hz.is_finite() && rate_hz > 0.0) {
    return Err(IrError::invalid(dir, format!("stream {name} has rate {rate_hz} Hz")));
  }

  if channels == 0 {
    return Err(IrError::invalid(dir, format!("stream {name} has no channels")));
  }

  Ok(())
}

/// Checks every stream of a description read from disk as the writer checked it when the stream was added.
///
/// # Arguments
///
/// * `dir` - the artifact directory, named in the error.
/// * `streams` - the streams of [`RECORDING_JSON`], in index order.
///
/// # Errors
///
/// [`IrError::Invalid`] at `dir` for the first stream [`check_stream`] refuses.
fn check_stream_descriptions(dir: &Path, streams: &[StreamMeta]) -> Result<(), IrError> {
  let mut names = BTreeSet::new();

  for stream in streams {
    let taken = !names.insert(stream.name.as_str());
    check_stream(dir, &stream.name, taken, stream.rate_hz, stream.montage.channels.len())?;
  }

  Ok(())
}

/// Checks that every feature column has a name and no two share one.
///
/// # Arguments
///
/// * `dir` - the writer's or artifact's directory, named in the error.
/// * `features` - the feature columns, in [`FEATURES`] column order.
///
/// # Errors
///
/// [`IrError::Invalid`] at `dir` for the first name that is empty or repeated.
fn check_features(dir: &Path, features: &[FeatureSpec]) -> Result<(), IrError> {
  let mut seen = BTreeSet::new();

  for feature in features {
    if feature.name.is_empty() || !seen.insert(feature.name.as_str()) {
      return Err(IrError::invalid(
        dir,
        format!("feature name {:?} is empty or repeated", feature.name),
      ));
    }
  }

  Ok(())
}

/// Which event kinds may enclose which: a word sits in a sentence, a fixation on a word, a word onset in a sentence
/// or alone, a trial alone or in a block of trials, and a sentence at the top.
///
/// # Arguments
///
/// * `kind` - the kind of the event being placed.
/// * `parent` - the kind of its parent, or `None` for an event without one.
fn parent_fits(kind: EventKind, parent: Option<EventKind>) -> bool {
  match kind {
    EventKind::Sentence => parent.is_none(),
    EventKind::Word | EventKind::WordOnset => matches!(parent, None | Some(EventKind::Sentence)),
    EventKind::Fixation => parent == Some(EventKind::Word),
    EventKind::Trial => matches!(parent, None | Some(EventKind::Trial)),
  }
}

/// Whether a span starting at `start` of `part` follows the last span in (part, row) order.
///
/// # Arguments
///
/// * `last` - the last span's part and end row (exclusive), or `None` before the stream's first span.
/// * `part` - the new span's part.
/// * `start` - the new span's first row in `part`.
fn follows(last: Option<(usize, u64)>, part: usize, start: u64) -> bool {
  last.is_none_or(|(last_part, end)| part > last_part || (part == last_part && start >= end))
}

/// Records a span of `rows` rows from row `start` of `part`, already checked, and returns its index.
///
/// # Arguments
///
/// * `writer` - the stream the span belongs to; its counts and last span are updated.
/// * `part` - the part holding the span.
/// * `start` - the span's first row in `part`.
/// * `rows` - the span's length, at least 1 and inside the part (the caller checked).
/// * `start_ns` - the span's first sample in nanoseconds from the recording's start, or `None` when unknown.
fn push_span(writer: &mut StreamWriter, part: usize, start: u64, rows: u64, start_ns: Option<i64>) -> SpanId {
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

// Row counts and indices of anything held in memory or on a 64-bit disk fit in i64.
/// `value` as an i64 table entry, saturating (unreachable in practice).
///
/// # Arguments
///
/// * `value` - a row count or index.
fn to_i64(value: u64) -> i64 {
  i64::try_from(value).unwrap_or(i64::MAX)
}

/// One stream of an opened recording: its description and its mapped tables.
#[derive(Debug)]
pub struct Stream {
  /// Its description.
  pub meta: StreamMeta,
  /// Its part files, mapped, in part order.
  parts: Vec<Npy>,
  /// Its spans table, mapped.
  spans: Npy,
}

/// A recording artifact, opened for reading: every table mapped, every invariant checked once.
///
/// Accessors return slices into the mapped files, so reading a span or an extent copies nothing.
///
/// # Examples
///
/// ```
/// # use the_ir::*;
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let dir = tempfile::tempdir()?;
/// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
/// #   position: None, orientation: None, status: ChannelStatus::Good };
/// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
/// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
/// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
/// #   run: None, aggregate: false };
/// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
/// #   omissions: vec![], notes: vec![] };
/// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
/// # let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage)?;
/// # let span = writer.append_span(eeg, &[0.0, 0.1, 1.0, 1.1, 2.0, 2.1], Some(0))?;
/// # let house = writer.text(Level::Label, "house")?;
/// # let trial = writer.add_event(Event { text: Some(house), ..Event::new(EventKind::Trial) })?;
/// # writer.add_extent(trial, eeg, span, 1, 2)?;
/// # writer.finish()?;
/// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
/// let recording = Recording::open(dir.path())?;
/// assert_eq!(recording.dir(), dir.path());
/// assert_eq!((recording.meta().id.subject.as_str(), recording.meta().counts.extents), ("S1", 1));
/// assert_eq!(recording.streams()[0].meta.name, "eeg");
/// assert_eq!(recording.events()?[0][layout::event::KIND], EventKind::Trial.code());
/// let house = ContentId::of(Level::Label, "house");
/// assert_eq!(recording.event_texts()?[0][layout::event_text::TEXT], house.0);
/// // Event 0, stream 0, span 0, from row 1, 2 rows.
/// assert_eq!(recording.extents()?, [[0, 0, 0, 1, 2]]);
/// assert_eq!(recording.features()?, None, "no features were declared");
/// assert_eq!(recording.texts().get(house), Some((Level::Label, "house")));
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Recording {
  /// The artifact directory.
  dir: PathBuf,
  /// The parsed [`RECORDING_JSON`].
  meta: RecordingMeta,
  /// The streams, in index order.
  streams: Vec<Stream>,
  /// The events table.
  events: Npy,
  /// The event texts table.
  event_texts: Npy,
  /// The extents table.
  extents: Npy,
  /// The features table, when features are declared.
  features: Option<Npy>,
  /// Every text the events name.
  texts: TextTable,
}

impl Recording {
  /// Opens the recording in `dir` and checks it as the writer checked what it wrote.
  ///
  /// The checks: stream names, rates and channel counts and feature names as [`RecordingWriter::add_stream`] and
  /// [`RecordingWriter::create`] refuse them; part shapes; spans that tile their parts in (part, row) order and
  /// agree with the stream's counts; event codes, parents and texts; extents inside their spans; one feature row
  /// per event; texts whose ids match them, in id order; and description counts equal to the tables'.
  ///
  /// # Arguments
  ///
  /// * `dir` - the recording artifact's directory, holding [`RECORDING_JSON`].
  ///
  /// # Errors
  ///
  /// [`IrError::Io`] or [`IrError::Json`] if [`RECORDING_JSON`] cannot be read, [`IrError::Version`] if it was
  /// written by another IR version, [`IrError::Store`] if a table cannot be mapped, and [`IrError::Invalid`] for the
  /// first check above that fails.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
  /// # let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage)?;
  /// # let span = writer.append_span(eeg, &[0.0, 0.1, 1.0, 1.1, 2.0, 2.1], Some(0))?;
  /// # let house = writer.text(Level::Label, "house")?;
  /// # let trial = writer.add_event(Event { text: Some(house), ..Event::new(EventKind::Trial) })?;
  /// # writer.add_extent(trial, eeg, span, 1, 2)?;
  /// # writer.finish()?;
  /// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
  /// let recording = Recording::open(dir.path())?;
  /// assert_eq!(recording.meta().counts.events["trial"], 1);
  ///
  /// // A directory without a recording is refused.
  /// let empty = tempfile::tempdir()?;
  /// assert!(matches!(Recording::open(empty.path()), Err(IrError::Io { .. })));
  /// # Ok(())
  /// # }
  /// ```
  pub fn open(dir: impl AsRef<Path>) -> Result<Self, IrError> {
    let dir = dir.as_ref();
    let path = dir.join(RECORDING_JSON);
    let text = fs::read(&path).map_err(|source| IrError::io(&path, source))?;
    let meta: RecordingMeta = serde_json::from_slice(&text).map_err(|source| IrError::Json { path, source })?;

    if meta.ir_version != IR_VERSION {
      return Err(IrError::Version {
        at: dir.to_path_buf(),
        found: meta.ir_version,
        expected: IR_VERSION,
      });
    }

    // Names become paths, so they are checked before any file is opened: `../x` must not reach outside `dir`.
    // Rates, channels and feature names are checked with them, exactly as the writer checked them.
    check_stream_descriptions(dir, &meta.streams)?;
    check_features(dir, &meta.features)?;

    let open = |relative: &str| Npy::open(dir.join(relative)).map_err(IrError::from);
    let mut streams = Vec::with_capacity(meta.streams.len());

    for stream in &meta.streams {
      streams.push(Stream {
        meta: stream.clone(),
        parts: (0..stream.parts.len())
          .map(|part| open(&layout::part_path(&stream.name, part)))
          .collect::<Result<_, _>>()?,
        spans: open(&layout::spans_path(&stream.name))?,
      });
    }

    let features = if meta.features.is_empty() {
      None
    } else {
      Some(open(FEATURES)?)
    };

    let recording = Self {
      dir: dir.to_path_buf(),
      streams,
      events: open(EVENTS)?,
      event_texts: open(EVENT_TEXTS)?,
      extents: open(EXTENTS)?,
      features,
      texts: TextTable::read(dir)?,
      meta,
    };

    recording.check()?;

    Ok(recording)
  }

  /// Checks every invariant [`open`](Self::open) promises.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for the first broken invariant.
  fn check(&self) -> Result<(), IrError> {
    self.check_streams()?;
    self.check_events()?;

    self.check_extents_and_counts()
  }

  /// Parts have their declared shape; spans tile them in (part, row) order and agree with the stream's counts.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for a part of the wrong dtype or shape, a span that is empty, starts before its part or
  /// ends after it, or does not follow the previous span, or spans whose number or rows disagree with the
  /// description; [`IrError::Store`] if a spans table is not i64.
  fn check_streams(&self) -> Result<(), IrError> {
    let invalid = |reason: String| IrError::invalid(&self.dir, reason);

    for (index, stream) in self.streams.iter().enumerate() {
      let name = &stream.meta.name;
      let channels = stream.meta.montage.channels.len() as u64;

      for (part, (npy, &rows)) in stream.parts.iter().zip(&stream.meta.parts).enumerate() {
        if npy.dtype() != Dtype::F32 || npy.shape() != [rows, channels] {
          return Err(invalid(format!(
            "stream {name} part {part} is {:?} {:?}, expected f32 ({rows}, {channels})",
            npy.dtype(),
            npy.shape()
          )));
        }
      }

      // Checked arithmetic throughout: a tampered table must be refused, not overflow.
      let (mut part, mut end, mut covered) = (0_i64, 0_i64, Some(0_i64));
      let spans = self.spans(index)?;

      for row in spans {
        let [p, start, rows, _] = *row;

        let size = usize::try_from(p)
          .ok()
          .and_then(|p| stream.meta.parts.get(p))
          .and_then(|&size| i64::try_from(size).ok());

        let stop = start.checked_add(rows);
        let ordered = p > part || (p == part && start >= end);

        let (Some(size), Some(stop)) = (size, stop) else {
          return Err(invalid(format!("stream {name} has a span {row:?} out of bounds")));
        };

        if rows <= 0 || start < 0 || stop > size || !ordered {
          return Err(invalid(format!(
            "stream {name} has a span {row:?} out of order or out of bounds"
          )));
        }

        (part, end) = (p, stop);
        covered = covered.and_then(|covered| covered.checked_add(rows));
      }

      if covered.and_then(|covered| u64::try_from(covered).ok()) != Some(stream.meta.rows)
        || spans.len() as u64 != stream.meta.spans
      {
        return Err(invalid(format!("stream {name}'s spans disagree with its counts")));
      }
    }

    Ok(())
  }

  /// Every event has known codes, an earlier parent of a kind that may enclose it, and texts the recording holds.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for event and event-text tables of different lengths, an unknown timing, role or kind
  /// code, a parent that is not an earlier row or cannot enclose the event, a word that is not word-level, or a text
  /// the recording lacks; [`IrError::Store`] if a table has the wrong dtype.
  fn check_events(&self) -> Result<(), IrError> {
    let invalid = |reason: String| IrError::invalid(&self.dir, reason);
    let events = self.events()?;
    let texts = self.event_texts()?;

    if texts.len() != events.len() {
      return Err(invalid(format!(
        "{} events but {} event text rows",
        events.len(),
        texts.len()
      )));
    }

    for (row, (event, ids)) in events.iter().zip(texts).enumerate() {
      if Timing::from_code(event[event::TIMING]).is_none() || Role::from_code(event[event::ROLE]).is_none() {
        return Err(invalid(format!(
          "event {row} has timing {} or role {}",
          event[event::TIMING],
          event[event::ROLE]
        )));
      }

      if EventKind::from_code(event[event::KIND]).is_none() {
        return Err(invalid(format!("event {row} has kind {}", event[event::KIND])));
      }

      let parent = event[event::PARENT];

      if parent != NONE && !(0..to_i64(row as u64)).contains(&parent) {
        return Err(invalid(format!("event {row} has parent {parent}, not an earlier row")));
      }

      let kind = EventKind::from_code(event[event::KIND]);

      let enclosing = usize::try_from(parent)
        .ok()
        .and_then(|p| EventKind::from_code(events[p][event::KIND]));

      if let Some(kind) = kind
        && !parent_fits(kind, enclosing)
      {
        return Err(invalid(format!(
          "event {row}: a {} cannot sit under {enclosing:?}",
          kind.name()
        )));
      }

      if ids[event_text::WORD] != NO_TEXT
        && self
          .texts
          .get(ContentId(ids[event_text::WORD]))
          .is_some_and(|(level, _)| level != Level::Word)
      {
        return Err(invalid(format!(
          "event {row} names a word that is not a word-level text"
        )));
      }

      for &id in ids {
        if id != NO_TEXT && !self.texts.contains(ContentId(id)) {
          return Err(invalid(format!(
            "event {row} names text {id:016x}, which the recording lacks"
          )));
        }
      }
    }

    Ok(())
  }

  /// Every extent lies in its span; features have one row per event; the description's counts are the tables'.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an extent that names no event or stream or span or leaves its span, a features table
  /// that is not `events x features`, or counts in [`RECORDING_JSON`] that differ from the tables';
  /// [`IrError::Store`] if a table has the wrong dtype.
  fn check_extents_and_counts(&self) -> Result<(), IrError> {
    let invalid = |reason: String| IrError::invalid(&self.dir, reason);
    let events = self.events()?;

    // Viewed once per stream rather than once per extent row; check_streams has already viewed each, so none fails.
    let spans = (0..self.streams.len())
      .map(|stream| self.spans(stream))
      .collect::<Result<Vec<_>, _>>()?;

    for row in self.extents()? {
      let [event, stream, span, onset, duration] = *row;

      let span_rows = usize::try_from(stream)
        .ok()
        .and_then(|stream| spans.get(stream))
        .and_then(|spans| usize::try_from(span).ok().and_then(|span| spans.get(span)))
        .map(|row| row[span::ROWS]);

      let fits = span_rows.is_some_and(|rows| fits_in(onset, duration, rows));

      if !(0..to_i64(events.len() as u64)).contains(&event) || !fits {
        return Err(invalid(format!("extent {row:?} names no event or leaves its span")));
      }
    }

    if let Some(features) = &self.features
      && features.shape() != [events.len() as u64, self.meta.features.len() as u64]
    {
      return Err(invalid(format!("features have shape {:?}", features.shape())));
    }

    // The description's counts are what the tables hold, so a summary read from recording.json alone is true.
    let counted = RecordingCounts::of(events, self.extents()?.len(), &self.texts);

    if counted != self.meta.counts {
      return Err(invalid(format!(
        "recording.json counts {:?}, the tables {counted:?}",
        self.meta.counts
      )));
    }

    Ok(())
  }

  /// The recording's artifact directory.
  ///
  /// # Examples
  ///
  /// See the [`Recording`] example.
  #[must_use]
  pub fn dir(&self) -> &Path {
    &self.dir
  }

  /// The recording's description.
  ///
  /// # Examples
  ///
  /// See the [`Recording`] example.
  #[must_use]
  pub fn meta(&self) -> &RecordingMeta {
    &self.meta
  }

  /// The streams, in index order.
  ///
  /// # Examples
  ///
  /// See the [`Recording`] example.
  #[must_use]
  pub fn streams(&self) -> &[Stream] {
    &self.streams
  }

  /// The index of the stream called `name`, or `None` when the recording has none.
  ///
  /// # Arguments
  ///
  /// * `name` - the stream's name, as [`StreamMeta::name`] stores it (`eeg`, `gaze`).
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
  /// # let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage)?;
  /// # let span = writer.append_span(eeg, &[0.0, 0.1, 1.0, 1.1, 2.0, 2.1], Some(0))?;
  /// # let house = writer.text(Level::Label, "house")?;
  /// # let trial = writer.add_event(Event { text: Some(house), ..Event::new(EventKind::Trial) })?;
  /// # writer.add_extent(trial, eeg, span, 1, 2)?;
  /// # writer.finish()?;
  /// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
  /// let recording = Recording::open(dir.path())?;
  /// assert_eq!((recording.stream_index("eeg"), recording.stream_index("gaze")), (Some(0), None));
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn stream_index(&self, name: &str) -> Option<usize> {
    self.streams.iter().position(|s| s.meta.name == name)
  }

  /// One part of a stream's samples, `rows x channels` time-major, without a copy; it may hold rows no span covers.
  ///
  /// # Arguments
  ///
  /// * `stream` - the stream's index.
  /// * `part` - the part's index in the stream.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown stream or part, and [`IrError::Store`] if the samples are not f32.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
  /// # let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage)?;
  /// # let span = writer.append_span(eeg, &[0.0, 0.1, 1.0, 1.1, 2.0, 2.1], Some(0))?;
  /// # let house = writer.text(Level::Label, "house")?;
  /// # let trial = writer.add_event(Event { text: Some(house), ..Event::new(EventKind::Trial) })?;
  /// # writer.add_extent(trial, eeg, span, 1, 2)?;
  /// # writer.finish()?;
  /// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
  /// let recording = Recording::open(dir.path())?;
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

  /// A stream's spans table, columns in [`span`], sorted by part and start.
  ///
  /// # Arguments
  ///
  /// * `stream` - the stream's index.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown stream or a table of the wrong shape.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
  /// # let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage)?;
  /// # let span = writer.append_span(eeg, &[0.0, 0.1, 1.0, 1.1, 2.0, 2.1], Some(0))?;
  /// # let house = writer.text(Level::Label, "house")?;
  /// # let trial = writer.add_event(Event { text: Some(house), ..Event::new(EventKind::Trial) })?;
  /// # writer.add_extent(trial, eeg, span, 1, 2)?;
  /// # writer.finish()?;
  /// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
  /// let recording = Recording::open(dir.path())?;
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

  /// The samples of one span, `rows x channels` time-major, without a copy.
  ///
  /// # Arguments
  ///
  /// * `stream` - the stream's index.
  /// * `span` - the span's index in the stream.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown stream or span, and [`IrError::Store`] if the samples are not f32.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
  /// # let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage)?;
  /// # let span = writer.append_span(eeg, &[0.0, 0.1, 1.0, 1.1, 2.0, 2.1], Some(0))?;
  /// # let house = writer.text(Level::Label, "house")?;
  /// # let trial = writer.add_event(Event { text: Some(house), ..Event::new(EventKind::Trial) })?;
  /// # writer.add_extent(trial, eeg, span, 1, 2)?;
  /// # writer.finish()?;
  /// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
  /// let recording = Recording::open(dir.path())?;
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

  /// The events table, columns in [`event`], parents before children.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if the table has the wrong shape.
  ///
  /// # Examples
  ///
  /// See the [`Recording`] example.
  pub fn events(&self) -> Result<&[[i64; event::WIDTH]], IrError> {
    typed(&self.dir, EVENTS, &self.events)
  }

  /// The event texts table, columns in [`event_text`], row for row with [`events`](Self::events).
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if the table has the wrong shape.
  ///
  /// # Examples
  ///
  /// See the [`Recording`] example.
  pub fn event_texts(&self) -> Result<&[[u64; event_text::WIDTH]], IrError> {
    typed(&self.dir, EVENT_TEXTS, &self.event_texts)
  }

  /// The extents table, columns in [`extent`].
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if the table has the wrong shape.
  ///
  /// # Examples
  ///
  /// See the [`Recording`] example.
  pub fn extents(&self) -> Result<&[[i64; extent::WIDTH]], IrError> {
    typed(&self.dir, EXTENTS, &self.extents)
  }

  /// Feature values, `events x features` row-major, or `None` when the recording declares none.
  ///
  /// # Errors
  ///
  /// [`IrError::Store`] if the table is not f32.
  ///
  /// # Examples
  ///
  /// See the [`Recording`] example.
  pub fn features(&self) -> Result<Option<&[f32]>, IrError> {
    self
      .features
      .as_ref()
      .map(|npy| npy.as_slice().map_err(IrError::from))
      .transpose()
  }

  /// Every text the recording's events name.
  ///
  /// # Examples
  ///
  /// See the [`Recording`] example.
  #[must_use]
  pub fn texts(&self) -> &TextTable {
    &self.texts
  }

  /// The samples an extent covers, `duration x channels` time-major, without a copy.
  ///
  /// # Arguments
  ///
  /// * `extent` - an extent row, usually from [`extents`](Self::extents); one built by hand is checked the same way.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if the extent does not name a span of a stream or leaves its span (an empty or negative
  /// range, or one past the span's end), and [`IrError::Store`] if the samples are not f32.
  ///
  /// # Examples
  ///
  /// ```
  /// # use the_ir::*;
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let dir = tempfile::tempdir()?;
  /// # let channel = |name: &str| Channel { name: name.into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt,
  /// #   position: None, orientation: None, status: ChannelStatus::Good };
  /// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
  /// #   reference: None, channels: vec![channel("Cz"), channel("Pz")] };
  /// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
  /// #   run: None, aggregate: false };
  /// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
  /// #   omissions: vec![], notes: vec![] };
  /// # let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
  /// # let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", montage)?;
  /// # let span = writer.append_span(eeg, &[0.0, 0.1, 1.0, 1.1, 2.0, 2.1], Some(0))?;
  /// # let house = writer.text(Level::Label, "house")?;
  /// # let trial = writer.add_event(Event { text: Some(house), ..Event::new(EventKind::Trial) })?;
  /// # writer.add_extent(trial, eeg, span, 1, 2)?;
  /// # writer.finish()?;
  /// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
  /// let recording = Recording::open(dir.path())?;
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
  /// # Arguments
  ///
  /// * `stream` - the stream's index.
  /// * `span` - the span's row of the stream's spans table: part, start row, rows, start time.
  /// * `onset` - the first row, counted from the span's start.
  /// * `rows` - the number of rows.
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

/// Whether `duration` rows from `onset` lie inside a span of `rows` rows: a non-empty range that neither starts
/// before the span nor ends after it, without overflowing.
///
/// # Arguments
///
/// * `onset` - the first row, counted from the span's start.
/// * `duration` - the number of rows.
/// * `rows` - the span's length in rows.
fn fits_in(onset: i64, duration: i64, rows: i64) -> bool {
  onset >= 0 && duration > 0 && onset.checked_add(duration).is_some_and(|end| end <= rows)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_event_tree_allows_exactly_its_documented_nestings() {
    use EventKind::{Fixation, Sentence, Trial, Word, WordOnset};

    let allowed = [
      (Sentence, None),
      (Word, None),
      (Word, Some(Sentence)),
      (WordOnset, None),
      (WordOnset, Some(Sentence)),
      (Fixation, Some(Word)),
      (Trial, None),
      (Trial, Some(Trial)),
    ];

    for kind in EventKind::ALL {
      for parent in std::iter::once(None).chain(EventKind::ALL.map(Some)) {
        assert_eq!(
          parent_fits(kind, parent),
          allowed.contains(&(kind, parent)),
          "{kind:?} under {parent:?}"
        );
      }
    }
  }

  #[test]
  fn counts_by_slot_equal_counting_by_name_row_by_row() -> Result<(), IrError> {
    let mut texts = TextTable::new();

    for (level, text) in [
      (Level::Sentence, "One two."),
      (Level::Sentence, "Three."),
      (Level::Word, "One"),
      (Level::Phoneme, "w"),
      (Level::Passage, "A story."),
    ] {
      texts.insert(level, text)?;
    }

    let mut events: Vec<[i64; event::WIDTH]> = [0, 1, 1, 2, 2, 2, 3, 4, 4, -1, 5, 99, i64::MIN, 0]
      .into_iter()
      .map(|kind| [kind, NONE, NONE, 0, 0, 0])
      .collect();

    // The definition the slots replace: one String per row, counted in a string-keyed map.
    let reference = |events: &[[i64; event::WIDTH]], extents: usize, texts: &TextTable| {
      let mut counts = RecordingCounts {
        extents: extents as u64,
        ..RecordingCounts::default()
      };

      for row in events {
        let name = EventKind::from_code(row[event::KIND]).map_or("unknown", EventKind::name);
        *counts.events.entry(name.to_owned()).or_default() += 1;
      }

      for (_, level, _) in texts.iter() {
        *counts.texts.entry(level.name().to_owned()).or_default() += 1;
      }

      counts
    };

    for extents in [0, 7] {
      let counted = RecordingCounts::of(&events, extents, &texts);
      assert_eq!(counted, reference(&events, extents, &texts));
      assert_eq!(counted.events["unknown"], 4);

      assert_eq!(
        serde_json::to_string(&counted).ok(),
        serde_json::to_string(&reference(&events, extents, &texts)).ok()
      );
    }

    events.retain(|row| row[event::KIND] == 2);

    let only = RecordingCounts::of(&events, 0, &TextTable::new());
    assert_eq!(only, reference(&events, 0, &TextTable::new()));

    assert_eq!(
      only.events.keys().collect::<Vec<_>>(),
      ["fixation"],
      "empty kinds are absent"
    );

    assert!(only.texts.is_empty());

    Ok(())
  }

  #[test]
  fn a_span_follows_only_at_or_after_the_last_end() {
    assert!(follows(None, 0, 0));
    assert!(follows(Some((0, 4)), 0, 4), "back to back");
    assert!(!follows(Some((0, 4)), 0, 3), "overlapping");
    assert!(follows(Some((0, 4)), 1, 0), "a later part starts anywhere");
    assert!(!follows(Some((1, 0)), 0, 9), "an earlier part never follows");
  }

  #[test]
  fn an_extent_fits_only_inside_its_span() {
    assert!(fits_in(0, 4, 4));
    assert!(fits_in(3, 1, 4));
    assert!(!fits_in(3, 2, 4));
    assert!(!fits_in(-1, 1, 4));
    assert!(!fits_in(0, 0, 4));
    assert!(!fits_in(i64::MAX, i64::MAX, i64::MAX), "overflow is no fit");
  }

  #[test]
  fn stream_names_are_lowercase_ascii_digits_and_underscores() {
    for name in ["eeg", "meg_2", "_", "0"] {
      assert!(is_safe_name(name), "{name:?}");
    }

    for name in ["", "EEG", "e-g", "e/g", "..", "é"] {
      assert!(!is_safe_name(name), "{name:?}");
    }
  }

  #[test]
  fn finishing_where_the_directory_became_a_file_reports_the_failure() -> Result<(), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let dir = root.path().join("gone");
    fs::create_dir(&dir)?;

    let id = RecordingId {
      dataset: "d".to_owned(),
      subject: "s".to_owned(),
      session: None,
      task: "t".to_owned(),
      run: None,
      aggregate: false,
    };

    let provenance = Provenance {
      adapter: "a".to_owned(),
      adapter_version: 1,
      source: "s".to_owned(),
      omissions: vec![],
      notes: vec![],
    };

    let writer = RecordingWriter::create(&dir, id, SignalForm::Continuous, provenance, vec![])?;
    // Writers create missing folders, so put a file where the directory was.
    fs::remove_dir(&dir)?;
    fs::write(&dir, b"")?;

    assert!(matches!(writer.finish(), Err(IrError::Store(_) | IrError::Io { .. })));

    Ok(())
  }
}
