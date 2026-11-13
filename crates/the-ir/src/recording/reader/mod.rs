//! An opened recording: its description and every table, mapped once and checked once.

mod check;
mod samples;
mod tables;

use std::path::{Path, PathBuf};

use the_store::Npy;

use super::meta::{RecordingMeta, StreamMeta};
use crate::error::IrError;
use crate::layout::{self, EVENT_TEXTS, EVENTS, EXTENTS, FEATURES};
use crate::text::TextTable;

/// One stream of an opened recording: its description and its mapped tables.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
/// let recording = the_ir::testing::one_trial(dir.path())?;
/// let eeg = &recording.streams()[0];
/// assert_eq!((eeg.meta.name.as_str(), eeg.meta.montage.channels.len()), ("eeg", 2));
/// # Ok(())
/// # }
/// ```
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
/// Accessors return slices into the mapped files, so reading a span, an extent or a text copies nothing.
///
/// # Examples
///
/// ```
/// use the_ir::{ContentId, EventKind, Level, layout};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
/// let recording = the_ir::testing::one_trial(dir.path())?;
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
  /// The parsed [`RECORDING_JSON`](crate::layout::RECORDING_JSON).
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
  /// Every text the events name, read in place from its two mapped files.
  texts: TextTable,
}

impl Recording {
  /// Opens the recording in `dir` and checks it as the writer checked what it wrote.
  ///
  /// What is checked:
  ///
  /// - stream names, rates and channel counts, and feature names, as
  ///   [`RecordingWriter::add_stream`](crate::RecordingWriter::add_stream) and
  ///   [`RecordingWriter::create`](crate::RecordingWriter::create) refuse them;
  /// - parts: each is f32 of its declared shape;
  /// - spans: they tile their parts in (part, row) order, start at no negative time, and agree with the stream's
  ///   counts;
  /// - events: their codes, parents, texts, word indices and ordinals;
  /// - extents: each lies inside its span;
  /// - features: one f32 row per event;
  /// - texts: in id order, each under the id its level and text hash to;
  /// - the description's counts: equal to the tables'.
  ///
  /// Nothing is copied: every table, the texts included, stays mapped. A recording with many events or texts is
  /// checked on every core, and the error is the one a single thread would report.
  ///
  /// Call it from a thread-pool worker only while holding no lock. A worker that waits for the check may be handed
  /// other work of the same pool, and that work would wait on the lock for ever.
  ///
  /// # Errors
  ///
  /// [`IrError::Io`] or [`IrError::Json`] if [`RECORDING_JSON`](crate::layout::RECORDING_JSON) cannot be read,
  /// [`IrError::Version`] if it was written by another IR version, [`IrError::Store`] if a table cannot be mapped,
  /// and [`IrError::Invalid`] for the first check above that fails.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{IrError, Recording};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
  /// the_ir::testing::one_trial(dir.path())?;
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
    let recording = Self::map(dir, RecordingMeta::read(dir)?)?;

    recording.check()?;

    Ok(recording)
  }

  /// Maps every table `meta` names in `dir`, and reads the texts (which checks them).
  ///
  /// `meta` must come from [`RecordingMeta::read`], which checked the names that become paths here.
  ///
  /// # Errors
  ///
  /// [`IrError::Store`] if a table cannot be mapped, and as [`TextTable::read`] for the texts.
  fn map(dir: &Path, meta: RecordingMeta) -> Result<Self, IrError> {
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

    Ok(Self {
      dir: dir.to_path_buf(),
      streams,
      events: open(EVENTS)?,
      event_texts: open(EVENT_TEXTS)?,
      extents: open(EXTENTS)?,
      features,
      texts: TextTable::read(dir)?,
      meta,
    })
  }

  /// The recording's artifact directory.
  ///
  /// See the [`Recording`] example.
  #[must_use]
  pub fn dir(&self) -> &Path {
    &self.dir
  }

  /// The recording's description.
  ///
  /// See the [`Recording`] example.
  #[must_use]
  pub fn meta(&self) -> &RecordingMeta {
    &self.meta
  }

  /// The streams, in index order: an extent's stream column indexes this list.
  ///
  /// See the [`Recording`] example.
  #[must_use]
  pub fn streams(&self) -> &[Stream] {
    &self.streams
  }

  /// The index of the stream called `name` (`eeg`, `gaze`), or `None` when the recording has none.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// // One 2-channel EEG span of 3 rows, and one trial labelled "house" over its rows 1..3.
  /// let recording = the_ir::testing::one_trial(dir.path())?;
  /// assert_eq!((recording.stream_index("eeg"), recording.stream_index("gaze")), (Some(0), None));
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn stream_index(&self, name: &str) -> Option<usize> {
    self.streams.iter().position(|s| s.meta.name == name)
  }
}
