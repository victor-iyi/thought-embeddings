//! [`RecordingEpochs`]: one recording's epochs read from the dataset's tables. It gives each epoch's segments,
//! a segment's samples as a slice of the mapped part, and a feature's value for each epoch.

use std::ops::Range;
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;
use the_ir::layout::event;
use the_ir::{EventKind, IrError, Recording};
use the_store::Key;

use super::spec::EpochReport;
use super::tables::Tables;
use super::{epoch, recording, segment};
use crate::error::ViewError;
use crate::lineage::{ancestor, root};
use crate::table::{at, code};

/// One recording's epochs: its rows of the dataset's tables and the recording, open for its samples.
///
/// An epoch is numbered here within its recording, from 0. The artifact's tables hold every recording of the
/// dataset, so the same epoch has another number there: [`row`](Self::row) gives it, and
/// [`segment_rows`](Self::segment_rows) its segments' rows, for a table that is indexed by them (the masks' NaN
/// tables, or the tables read from another language).
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_view::{Epoch, View, segment, testing};
///
/// let root = the_view::testing::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// testing::reading(&store, "reading")?;
///
/// let view = View::open(&store, "reading")?;
/// let epochs = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;
/// let second = epochs.recording(1).ok_or("two recordings")?;
///
/// // Each epoch's samples, segment by segment, straight from the memory-mapped part.
/// for epoch in 0..second.len() {
///   for row in second.segments_of(epoch) {
///     let samples = second.samples(row)?;
///     assert_eq!(samples.len(), usize::try_from(row[segment::ROWS])? * second.channels());
///   }
/// }
///
/// // The second recording's epochs follow the first's in the dataset's tables.
/// assert_eq!((second.position(), second.row(0)), (1, epochs.recording(0).ok_or("the first")?.len()));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct RecordingEpochs<'a> {
  /// The recording.
  recording: &'a Recording,
  /// The stream's index in the recording.
  stream: usize,
  /// The stream's channel count.
  channels: usize,
  /// The key of the epochs artifact the rows are read from.
  artifact: Key,
  /// The recording's position in the dataset index.
  position: usize,
  /// This recording's first row in the dataset's epochs table.
  first_row: usize,
  /// This recording's epoch rows.
  epochs: &'a [[i64; epoch::WIDTH]],
  /// The dataset's whole segments table (epoch rows index it).
  segments: &'a [[i64; segment::WIDTH]],
  /// The dataset's flagged segment rows, sorted.
  outside: &'a [i64],
  /// What building them saw.
  report: &'a EpochReport,
  /// Where this recording's per-epoch word counts are kept once computed.
  words: &'a OnceLock<Arc<[u32]>>,
}

impl<'a> RecordingEpochs<'a> {
  /// One recording's epochs from the dataset's tables.
  pub(crate) fn new(recording: &'a Recording, stream: usize, tables: &'a Tables, position: usize) -> Self {
    let (epochs, report) = tables.of(position);

    Self {
      recording,
      stream,
      channels: recording.streams()[stream].meta.montage.channels.len(),
      artifact: tables.key(),
      position,
      first_row: at(tables.ranges()[position][recording::FIRST]),
      epochs,
      segments: tables.segments(),
      outside: tables.outside(),
      report,
      words: tables.words(position),
    }
  }

  /// The key of the epochs artifact these rows are read from.
  pub(crate) fn artifact(&self) -> Key {
    self.artifact
  }

  /// The recording's position in the dataset index.
  ///
  /// It is what the `recording` column of the epochs, units and split tables holds. When the view is narrowed, it is
  /// not the recording's place among the selected ones.
  #[must_use]
  pub fn position(&self) -> usize {
    self.position
  }

  /// The row of this recording's epoch `epoch` in the dataset's epochs table.
  ///
  /// It is what [`Masks::nan`](crate::Masks::nan) and [`Masks::nan_runs`](crate::Masks::nan_runs) are indexed by.
  /// `epoch` is not checked: one past [`len`](Self::len) gives a row of the next recording, or past the table.
  #[must_use]
  pub fn row(&self, epoch: usize) -> usize {
    self.first_row + epoch
  }

  /// The rows of this recording's epoch `epoch` in the dataset's segments table, in order.
  ///
  /// # Panics
  ///
  /// If `epoch` is out of range.
  #[must_use]
  pub fn segment_rows(&self, epoch: usize) -> Range<usize> {
    let row = self.epochs[epoch];
    let first = at(row[epoch::FIRST]);

    first..first + at(row[epoch::COUNT])
  }

  /// Whether segment `segment` of this recording's epoch `epoch` is flagged: its anchor has an extent outside its
  /// ancestors'.
  ///
  /// `segment` counts within the epoch, from 0. The answer is only ever true under [`Containment::Keep`], and false
  /// for a segment or an epoch that does not exist.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Containment, Epoch, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::reading(&store, "reading")?;
  ///
  /// // One fixation's EEG lies in the previous sentence's buffer: kept, it is flagged.
  /// let view = View::open(&store, "reading")?;
  /// let kept = view.epochs(&Epoch::new(EventKind::Fixation, "eeg").containment(Containment::Keep))?;
  /// let recording = kept.recording(0).ok_or("a recording")?;
  /// let flagged = (0..recording.len()).filter(|&epoch| recording.is_outside(epoch, 0)).count();
  /// assert_eq!(flagged, 1);
  /// # Ok(())
  /// # }
  /// ```
  ///
  /// [`Containment::Keep`]: super::Containment::Keep
  #[must_use]
  pub fn is_outside(&self, epoch: usize, segment: usize) -> bool {
    self.epochs.get(epoch).is_some_and(|row| {
      segment < at(row[epoch::COUNT]) && self.outside.binary_search(&(row[epoch::FIRST] + code(segment))).is_ok()
    })
  }

  /// The recording the epochs index.
  #[must_use]
  pub fn recording(&self) -> &'a Recording {
    self.recording
  }

  /// The stream's channel count: each sample row holds this many values.
  #[must_use]
  pub fn channels(&self) -> usize {
    self.channels
  }

  /// What building these epochs saw, kept and refused.
  #[must_use]
  pub fn report(&self) -> &'a EpochReport {
    self.report
  }

  /// This recording's epoch rows (see [`epoch`]).
  #[must_use]
  pub fn epochs(&self) -> &'a [[i64; epoch::WIDTH]] {
    self.epochs
  }

  /// This recording's segment rows, in epoch order (see [`segment`]).
  #[must_use]
  pub fn segments(&self) -> &'a [[i64; segment::WIDTH]] {
    let (Some(first), Some(last)) = (self.epochs.first(), self.epochs.last()) else {
      return &[];
    };

    &self.segments[at(first[epoch::FIRST])..at(last[epoch::FIRST]) + at(last[epoch::COUNT])]
  }

  /// The number of epochs.
  #[must_use]
  pub fn len(&self) -> usize {
    self.epochs.len()
  }

  /// Whether there are no epochs.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.epochs.is_empty()
  }

  /// The segments of this recording's epoch `epoch`, in order.
  ///
  /// # Panics
  ///
  /// If `epoch` is out of range.
  #[must_use]
  pub fn segments_of(&self, epoch: usize) -> &'a [[i64; segment::WIDTH]] {
    // The tables' check proved every epoch's segments lie in the table.
    &self.segments[self.segment_rows(epoch)]
  }

  /// A segment's samples, `rows x channels` row-major f32, as a slice of the mapped part: nothing is copied.
  ///
  /// `segment` is a row of [`segments`](Self::segments) or of [`segments_of`](Self::segments_of).
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] if the row names a part the stream lacks or rows past its end.
  ///
  /// # Examples
  ///
  /// See [`RecordingEpochs`].
  pub fn samples(&self, segment: &[i64; segment::WIDTH]) -> Result<&'a [f32], ViewError> {
    let invalid = || ViewError::Ir(IrError::invalid(self.recording.dir(), format!("segment {segment:?}")));
    let part = usize::try_from(segment[segment::PART]).map_err(|_| invalid())?;

    let start = usize::try_from(segment[segment::START])
      .ok()
      .and_then(|s| s.checked_mul(self.channels));

    let len = usize::try_from(segment[segment::ROWS])
      .ok()
      .and_then(|r| r.checked_mul(self.channels));

    let end = start.zip(len).and_then(|(start, len)| start.checked_add(len));

    let (Some(start), Some(end)) = (start, end) else {
      return Err(invalid());
    };

    self
      .recording
      .part(self.stream, part)?
      .get(start..end)
      .ok_or_else(invalid)
  }

  /// The number of words of each epoch's sentence: the Word events whose parent is the sentence at or above the
  /// epoch's group event.
  ///
  /// A sentence, word or fixation epoch carries its sentence's count. It is 0 for an epoch with no sentence above
  /// it (a trial). The counts come from one pass over the recording's events, made the first time and kept with the
  /// epochs' tables; the pass is skipped when no epoch has a sentence. No lock is held during the pass, so it may be
  /// called from inside parallel work: two threads asking at once may both count, and the first result is kept.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] if the recording's events do not read.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Epoch, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::reading(&store, "reading")?;
  ///
  /// // The fixture's sentences are "the cat sat", "a dog ran far away" and "birds sing".
  /// let epochs = View::open(&store, "reading")?.epochs(&Epoch::new(EventKind::Sentence, "eeg"))?;
  /// let counts = epochs.recording(0).ok_or("a recording")?.word_counts()?;
  /// assert_eq!(&counts[..3], &[3, 5, 2]);
  /// # Ok(())
  /// # }
  /// ```
  pub fn word_counts(&self) -> Result<Arc<[u32]>, ViewError> {
    // No lock is held across the pass below: it runs on the pool, where a thread waiting on a lock could take a
    // caller's task that asks for these counts and wait on itself. Two threads may both count; the first result set
    // is the one kept.
    if let Some(counts) = self.words.get() {
      return Ok(Arc::clone(counts));
    }

    let events = self.recording.events()?;

    // Each epoch's sentence: its group event or the nearest ancestor of that. A fixation's group is its word, so it
    // counts its sentence's words; a recording with no sentences (a trial) has none.
    let sentences: Vec<Option<i64>> = self
      .epochs
      .par_iter()
      .map(|row| {
        ancestor(events, row[epoch::GROUP], EventKind::Sentence.code()).and_then(|found| i64::try_from(found).ok())
      })
      .collect();

    let counts: Arc<[u32]> = if sentences.iter().all(Option::is_none) {
      // Nothing to count: the pass over the events is skipped.
      vec![0; self.epochs.len()].into()
    } else {
      let word = EventKind::Word.code();

      // The parents of every word, sorted: a sentence's words are then a run, found by two binary searches, instead
      // of a counter per event.
      let mut parents: Vec<i64> = events
        .par_iter()
        .filter(|row| row[event::KIND] == word)
        .map(|row| row[event::PARENT])
        .collect();

      parents.par_sort_unstable();

      sentences
        .par_iter()
        .map(|sentence| {
          let Some(sentence) = *sentence else {
            return 0;
          };

          let (below, through) = (
            parents.partition_point(|&parent| parent < sentence),
            parents.partition_point(|&parent| parent <= sentence),
          );

          u32::try_from(through - below).unwrap_or(u32::MAX)
        })
        .collect::<Vec<_>>()
        .into()
    };

    Ok(Arc::clone(self.words.get_or_init(|| counts)))
  }

  /// The number of words of epoch `epoch`'s sentence; 0 for an epoch that does not exist or has no sentence above it.
  ///
  /// Each call after the first is a lookup: [`word_counts`](Self::word_counts) holds the pass.
  ///
  /// # Errors
  ///
  /// As [`word_counts`](Self::word_counts).
  pub fn word_count(&self, epoch: usize) -> Result<u32, ViewError> {
    Ok(self.word_counts()?.get(epoch).copied().unwrap_or(0))
  }

  /// Each epoch's presentation position in the recording: the ordinal of the outermost event at or above its group
  /// event (its sentence, or its trial or block of trials), as the adapter wrote it; `None` where the group event is
  /// missing or its ordinal does not fit.
  ///
  /// An ordinal counts siblings of one kind and parent in presentation order, so two subjects shown a stimulus at one
  /// position of one task share this value. The positions are a new vector each call, computed on all cores.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] if the recording's events do not read.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Epoch, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::reading(&store, "reading")?;
  ///
  /// // A fixation epoch takes its sentence's ordinal; the fixture writes none, so every sentence is at position 0.
  /// let epochs = View::open(&store, "reading")?.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;
  /// let recording = epochs.recording(0).ok_or("a recording")?;
  /// let positions = recording.presentation()?;
  ///
  /// assert_eq!(positions.len(), recording.len());
  /// assert!(positions.iter().all(|&position| position == Some(0)));
  /// # Ok(())
  /// # }
  /// ```
  pub fn presentation(&self) -> Result<Vec<Option<u32>>, ViewError> {
    let events = self.recording.events()?;

    Ok(
      self
        .epochs
        .par_iter()
        .map(|row| {
          let found = root(events, row[epoch::GROUP])?;

          u32::try_from(events[found][event::ORDINAL]).ok()
        })
        .collect(),
    )
  }

  // A per-epoch value from THE-IR's features; computed values (band power) will join as a source of their own.
  /// The value of feature `name` for each epoch.
  ///
  /// A feature is declared on one event kind. An epoch's value is read at the event of that kind: the first
  /// segment's anchor, or one of its ancestors. The value is NaN where that event has none, or there is no such
  /// event. It is also NaN for a feature of the anchors' own kind on an epoch of several anchors, which has no single
  /// value.
  ///
  /// The values are a new vector each call, computed on all cores: a loop that needs them every step holds the
  /// result.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`] if the recording declares no such feature, [`ViewError::Ir`] if its table does not read.
  pub fn feature(&self, name: &str) -> Result<Vec<f32>, ViewError> {
    let declared = &self.recording.meta().features;

    let column = declared.iter().position(|spec| spec.name == name).ok_or_else(|| {
      let names: Vec<&str> = declared.iter().map(|spec| spec.name.as_str()).collect();
      ViewError::Request(format!("no feature {name}; the recording has {}", names.join(", ")))
    })?;

    let kind = declared[column].event.code();
    let (values, events) = (self.recording.features()?.unwrap_or(&[]), self.recording.events()?);
    let width = declared.len();

    let value = |row: &[i64; epoch::WIDTH]| -> f32 {
      let members = &self.segments[at(row[epoch::FIRST])..at(row[epoch::FIRST]) + at(row[epoch::COUNT])];
      let anchor = members[0][segment::EVENT];
      let several = members.iter().any(|s| s[segment::EVENT] != anchor);

      match ancestor(events, anchor, kind) {
        // The anchor's own kind, on an epoch of several anchors: no single value.
        Some(found) if found == at(anchor) && several => f32::NAN,
        Some(found) => found
          .checked_mul(width)
          .and_then(|base| base.checked_add(column))
          .and_then(|cell| values.get(cell))
          .copied()
          .unwrap_or(f32::NAN),
        None => f32::NAN,
      }
    };

    Ok(self.epochs.par_iter().map(value).collect())
  }
}
