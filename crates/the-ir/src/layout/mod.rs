//! The on-disk layout of IR artifacts: file names, table columns and the codes stored in them.
//!
//! Every table is an NPY file (little-endian, C order) that `numpy.load(path, mmap_mode='r')` opens on its own, and
//! every JSON file is plain serde output, so a reader in any language needs nothing from this crate.
//!
//! A **recording** artifact (one subject, session, task and run) holds:
//!
//! | File | Shape, dtype | What |
//! | --- | --- | --- |
//! | [`RECORDING_JSON`] | JSON | identity, streams with their montages, feature names, counts, provenance |
//! | `streams/<name>/part-<k>.npy` | `(rows, channels)` f32 | the stream's samples, time-major, in one or more parts |
//! | `streams/<name>/spans.npy` | `(spans, 4)` i64 | see [`span`] |
//! | [`EVENTS`] | `(events, 6)` i64 | see [`event`] |
//! | [`EVENT_TEXTS`] | `(events, 2)` u64 | see [`event_text`] |
//! | [`EXTENTS`] | `(extents, 5)` i64 | see [`extent`] |
//! | [`FEATURES`] | `(events, features)` f32 | per-event values named in [`RECORDING_JSON`], NaN where absent |
//! | [`TEXT_UNITS`], [`TEXT_BYTES`] | `(units, 4)` u64, `(bytes,)` u8 | the texts events name, see [`unit`](mod@unit) |
//!
//! A **dataset** artifact holds [`DATASET_JSON`] (the card, every recording's key and identity, the computed
//! capabilities and counts) and the merged text tables, so a consumer reads one index and maps recordings on demand.
//!
//! The column modules ([`span`], [`event`], [`event_text`], [`extent`], [`unit`](mod@unit)) name each column's index,
//! so a reader indexes rows by name rather than by a bare number. [`event`] and [`extent`] also decode the columns a
//! reader follows from row to row:
//!
//! ```
//! use the_ir::EventKind;
//! use the_ir::layout::{NONE, event, extent};
//!
//! let word: [i64; event::WIDTH] = [EventKind::Word.code(), 0, 3, 0, 0, 0];
//! assert_eq!(EventKind::from_code(word[event::KIND]), Some(EventKind::Word));
//! assert_eq!((event::kind(&word), event::parent(&word)), (Some(EventKind::Word), Some(0)));
//! assert_ne!(word[event::PARENT], NONE);
//! assert_eq!(event::NAMES[event::WORD_INDEX], "word_index");
//!
//! // Event 1 covers 25 samples of span 4 of stream 0, from its sample 50.
//! let placed: [i64; extent::WIDTH] = [1, 0, 4, 50, 25];
//! assert_eq!((extent::event(&placed), extent::stream(&placed), extent::span(&placed)), (1, 0, 4));
//! ```

mod codes;

pub use codes::{EventKind, Role, SignalForm, StreamKind, Timing};

// A table of an opened recording holds only values `Recording::open` bounded. A value outside `usize` (a row built
// by hand, or a table read some other way) becomes the largest index, so a slice refuses it instead of wrapping to a
// row that exists.
/// `value` as an index into a table.
fn index(value: i64) -> usize {
  usize::try_from(value).unwrap_or(usize::MAX)
}

/// The IR version this build writes and reads.
///
/// It is recorded in every [`RECORDING_JSON`] and [`DATASET_JSON`] and is part of every lowering recipe, so a change
/// re-lowers instead of misreading. Readers refuse any other version.
pub const IR_VERSION: u32 = 3;

/// A recording's description: a serialised [`RecordingMeta`](crate::RecordingMeta).
pub const RECORDING_JSON: &str = "recording.json";

/// A dataset's index: a serialised [`DatasetIndex`](crate::DatasetIndex).
pub const DATASET_JSON: &str = "dataset.json";

/// Event rows, `(events, 6)` i64, columns in [`event`].
pub const EVENTS: &str = "events.npy";

/// The texts each event names, `(events, 2)` u64, row for row with [`EVENTS`]; columns in [`event_text`].
pub const EVENT_TEXTS: &str = "event_texts.npy";

/// Where events lie in the streams, `(extents, 5)` i64; columns in [`extent`].
pub const EXTENTS: &str = "extents.npy";

/// Per-event feature values, row for row with [`EVENTS`]; absent when a recording declares no features.
pub const FEATURES: &str = "features.npy";

/// Text units, `(units, 4)` u64 in id order; columns in [`unit`](mod@unit).
pub const TEXT_UNITS: &str = "text/units.npy";

/// UTF-8 bytes of every text unit, concatenated.
pub const TEXT_BYTES: &str = "text/bytes.npy";

/// Marks an absent row reference or value in the i64 tables (a root event's parent, a span's unknown start time).
pub const NONE: i64 = -1;

/// Marks an absent text in [`EVENT_TEXTS`]; [`ContentId`](crate::ContentId)s are never 0.
pub const NO_TEXT: u64 = 0;

// A stream may hold its samples in several files, so an adapter can adopt a source file whole (cloned copy-on-write
// where the filesystem allows it) and write only what it had to reassemble, instead of copying gigabytes.
/// The path of part `part` (from 0) of stream `stream`'s samples, relative to the recording's directory.
///
/// # Examples
///
/// ```
/// assert_eq!(the_ir::layout::part_path("eeg", 2), "streams/eeg/part-2.npy");
/// ```
#[must_use]
pub fn part_path(stream: &str, part: usize) -> String {
  format!("streams/{stream}/part-{part}.npy")
}

/// The path of the spans table of the stream called `stream`, relative to the recording's directory.
///
/// # Examples
///
/// ```
/// assert_eq!(the_ir::layout::spans_path("gaze"), "streams/gaze/spans.npy");
/// ```
#[must_use]
pub fn spans_path(stream: &str) -> String {
  SpansPath(stream).to_string()
}

// Readers name the spans table only in errors, once per span or extent read, so they hold this and format it only
// when an error is raised, instead of allocating a path on every call.
/// [`spans_path`] as a lazy [`Display`](std::fmt::Display), for error messages on hot read paths.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpansPath<'a>(pub(crate) &'a str);

impl std::fmt::Display for SpansPath<'_> {
  fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(formatter, "streams/{}/spans.npy", self.0)
  }
}

/// Columns of a stream's spans: each span is a run of consecutive samples, recorded without a gap.
///
/// Spans are sorted by part and start and never overlap; rows of a part that no span covers are unreachable (an
/// adopted source file may hold rows the IR reassembled elsewhere).
pub mod span {
  /// The part that holds the span.
  pub const PART: usize = 0;
  /// First row in the part.
  pub const START: usize = 1;
  /// Rows (samples) in the span; never 0.
  pub const ROWS: usize = 2;
  /// The span's first sample in nanoseconds from the recording's start, or [`NONE`](super::NONE) when unknown.
  ///
  /// A source that releases only the stretches around stimuli does not say when each began. A known start is never
  /// negative.
  pub const START_NS: usize = 3;
  /// Number of columns.
  pub const WIDTH: usize = 4;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["part", "start", "rows", "start_ns"];
}

/// Columns of [`EVENTS`]: one row per thing that happened, children after their parents.
pub mod event {
  /// [`EventKind`](super::EventKind) code.
  pub const KIND: usize = 0;
  /// Row of the enclosing event (a fixation's word, a word's sentence), or [`NONE`](super::NONE).
  pub const PARENT: usize = 1;
  /// Position of the word in its sentence or passage (from 0, at most `u32::MAX`), or [`NONE`](super::NONE).
  pub const WORD_INDEX: usize = 2;
  /// Order among siblings of the same kind and parent, from 0 and at most `u32::MAX`.
  ///
  /// A word's n-th fixation, or a block's n-th trial.
  pub const ORDINAL: usize = 3;
  /// [`Timing`](super::Timing) code: how the source knows when the event happened.
  pub const TIMING: usize = 4;
  /// [`Role`](super::Role) code: the event's part among concurrent stimuli.
  pub const ROLE: usize = 5;
  /// Number of columns.
  pub const WIDTH: usize = 6;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["kind", "parent", "word_index", "ordinal", "timing", "role"];

  /// The kind of the event in `row`, or `None` for a code no kind has.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::EventKind;
  /// use the_ir::layout::event;
  ///
  /// assert_eq!(event::kind(&[EventKind::Trial.code(), -1, -1, 0, 0, 0]), Some(EventKind::Trial));
  /// assert_eq!(event::kind(&[99, -1, -1, 0, 0, 0]), None);
  /// ```
  #[must_use]
  pub fn kind(row: &[i64; WIDTH]) -> Option<super::EventKind> {
    super::EventKind::from_code(row[KIND])
  }

  /// The row of the event enclosing the one in `row`, or `None` for an event without a parent.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::layout::{NONE, event};
  ///
  /// assert_eq!(event::parent(&[1, 7, 0, 0, 0, 0]), Some(7));
  /// assert_eq!(event::parent(&[0, NONE, NONE, 0, 0, 0]), None);
  /// ```
  #[must_use]
  pub fn parent(row: &[i64; WIDTH]) -> Option<usize> {
    usize::try_from(row[PARENT]).ok()
  }
}

/// Columns of [`EVENT_TEXTS`]: content ids, [`NO_TEXT`] where there is none.
pub mod event_text {
  /// The text unit the event presents.
  ///
  /// By convention a sentence for a sentence, word or fixation, and a label for a trial. No reader checks which
  /// text an adapter put here.
  pub const TEXT: usize = 0;
  /// The word, for word-level events.
  pub const WORD: usize = 1;
  /// Number of columns.
  pub const WIDTH: usize = 2;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["text", "word"];
}

/// Columns of [`EXTENTS`]: the samples an event covers in one stream.
///
/// An event may have several extents in a stream (its samples are stored in two places). They read end to end in
/// table order.
pub mod extent {
  /// Row in [`EVENTS`](super::EVENTS).
  pub const EVENT: usize = 0;
  /// Stream index, in the order of the recording's streams.
  pub const STREAM: usize = 1;
  /// Span index in that stream.
  pub const SPAN: usize = 2;
  /// First sample, counted from the span's start.
  pub const ONSET: usize = 3;
  /// Samples covered; never 0, and never past the span's end.
  pub const DURATION: usize = 4;
  /// Number of columns.
  pub const WIDTH: usize = 5;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["event", "stream", "span", "onset", "duration"];

  /// The row in [`EVENTS`](super::EVENTS) of the event the extent in `row` belongs to.
  ///
  /// A value no table can hold (a negative one in a row built by hand) becomes `usize::MAX`, which indexes nothing.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::layout::extent;
  ///
  /// let row = [3, 0, 2, 10, 5];
  /// assert_eq!((extent::event(&row), extent::stream(&row), extent::span(&row)), (3, 0, 2));
  /// assert_eq!(extent::event(&[-1, 0, 0, 0, 1]), usize::MAX);
  /// ```
  #[must_use]
  pub fn event(row: &[i64; WIDTH]) -> usize {
    super::index(row[EVENT])
  }

  /// The index, among the recording's streams, of the stream the extent in `row` lies in.
  ///
  /// Out-of-range values are handled as [`event`] handles them; see its example.
  #[must_use]
  pub fn stream(row: &[i64; WIDTH]) -> usize {
    super::index(row[STREAM])
  }

  /// The index, among its stream's spans, of the span the extent in `row` lies in.
  ///
  /// Out-of-range values are handled as [`event`] handles them; see its example.
  #[must_use]
  pub fn span(row: &[i64; WIDTH]) -> usize {
    super::index(row[SPAN])
  }
}

/// Columns of [`TEXT_UNITS`].
pub mod unit {
  /// The [`ContentId`](crate::ContentId).
  pub const ID: usize = 0;
  /// The [`Level`](crate::Level) code.
  pub const LEVEL: usize = 1;
  /// First byte in [`TEXT_BYTES`](super::TEXT_BYTES).
  pub const START: usize = 2;
  /// Length in bytes of the unit's UTF-8 text.
  pub const LEN: usize = 3;
  /// Number of columns.
  pub const WIDTH: usize = 4;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["id", "level", "start", "len"];
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn column_names_match_their_indices() {
    assert_eq!(span::NAMES[span::START_NS], "start_ns");
    assert_eq!(event::NAMES[event::ROLE], "role");
    assert_eq!(event_text::NAMES[event_text::WORD], "word");
    assert_eq!(extent::NAMES[extent::DURATION], "duration");
    assert_eq!(unit::NAMES[unit::LEN], "len");

    for (names, width) in [
      (&span::NAMES[..], span::WIDTH),
      (&event::NAMES[..], event::WIDTH),
      (&event_text::NAMES[..], event_text::WIDTH),
      (&extent::NAMES[..], extent::WIDTH),
      (&unit::NAMES[..], unit::WIDTH),
    ] {
      let unique: std::collections::BTreeSet<_> = names.iter().collect();
      assert_eq!(unique.len(), width, "{names:?}");
    }
  }

  #[test]
  fn paths_name_the_stream_folder() {
    assert_eq!(part_path("eeg", 0), "streams/eeg/part-0.npy");
    assert_eq!(spans_path("eeg"), "streams/eeg/spans.npy");
  }
}
