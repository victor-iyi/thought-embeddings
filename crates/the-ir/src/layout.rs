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
//! | [`TEXT_UNITS`], [`TEXT_BYTES`] | `(units, 4)` u64, `(bytes,)` u8 | every text the events name, see [`unit`](mod@unit) |
//!
//! A **dataset** artifact holds [`DATASET_JSON`] (the card, every recording's key and identity, the computed
//! capabilities and counts) and the merged text tables, so a consumer reads one index and maps recordings on demand.
//!
//! The column modules ([`span`], [`event`], [`event_text`], [`extent`], [`unit`](mod@unit)) name each column's index,
//! so a reader indexes rows by name rather than by a bare number:
//!
//! ```
//! use the_ir::EventKind;
//! use the_ir::layout::{NONE, event};
//!
//! let row: [i64; event::WIDTH] = [EventKind::Word.code(), 0, 3, 0, 0, 0];
//! assert_eq!(EventKind::from_code(row[event::KIND]), Some(EventKind::Word));
//! assert_ne!(row[event::PARENT], NONE);
//! assert_eq!(event::NAMES[event::WORD_INDEX], "word_index");
//! ```

use serde::{Deserialize, Serialize};

/// The IR version, recorded in every [`RECORDING_JSON`] and [`DATASET_JSON`] and part of every lowering recipe, so a
/// change re-lowers instead of misreading; readers refuse any other version.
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
/// The path of one part of a stream's samples, relative to the recording's directory.
///
/// # Arguments
///
/// * `stream` - the stream's name, as in [`StreamMeta::name`](crate::StreamMeta::name).
/// * `part` - the part's index in the stream, from 0.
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

/// The path of a stream's spans table, relative to the recording's directory.
///
/// # Arguments
///
/// * `stream` - the stream's name, as in [`StreamMeta::name`](crate::StreamMeta::name).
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
  /// The span's first sample in nanoseconds from the recording's start, or [`NONE`](super::NONE) when the source
  /// does not say (a source that releases only the stretches around stimuli, say).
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
  /// Position of the word in its sentence or passage (0-based), or [`NONE`](super::NONE).
  pub const WORD_INDEX: usize = 2;
  /// Order among siblings of the same kind and parent: a word's n-th fixation, a block's n-th trial.
  pub const ORDINAL: usize = 3;
  /// [`Timing`](super::Timing) code: how the source knows when the event happened.
  pub const TIMING: usize = 4;
  /// [`Role`](super::Role) code: the event's part among concurrent stimuli.
  pub const ROLE: usize = 5;
  /// Number of columns.
  pub const WIDTH: usize = 6;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["kind", "parent", "word_index", "ordinal", "timing", "role"];
}

/// Columns of [`EVENT_TEXTS`]: content ids, [`NO_TEXT`] where there is none.
pub mod event_text {
  /// The text unit the event presents: a sentence for a sentence, word or fixation; a label for a trial.
  pub const TEXT: usize = 0;
  /// The word, for word-level events.
  pub const WORD: usize = 1;
  /// Number of columns.
  pub const WIDTH: usize = 2;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["text", "word"];
}

/// Columns of [`EXTENTS`]: the samples an event covers in one stream; an event may have several extents in a stream
/// (samples stored in two places), which read end to end in table order.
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

/// What an event is; its [`code`](Self::code) is stored in the [`event::KIND`] column.
///
/// ```
/// use the_ir::EventKind;
///
/// for kind in EventKind::ALL {
///   assert_eq!(EventKind::from_code(kind.code()), Some(kind));
/// }
/// assert_eq!(EventKind::Fixation.name(), "fixation");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum EventKind {
  /// A sentence on screen or in the ear, from its first word to its last.
  Sentence = 0,
  /// One word of a presented sentence or passage, whether or not the reader looked at it.
  Word = 1,
  /// One eye fixation on a word during natural reading.
  Fixation = 2,
  /// The onset of a word in an RSVP stream or in speech, time-locked by the source.
  WordOnset = 3,
  /// One cued trial (an imagined word, an image, a concept), with its label as the text.
  Trial = 4,
}

impl EventKind {
  /// Every kind, in code order, so `EventKind::ALL[code]` is the kind with that code.
  pub const ALL: [Self; 5] = [Self::Sentence, Self::Word, Self::Fixation, Self::WordOnset, Self::Trial];

  /// The variant with this code, or `None` for a code no variant has (negative, or past the last).
  ///
  /// # Arguments
  ///
  /// * `code` - a value of the column the type is stored in, as read from [`EVENTS`].
  ///
  /// # Examples
  ///
  /// See the [`EventKind`] example.
  #[must_use]
  pub fn from_code(code: i64) -> Option<Self> {
    usize::try_from(code).ok().and_then(|code| Self::ALL.get(code)).copied()
  }

  /// The code stored in [`EVENTS`]: the variant's index in `ALL`.
  ///
  /// # Examples
  ///
  /// See the [`EventKind`] example.
  #[must_use]
  pub const fn code(self) -> i64 {
    self as i64
  }

  /// The name used in reports and counts; equal to its serde form.
  ///
  /// # Examples
  ///
  /// See the [`EventKind`] example.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Sentence => "sentence",
      Self::Word => "word",
      Self::Fixation => "fixation",
      Self::WordOnset => "word_onset",
      Self::Trial => "trial",
    }
  }
}

/// How the source knows when an event happened; views that time-lock to onsets can demand the strong kinds.
///
/// Its [`code`](Self::code) is stored in the [`event::TIMING`] column. Kinds are listed roughly from the most to the
/// least direct evidence, but only [`Interpolated`](Self::Interpolated) is ranked by definition (the weakest).
///
/// ```
/// use the_ir::Timing;
///
/// assert_eq!(Timing::from_code(Timing::Trigger.code()), Some(Timing::Trigger));
/// assert_eq!(Timing::from_code(8), None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Timing {
  /// The source does not say, or the event has no extent.
  Unknown = 0,
  /// Measured by an eye tracker synchronised to the neural recording (a fixation).
  EyeTracker = 1,
  /// A hardware trigger sent with the stimulus.
  Trigger = 2,
  /// A photodiode or audio channel recording the stimulus itself.
  Photodiode = 3,
  /// Forced alignment of a transcript to the audio.
  ForcedAlignment = 4,
  /// Annotated by hand.
  Manual = 5,
  /// Computed from another event and a declared offset (a word from its sentence trigger and a duration table).
  Derived = 6,
  /// Spread evenly over a span by assumption (characters at a fixed rate); the weakest kind.
  Interpolated = 7,
}

impl Timing {
  /// Every kind, in code order, so `Timing::ALL[code]` is the kind with that code.
  pub const ALL: [Self; 8] = [
    Self::Unknown,
    Self::EyeTracker,
    Self::Trigger,
    Self::Photodiode,
    Self::ForcedAlignment,
    Self::Manual,
    Self::Derived,
    Self::Interpolated,
  ];

  /// The variant with this code, or `None` for a code no variant has (negative, or past the last).
  ///
  /// # Arguments
  ///
  /// * `code` - a value of the column the type is stored in, as read from [`EVENTS`].
  ///
  /// # Examples
  ///
  /// See the [`Timing`] example.
  #[must_use]
  pub fn from_code(code: i64) -> Option<Self> {
    usize::try_from(code).ok().and_then(|code| Self::ALL.get(code)).copied()
  }

  /// The code stored in [`EVENTS`]: the variant's index in `ALL`.
  ///
  /// # Examples
  ///
  /// See the [`Timing`] example.
  #[must_use]
  pub const fn code(self) -> i64 {
    self as i64
  }

  /// The name used in reports and counts; equal to its serde form.
  ///
  /// # Examples
  ///
  /// See the [`Timing`] example.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Unknown => "unknown",
      Self::EyeTracker => "eye_tracker",
      Self::Trigger => "trigger",
      Self::Photodiode => "photodiode",
      Self::ForcedAlignment => "forced_alignment",
      Self::Manual => "manual",
      Self::Derived => "derived",
      Self::Interpolated => "interpolated",
    }
  }
}

/// An event's part among concurrent stimuli (two talkers, a story in babble).
///
/// Its [`code`](Self::code) is stored in the [`event::ROLE`] column; an event with one stimulus is
/// [`Sole`](Self::Sole).
///
/// ```
/// use the_ir::Role;
///
/// assert_eq!(Role::from_code(1), Some(Role::Attended));
/// assert_eq!(Role::Attended.name(), "attended");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Role {
  /// The only stimulus.
  Sole = 0,
  /// The stream the subject was asked to follow.
  Attended = 1,
  /// A stream presented at the same time and to be ignored.
  Unattended = 2,
  /// The mixture of every stream, as heard.
  Mixture = 3,
  /// A distractor with no language content of interest (babble, noise).
  Distractor = 4,
}

impl Role {
  /// Every role, in code order, so `Role::ALL[code]` is the role with that code.
  pub const ALL: [Self; 5] = [
    Self::Sole,
    Self::Attended,
    Self::Unattended,
    Self::Mixture,
    Self::Distractor,
  ];

  /// The variant with this code, or `None` for a code no variant has (negative, or past the last).
  ///
  /// # Arguments
  ///
  /// * `code` - a value of the [`event::ROLE`] column, as read from [`EVENTS`].
  ///
  /// # Examples
  ///
  /// See the [`Role`] example.
  #[must_use]
  pub fn from_code(code: i64) -> Option<Self> {
    usize::try_from(code).ok().and_then(|code| Self::ALL.get(code)).copied()
  }

  /// The code stored in [`EVENTS`]: the variant's index in `ALL`.
  ///
  /// # Examples
  ///
  /// See the [`Role`] example.
  #[must_use]
  pub const fn code(self) -> i64 {
    self as i64
  }

  /// The name used in reports and counts; equal to its serde form.
  ///
  /// # Examples
  ///
  /// See the [`Role`] example.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Sole => "sole",
      Self::Attended => "attended",
      Self::Unattended => "unattended",
      Self::Mixture => "mixture",
      Self::Distractor => "distractor",
    }
  }
}

/// How a recording's signal was released; stored in [`RecordingMeta::form`](crate::RecordingMeta::form).
///
/// ```
/// use the_ir::SignalForm;
///
/// let form = SignalForm::Epoched { window_ns: [-50_000_000, 550_000_000] };
/// let json = serde_json::to_string(&form).unwrap();
/// assert_eq!(json, r#"{"epoched":{"window_ns":[-50000000,550000000]}}"#);
/// assert_eq!(serde_json::from_str::<SignalForm>(r#""continuous""#).unwrap(), SignalForm::Continuous);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalForm {
  /// One or a few long spans: the session as recorded.
  Continuous,
  /// Stretches cut by the source around stimuli (one buffer per sentence, say), of varying length, with unknown gaps.
  Segmented,
  /// Fixed windows around events, as released; a view that needs context outside the window must refuse them.
  Epoched {
    /// The window, in nanoseconds relative to each event's onset (`[-50_000_000, 550_000_000]` for -50 to 550 ms).
    window_ns: [i64; 2],
  },
}

/// What a stream carries; only [`Neural`](Self::Neural) streams count towards neural capabilities and subjects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamKind {
  /// Brain activity: EEG, MEG, iEEG.
  Neural,
  /// Eye tracking.
  Gaze,
  /// Sound: the stimulus waveform or its envelope.
  Audio,
  /// Anything else recorded alongside.
  Auxiliary,
}

// Stored codes are read back through `ALL[code]` and counts are named in `ALL` order, so a reordered `ALL` would
// misread every stored row: the build fails instead.
/// Checks at compile time that each code enum's `ALL` lists its variants in code order.
const _: () = {
  let mut i = 0;

  while i < EventKind::ALL.len() {
    assert!(EventKind::ALL[i] as usize == i, "EventKind::ALL is out of code order");

    i += 1;
  }

  let mut i = 0;

  while i < Timing::ALL.len() {
    assert!(Timing::ALL[i] as usize == i, "Timing::ALL is out of code order");

    i += 1;
  }

  let mut i = 0;

  while i < Role::ALL.len() {
    assert!(Role::ALL[i] as usize == i, "Role::ALL is out of code order");

    i += 1;
  }
};

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn event_kinds_round_trip_through_their_codes() {
    for kind in EventKind::ALL {
      assert_eq!(EventKind::from_code(kind.code()), Some(kind));
    }

    assert_eq!(EventKind::from_code(-1), None);
    assert_eq!(EventKind::from_code(5), None);
  }

  #[test]
  fn timings_and_roles_round_trip_through_their_codes() {
    for (code, timing) in Timing::ALL.into_iter().enumerate() {
      assert_eq!(timing.code(), i64::try_from(code).unwrap_or(-1), "ALL is in code order");
      assert_eq!(Timing::from_code(timing.code()), Some(timing));
    }

    for (code, role) in Role::ALL.into_iter().enumerate() {
      assert_eq!(role.code(), i64::try_from(code).unwrap_or(-1), "ALL is in code order");
      assert_eq!(Role::from_code(role.code()), Some(role));
    }

    for code in [-1, i64::MIN, i64::MAX] {
      assert_eq!((Timing::from_code(code), Role::from_code(code)), (None, None));
    }

    assert_eq!((Timing::from_code(8), Role::from_code(5)), (None, None));
  }

  #[test]
  fn names_are_the_serde_form() -> serde_json::Result<()> {
    for kind in EventKind::ALL {
      assert_eq!(serde_json::to_value(kind)?, kind.name());
    }

    for timing in Timing::ALL {
      assert_eq!(serde_json::to_value(timing)?, timing.name());
    }

    for role in Role::ALL {
      assert_eq!(serde_json::to_value(role)?, role.name());
    }

    Ok(())
  }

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
