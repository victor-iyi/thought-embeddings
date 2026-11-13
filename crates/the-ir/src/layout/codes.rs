//! The enums stored in the tables as codes and in the JSON files as names.
//!
//! Event kind, timing and role are table columns; signal form and stream kind live in a recording's description.

use serde::{Deserialize, Serialize};

use crate::coded::coded;

/// What an event is; its [`code`](Self::code) is stored in the [`event::KIND`](super::event::KIND) column.
///
/// # Examples
///
/// ```
/// use the_ir::EventKind;
///
/// for kind in EventKind::ALL {
///   assert_eq!(EventKind::from_code(kind.code()), Some(kind));
///   assert_eq!(EventKind::from_name(kind.name()), Some(kind));
/// }
/// assert_eq!(EventKind::Fixation.name(), "fixation");
/// assert_eq!(EventKind::from_code(-1), None);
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

coded!(EventKind, code: i64, column: i64, [
  Sentence => "sentence",
  Word => "word",
  Fixation => "fixation",
  WordOnset => "word_onset",
  Trial => "trial",
]);

/// How the source knows when an event happened; views that time-lock to onsets can demand the strong kinds.
///
/// Its [`code`](Self::code) is stored in the [`event::TIMING`](super::event::TIMING) column. Kinds are listed roughly
/// from the most to the least direct evidence, but only [`Interpolated`](Self::Interpolated) is ranked by definition
/// (the weakest).
///
/// # Examples
///
/// ```
/// use the_ir::Timing;
///
/// assert_eq!(Timing::from_code(Timing::Trigger.code()), Some(Timing::Trigger));
/// assert_eq!(Timing::from_code(8), None);
/// assert_eq!(Timing::from_name("forced_alignment"), Some(Timing::ForcedAlignment));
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

coded!(Timing, code: i64, column: i64, [
  Unknown => "unknown",
  EyeTracker => "eye_tracker",
  Trigger => "trigger",
  Photodiode => "photodiode",
  ForcedAlignment => "forced_alignment",
  Manual => "manual",
  Derived => "derived",
  Interpolated => "interpolated",
]);

/// An event's part among concurrent stimuli (two talkers, a story in babble).
///
/// Its [`code`](Self::code) is stored in the [`event::ROLE`](super::event::ROLE) column; an event with one stimulus is
/// [`Sole`](Self::Sole).
///
/// # Examples
///
/// ```
/// use the_ir::Role;
///
/// assert_eq!(Role::from_code(1), Some(Role::Attended));
/// assert_eq!(Role::Attended.name(), "attended");
/// assert_eq!(Role::from_name("mixture"), Some(Role::Mixture));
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

coded!(Role, code: i64, column: i64, [
  Sole => "sole",
  Attended => "attended",
  Unattended => "unattended",
  Mixture => "mixture",
  Distractor => "distractor",
]);

/// How a recording's signal was released; stored in [`RecordingMeta::form`](crate::RecordingMeta::form).
///
/// # Examples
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
///
/// # Examples
///
/// ```
/// use the_ir::StreamKind;
///
/// assert_eq!(serde_json::to_string(&StreamKind::Gaze).unwrap(), r#""gaze""#);
/// assert_eq!(serde_json::from_str::<StreamKind>(r#""neural""#).unwrap(), StreamKind::Neural);
///
/// // The same names without serde, for a command line or a listing.
/// assert_eq!(StreamKind::Gaze.name(), "gaze");
/// assert_eq!(StreamKind::from_name("neural"), Some(StreamKind::Neural));
/// assert_eq!(StreamKind::ALL.map(StreamKind::name), ["neural", "gaze", "audio", "auxiliary"]);
/// ```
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

impl StreamKind {
  /// Every kind, in declaration order: what a listing or a command line's choices iterate.
  pub const ALL: [Self; 4] = [Self::Neural, Self::Gaze, Self::Audio, Self::Auxiliary];

  /// The name used in metadata and on the command line; equal to its serde form.
  ///
  /// See the [`StreamKind`] example.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Neural => "neural",
      Self::Gaze => "gaze",
      Self::Audio => "audio",
      Self::Auxiliary => "auxiliary",
    }
  }

  /// The kind with this name, or `None` when no kind has it; names are matched exactly.
  ///
  /// See the [`StreamKind`] example.
  #[must_use]
  pub fn from_name(name: &str) -> Option<Self> {
    Self::ALL.into_iter().find(|kind| kind.name() == name)
  }
}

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
  fn names_are_the_serde_form_and_read_back() -> serde_json::Result<()> {
    for kind in EventKind::ALL {
      assert_eq!(serde_json::to_value(kind)?, kind.name());
      assert_eq!(EventKind::from_name(kind.name()), Some(kind));
    }

    for timing in Timing::ALL {
      assert_eq!(serde_json::to_value(timing)?, timing.name());
      assert_eq!(Timing::from_name(timing.name()), Some(timing));
    }

    for role in Role::ALL {
      assert_eq!(serde_json::to_value(role)?, role.name());
      assert_eq!(Role::from_name(role.name()), Some(role));
    }

    for kind in StreamKind::ALL {
      assert_eq!(serde_json::to_value(kind)?, kind.name());
      assert_eq!(StreamKind::from_name(kind.name()), Some(kind));
    }

    assert_eq!(StreamKind::from_name("Neural"), None);

    // Names are matched exactly: no trimming, no case folding, and one enum's name is not another's.
    assert_eq!(
      (EventKind::from_name("Word"), EventKind::from_name(" word")),
      (None, None)
    );

    assert_eq!((Timing::from_name("sole"), Role::from_name("trigger")), (None, None));

    Ok(())
  }
}
