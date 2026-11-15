//! The ids a writer hands out, the event it takes, and which event kinds may enclose which.

use crate::layout::{EventKind, Role, Timing};
use crate::text::ContentId;

/// A stream's index in its recording, as [`RecordingWriter::add_stream`] returns it.
///
/// # Examples
///
/// ```
/// use the_ir::{PartId, SpanId, StreamId};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// let (mut writer, eeg) = the_ir::testing::writer_with_eeg(dir.path())?;
/// assert_eq!(eeg, StreamId(0), "the writer's first stream");
///
/// // A part adopted from a file of 3 rows of 2 channels, a span over it, and a span written after it.
/// let source = tempfile::tempdir()?;
/// the_store::NpyWriter::write_array(source.path(), "part.npy", &[3, 2], &[0.0_f32; 6])?;
/// let part = writer.adopt_part(eeg, &source.path().join("part.npy"), None)?;
/// let adopted = writer.add_span(eeg, part, 0, 3, None)?;
/// let written = writer.append_span(eeg, &[0.0; 2], None)?;
/// assert_eq!((part, adopted, written), (PartId(0), SpanId(0), SpanId(1)));
/// # Ok(())
/// # }
/// ```
///
/// [`RecordingWriter::add_stream`]: crate::RecordingWriter::add_stream
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamId(pub usize);

/// A part's index in its stream, as [`RecordingWriter::adopt_part`] returns it.
///
/// See the [`StreamId`] example.
///
/// [`RecordingWriter::adopt_part`]: crate::RecordingWriter::adopt_part
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PartId(pub usize);

/// A span's index in its stream, as the writer returns it when the span is added.
///
/// [`RecordingWriter::append_span`], [`SpanWriter::finish`] and [`RecordingWriter::add_span`] each return one. See
/// the [`StreamId`] example.
///
/// [`RecordingWriter::append_span`]: crate::RecordingWriter::append_span
/// [`RecordingWriter::add_span`]: crate::RecordingWriter::add_span
/// [`SpanWriter::finish`]: crate::SpanWriter::finish
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpanId(pub usize);

/// An event's row in [`EVENTS`](crate::layout::EVENTS), as [`RecordingWriter::add_event`] returns it.
///
/// # Examples
///
/// ```
/// use the_ir::{Event, EventId, EventKind};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// let mut writer = the_ir::testing::writer(dir.path())?;
/// let sentence = writer.add_event(Event::new(EventKind::Sentence))?;
/// let word = writer.add_event(Event { parent: Some(sentence), ..Event::new(EventKind::Word) })?;
/// assert_eq!((sentence, word), (EventId(0), EventId(1)), "rows in the order added");
/// # Ok(())
/// # }
/// ```
///
/// [`RecordingWriter::add_event`]: crate::RecordingWriter::add_event
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EventId(pub usize);

/// An event to add with [`RecordingWriter::add_event`].
///
/// Start from [`Event::new`] and set what applies.
///
/// # Examples
///
/// ```
/// use the_ir::{Event, EventKind, Timing};
///
/// let fixation = Event { ordinal: 2, timing: Timing::EyeTracker, ..Event::new(EventKind::Fixation) };
/// assert_eq!((fixation.parent, fixation.ordinal), (None, 2));
/// ```
///
/// [`RecordingWriter::add_event`]: crate::RecordingWriter::add_event
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Event {
  /// What happened.
  pub kind: EventKind,
  /// The enclosing event, which must already be written and of a kind that may enclose this one.
  ///
  /// A word or a word onset sits in a sentence, a fixation on a word, a trial in a trial.
  pub parent: Option<EventId>,
  /// The text presented (from [`RecordingWriter::text`](crate::RecordingWriter::text)).
  pub text: Option<ContentId>,
  /// The word's position in its text, from 0.
  pub word_index: Option<u32>,
  /// The word (from [`RecordingWriter::text`](crate::RecordingWriter::text) at [`Level::Word`](crate::Level::Word)).
  pub word: Option<ContentId>,
  /// Order among siblings of the same kind and parent, from 0.
  pub ordinal: u32,
  /// How the source knows when it happened.
  pub timing: Timing,
  /// Its part among concurrent stimuli.
  pub role: Role,
}

impl Event {
  /// An event of `kind` with nothing else set.
  ///
  /// It has no parent, no texts and no word index. Its ordinal is 0, its timing [`Timing::Unknown`] and its role
  /// [`Role::Sole`].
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

/// Whether an event of `kind` may sit under a parent of kind `parent` (`None` for an event without one).
///
/// A sentence sits at the top. A word sits in a sentence or alone, and so does a word onset. A fixation sits on a
/// word. A trial sits alone or in a block of trials.
pub(super) fn parent_fits(kind: EventKind, parent: Option<EventKind>) -> bool {
  match kind {
    EventKind::Sentence => parent.is_none(),
    EventKind::Word | EventKind::WordOnset => matches!(parent, None | Some(EventKind::Sentence)),
    EventKind::Fixation => parent == Some(EventKind::Word),
    EventKind::Trial => matches!(parent, None | Some(EventKind::Trial)),
  }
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
}
