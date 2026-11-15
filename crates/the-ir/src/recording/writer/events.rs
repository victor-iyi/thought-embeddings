//! The event side of the writer: texts, events, the extents that place them in samples, and feature values.

use super::RecordingWriter;
use crate::error::IrError;
use crate::layout::{NO_TEXT, NONE, event};
use crate::recording::event::{Event, EventId, SpanId, StreamId, parent_fits};
use crate::recording::rules::to_i64;
use crate::text::{ContentId, Level};

impl RecordingWriter {
  /// Registers a text unit at `level` and returns its id, for an [`Event`]'s `text` or `word`.
  ///
  /// The text is stored normalised. An event's `word` must be registered at [`Level::Word`].
  ///
  /// # Errors
  ///
  /// As [`TextTable::insert`](crate::TextTable::insert).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{ContentId, Level};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let mut writer = the_ir::testing::writer(dir.path())?;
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
  /// The event's parent must already be written, and its texts registered with [`text`](Self::text).
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if the parent is not an earlier row or is of a kind that cannot enclose the event, the
  /// word is not a word-level text, or a text or word was not registered.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Event, EventId, EventKind, Level};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let mut writer = the_ir::testing::writer(dir.path())?;
  /// let text = writer.text(Level::Sentence, "a cat")?;
  /// let sentence = writer.add_event(Event { text: Some(text), ..Event::new(EventKind::Sentence) })?;
  /// let second_word = Event { parent: Some(sentence), word_index: Some(1), ..Event::new(EventKind::Word) };
  /// let word = writer.add_event(second_word)?;
  /// assert_eq!((sentence, word), (EventId(0), EventId(1)));
  ///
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

    // The parent is a written row (checked just above), so this index is in bounds.
    let parent = event.parent.and_then(|p| event::kind(&self.events[p.0]));

    if !parent_fits(event.kind, parent) {
      return Err(IrError::invalid(
        &self.dir,
        format!("a {} event cannot sit under {parent:?}", event.kind.name()),
      ));
    }

    // One search per id: the word's answers both "is it registered" and "is it a word".
    let word_held = match event.word.map(|word| (word, self.texts.level(word))) {
      None | Some((_, Some(Level::Word))) => true,
      Some((_, None)) => false,
      Some((word, Some(_))) => {
        return Err(IrError::invalid(
          &self.dir,
          format!("word {:016x} is not a word-level text", word.0),
        ));
      }
    };

    let text_held = event.text.is_none_or(|text| self.texts.contains(text));

    if let Some(id) = [(event.text, text_held), (event.word, word_held)]
      .into_iter()
      .find_map(|(id, held)| id.filter(|_| !held))
    {
      return Err(IrError::invalid(
        &self.dir,
        format!("text {:016x} is not registered", id.0),
      ));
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

  /// Records that `event` covers `duration` samples of span `span` of `stream`, starting `onset` samples into it.
  ///
  /// The extent holds at least one sample and ends inside the span. An event may have several extents: typically one
  /// per stream (its EEG and its gaze), and more than one in a stream when its samples are stored in two places.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown event, stream or span, an empty extent, or one that leaves its span.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Event, EventKind};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let (mut writer, eeg) = the_ir::testing::writer_with_eeg(dir.path())?;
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

  /// Sets feature `feature` of `event` to `value`; setting it again overwrites it.
  ///
  /// `feature` is an index into the features given to [`create`](Self::create), and `event` must be of the kind
  /// that feature belongs to. The value is in the feature's unit; NaN marks it absent.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown event or feature, or an event of another kind than the feature's.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Event, EventKind};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// // The writer declares one feature: `TRT`, total reading time, on word events.
  /// let mut writer = the_ir::testing::writer(dir.path())?;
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
}
