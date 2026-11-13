//! The checks made once when a recording is opened, so every accessor after it can trust what it reads.

use the_store::Dtype;

use super::Recording;
use crate::error::IrError;
use crate::layout::{EventKind, NO_TEXT, NONE, Role, Timing, event, event_text, extent, span};
use crate::recording::event::parent_fits;
use crate::recording::meta::RecordingCounts;
use crate::recording::rules::{fits_in, to_i64};
use crate::tables::{PARALLEL_ROWS, first_failure};
use crate::text::{ContentId, Level};

impl Recording {
  /// Checks every invariant [`open`](Self::open) promises.
  ///
  /// A recording with few rows is checked on the calling thread. A large one has its three passes run side by side,
  /// each over its rows on every core. Either way the error is the one a single thread would report: the first
  /// failing pass in the order streams, events, extents, and in it the lowest failing row.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for the first broken invariant.
  pub(super) fn check(&self) -> Result<(), IrError> {
    let rows = self.events.len() / event::WIDTH + self.extents.len() / extent::WIDTH;

    if rows < PARALLEL_ROWS {
      self.check_streams()?;
      self.check_events()?;

      return self.check_extents_and_counts();
    }

    // The passes read different tables and share nothing they write, so they do not wait for one another.
    let (streams, (events, extents)) = rayon::join(
      || self.check_streams(),
      || rayon::join(|| self.check_events(), || self.check_extents_and_counts()),
    );

    streams?;
    events?;

    extents
  }

  /// Checks that parts have their declared shape, and that spans tile them in order and agree with the counts.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for a part of the wrong dtype or shape, a span that is empty, starts before its part or
  /// ends after it, does not follow the previous span or starts at a negative time, or spans whose number or rows
  /// disagree with the description; [`IrError::Store`] if a spans table is not i64.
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

      // Walked on this thread: a span row costs a few integer comparisons with the row before it, far less than an
      // event or an extent row (which search the texts and the spans), and on a large recording this pass already
      // runs beside those two.
      for row in spans {
        let [p, start, rows, start_ns] = *row;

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

        // A known start is counted from the recording's start, so the only negative value is the "unknown" mark.
        if start_ns < NONE {
          return Err(invalid(format!(
            "stream {name} has a span {row:?} that starts at a negative time"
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

  /// Checks every event row, and that the events and event-texts tables have one row each per event.
  ///
  /// An event must have known codes, an earlier parent of a kind that may enclose it, texts the recording holds, and
  /// a word index and ordinal a writer could have stored.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for event and event-text tables of different lengths, or for the lowest row that
  /// [`check_event`](Self::check_event) refuses; [`IrError::Store`] if a table has the wrong dtype.
  fn check_events(&self) -> Result<(), IrError> {
    let events = self.events()?;
    let texts = self.event_texts()?;

    if texts.len() != events.len() {
      return Err(IrError::invalid(
        &self.dir,
        format!("{} events but {} event text rows", events.len(), texts.len()),
      ));
    }

    first_failure(events.len(), PARALLEL_ROWS, |row| {
      self.check_event(events, texts, row).err()
    })
    .map_or(Ok(()), Err)
  }

  /// Checks event `row` against the rows before it and the recording's texts.
  ///
  /// It reads its own row, its parent's and the row before it, never anything an earlier call left behind, so rows
  /// can be checked in any order.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an unknown timing, role or kind code, a parent that is not an earlier row or cannot
  /// enclose the event, a word that is not word-level, a text the recording lacks, or a word index or ordinal outside
  /// what a writer stores.
  fn check_event(
    &self,
    events: &[[i64; event::WIDTH]],
    texts: &[[u64; event_text::WIDTH]],
    row: usize,
  ) -> Result<(), IrError> {
    let invalid = |reason: String| IrError::invalid(&self.dir, reason);
    let (event, ids) = (&events[row], &texts[row]);

    if Timing::from_code(event[event::TIMING]).is_none() || Role::from_code(event[event::ROLE]).is_none() {
      return Err(invalid(format!(
        "event {row} has timing {} or role {}",
        event[event::TIMING],
        event[event::ROLE]
      )));
    }

    let Some(kind) = EventKind::from_code(event[event::KIND]) else {
      return Err(invalid(format!("event {row} has kind {}", event[event::KIND])));
    };

    let parent = event[event::PARENT];

    if parent != NONE && !(0..to_i64(row as u64)).contains(&parent) {
      return Err(invalid(format!("event {row} has parent {parent}, not an earlier row")));
    }

    // The parent is an earlier row (checked just above), so this index is in bounds.
    let enclosing = usize::try_from(parent)
      .ok()
      .and_then(|p| EventKind::from_code(events[p][event::KIND]));

    if !parent_fits(kind, enclosing) {
      return Err(invalid(format!(
        "event {row}: a {} cannot sit under {enclosing:?}",
        kind.name()
      )));
    }

    // A sentence's words and fixations name its text row after row, and a word's fixations name the word. The row
    // before answers for an id it names too (its own check looked the id up, or the row before it did), so only an
    // id that differs from the previous row's is searched for: one search per id, not one or two per row.
    let previous = row
      .checked_sub(1)
      .map_or([NO_TEXT; event_text::WIDTH], |before| texts[before]);

    let (text, word) = (ids[event_text::TEXT], ids[event_text::WORD]);

    let word_held = word == NO_TEXT
      || word == previous[event_text::WORD]
      || match self.texts.level(ContentId(word)) {
        Some(Level::Word) => true,
        Some(_) => {
          return Err(invalid(format!(
            "event {row} names a word that is not a word-level text"
          )));
        }
        None => false,
      };

    let text_held = text == NO_TEXT || text == previous[event_text::TEXT] || self.texts.contains(ContentId(text));

    if let Some(id) = [(text, text_held), (word, word_held)]
      .into_iter()
      .find_map(|(id, held)| (!held).then_some(id))
    {
      return Err(invalid(format!(
        "event {row} names text {id:016x}, which the recording lacks"
      )));
    }

    // A writer takes both as `u32`, so nothing outside that range was ever written.
    let (word_index, ordinal) = (event[event::WORD_INDEX], event[event::ORDINAL]);
    let stored = 0..=i64::from(u32::MAX);

    if (word_index != NONE && !stored.contains(&word_index)) || !stored.contains(&ordinal) {
      return Err(invalid(format!(
        "event {row} has word index {word_index} or ordinal {ordinal}, outside what a writer stores"
      )));
    }

    Ok(())
  }

  /// Checks that extents lie in their spans, features have one f32 row per event, and the counts are the tables'.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for an extent that names no event or stream or span or leaves its span (the lowest such
  /// row), a features table that is not f32 of `events x features`, or counts in
  /// [`RECORDING_JSON`](crate::layout::RECORDING_JSON) that differ from the tables'; [`IrError::Store`] if a table has
  /// the wrong dtype.
  fn check_extents_and_counts(&self) -> Result<(), IrError> {
    let invalid = |reason: String| IrError::invalid(&self.dir, reason);
    let events = self.events()?;
    let extents = self.extents()?;
    let event_rows = to_i64(events.len() as u64);

    // Viewed once per stream rather than once per extent row.
    let spans = (0..self.streams.len())
      .map(|stream| self.spans(stream))
      .collect::<Result<Vec<_>, _>>()?;

    let refused = first_failure(extents.len(), PARALLEL_ROWS, |index| {
      let row = &extents[index];
      let [event, stream, span, onset, duration] = *row;

      let span_rows = usize::try_from(stream)
        .ok()
        .and_then(|stream| spans.get(stream))
        .and_then(|spans| usize::try_from(span).ok().and_then(|span| spans.get(span)))
        .map(|row| row[span::ROWS]);

      let fits = span_rows.is_some_and(|rows| fits_in(onset, duration, rows));

      (!(0..event_rows).contains(&event) || !fits)
        .then(|| invalid(format!("extent {row:?} names no event or leaves its span")))
    });

    if let Some(error) = refused {
      return Err(error);
    }

    // The dtype as well as the shape: an accessor must not be the first to find a table it cannot view.
    if let Some(features) = &self.features
      && (features.dtype() != Dtype::F32 || features.shape() != [events.len() as u64, self.meta.features.len() as u64])
    {
      return Err(invalid(format!(
        "features are {:?} of shape {:?}, expected f32 ({}, {})",
        features.dtype(),
        features.shape(),
        events.len(),
        self.meta.features.len()
      )));
    }

    // The description's counts are what the tables hold, so a summary read from recording.json alone is true.
    let counted = RecordingCounts::of(events, extents.len(), &self.texts);

    if counted != self.meta.counts {
      return Err(invalid(format!(
        "recording.json counts {:?}, the tables {counted:?}",
        self.meta.counts
      )));
    }

    Ok(())
  }
}
