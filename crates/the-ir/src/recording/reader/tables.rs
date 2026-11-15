//! The row tables of an opened recording: events, event texts, extents, features and texts.

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use super::Recording;
use crate::error::IrError;
use crate::layout::{EVENT_TEXTS, EVENTS, EXTENTS, StreamKind, event, event_text, extent};
use crate::tables::{PARALLEL_ROWS, typed};
use crate::text::TextTable;

impl Recording {
  /// The events table, columns in [`event`], parents before children.
  ///
  /// See the [`Recording`] example.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] or [`IrError::Store`] if the table has the wrong shape or dtype, which
  /// [`open`](Self::open) has already ruled out.
  pub fn events(&self) -> Result<&[[i64; event::WIDTH]], IrError> {
    typed(&self.dir, EVENTS, &self.events)
  }

  /// The event texts table, columns in [`event_text`], row for row with [`events`](Self::events).
  ///
  /// See the [`Recording`] example.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] or [`IrError::Store`] if the table has the wrong shape or dtype, which
  /// [`open`](Self::open) has already ruled out.
  pub fn event_texts(&self) -> Result<&[[u64; event_text::WIDTH]], IrError> {
    typed(&self.dir, EVENT_TEXTS, &self.event_texts)
  }

  /// The extents table, columns in [`extent`].
  ///
  /// See the [`Recording`] example.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] or [`IrError::Store`] if the table has the wrong shape or dtype, which
  /// [`open`](Self::open) has already ruled out.
  pub fn extents(&self) -> Result<&[[i64; extent::WIDTH]], IrError> {
    typed(&self.dir, EXTENTS, &self.extents)
  }

  /// Feature values, `events x features` row-major, or `None` when the recording declares none.
  ///
  /// See the [`Recording`] example.
  ///
  /// # Errors
  ///
  /// [`IrError::Store`] if the table is not f32, which [`open`](Self::open) has already ruled out.
  pub fn features(&self) -> Result<Option<&[f32]>, IrError> {
    self
      .features
      .as_ref()
      .map(|npy| npy.as_slice().map_err(IrError::from))
      .transpose()
  }

  /// Every text the recording's events name, looked up in place in the mapped text files.
  ///
  /// See the [`Recording`] example.
  #[must_use]
  pub fn texts(&self) -> &TextTable {
    &self.texts
  }

  /// For each event, in row order, whether it has samples in a neural stream.
  ///
  /// An event has them when one of its extents lies in a stream of [`StreamKind::Neural`]. The dataset builder counts
  /// capabilities and shared stimuli by this answer; any other reader that needs it should call this, not rebuild it.
  ///
  /// A recording with many extents is read on every core; the answer does not depend on the number of threads.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] or [`IrError::Store`] if a table has the wrong shape or dtype, which [`open`](Self::open)
  /// has already ruled out.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Event, EventKind, StreamKind};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let mut writer = the_ir::testing::writer(dir.path())?;
  /// let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", the_ir::testing::eeg(2, false))?;
  /// let gaze = writer.add_stream("gaze", StreamKind::Gaze, 60.0, "header", the_ir::testing::gaze())?;
  /// let eeg_span = writer.append_span(eeg, &[0.0; 2 * 4], None)?;
  /// let gaze_span = writer.append_span(gaze, &[0.0; 2 * 4], None)?;
  ///
  /// let seen = writer.add_event(Event::new(EventKind::Trial))?;
  /// writer.add_extent(seen, eeg, eeg_span, 0, 4)?;
  /// let watched = writer.add_event(Event::new(EventKind::Trial))?;
  /// writer.add_extent(watched, gaze, gaze_span, 0, 4)?;
  /// writer.add_event(Event::new(EventKind::Trial))?;
  /// writer.finish()?;
  ///
  /// let recording = the_ir::Recording::open(dir.path())?;
  /// assert_eq!(recording.neural_events()?, [true, false, false], "gaze samples are not neural");
  /// # Ok(())
  /// # }
  /// ```
  pub fn neural_events(&self) -> Result<Vec<bool>, IrError> {
    // Indexed by an extent's stream column.
    let neural: Vec<bool> = self
      .meta
      .streams
      .iter()
      .map(|stream| stream.kind == StreamKind::Neural)
      .collect();

    let (events, extents) = (self.events()?.len(), self.extents()?);

    // `open` checked that every extent names a stream and an event of this recording, so both lookups find one.
    let in_neural = |row: &[i64; extent::WIDTH]| neural.get(extent::stream(row)).is_some_and(|&neural| neural);

    // A short table stays on the calling thread: a row is two lookups and a store.
    if extents.len() < PARALLEL_ROWS {
      let mut flags = vec![false; events];

      for row in extents.iter().filter(|row| in_neural(row)) {
        if let Some(flag) = flags.get_mut(extent::event(row)) {
          *flag = true;
        }
      }

      return Ok(flags);
    }

    // A long one is read on every core. A flag is only ever set, never cleared, so the extents can set them in any
    // order and from any thread: the answer is the same as the loop above gives.
    let flags: Vec<AtomicBool> = std::iter::repeat_with(|| AtomicBool::new(false)).take(events).collect();

    extents
      .par_iter()
      .with_min_len(PARALLEL_ROWS)
      .filter(|row| in_neural(row))
      .for_each(|row| {
        if let Some(flag) = flags.get(extent::event(row)) {
          flag.store(true, Ordering::Relaxed);
        }
      });

    Ok(flags.into_iter().map(AtomicBool::into_inner).collect())
  }
}
