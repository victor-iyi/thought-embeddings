//! Writes a recording's events: one per sentence, per word and per fixation, each fixation placed on its EEG and gaze
//! spans.

use the_adapter::IngestError;
use the_ir::{ContentId, Event, EventId, EventKind, Level, RecordingWriter};

use super::Streams;
use super::count;
use super::fields::{Fields, Sentence};
use super::plan::Plan;
use crate::zuco::dense;
use crate::zuco::l2::L2File;
use crate::zuco::layout::{SegmentKind, segment, sentence};

/// Writes sentence `s`'s event (with its EEG extent), then each of its words' events, measures and fixations.
///
/// `plan` gives each word's fixation slots, in cell order.
pub(super) fn write_sentence(
  writer: &mut RecordingWriter,
  l2: &L2File,
  fields: &Fields,
  streams: &Streams,
  plan: &Plan<'_>,
  s: usize,
  sentence: &Sentence,
) -> Result<(), IngestError> {
  let sentence_rows = l2.sentences();

  let text = sentence
    .text
    .as_deref()
    .map(|t| writer.text(Level::Sentence, t))
    .transpose()?;

  let event = writer.add_event(Event {
    text,
    ordinal: dense(s),
    ..Event::new(EventKind::Sentence)
  })?;

  if let (Some(eeg), Some(span)) = (streams.eeg, streams.sentence_spans[s]) {
    let rows = sentence_rows[s][sentence::ROWS];
    writer.add_extent(event, eeg, span, 0, rows)?;
  }

  for (w, word) in sentence.words.iter().enumerate() {
    let word_id: Option<ContentId> = word.text.as_deref().map(|t| writer.text(Level::Word, t)).transpose()?;

    let word_event = writer.add_event(Event {
      parent: Some(event),
      text,
      word_index: Some(dense(w)),
      word: word_id,
      ordinal: dense(w),
      ..Event::new(EventKind::Word)
    })?;

    for (column, &measure) in fields.measures.iter().enumerate() {
      if let Some(value) = word.measures[measure] {
        writer.set_feature(word_event, column, value)?;
      }
    }

    for &r in plan.fixations(s, w) {
      let row = plan.row(r);

      let fixation = writer.add_event(Event {
        parent: Some(word_event),
        text,
        word_index: Some(dense(w)),
        word: word_id,
        ordinal: u32::try_from(row[segment::CELL]).unwrap_or(u32::MAX),
        // ZuCo's fixations are measured by the EyeLink, synchronised to the EEG by EYE-EEG (error up to 2 ms).
        timing: the_ir::Timing::EyeTracker,
        ..Event::new(EventKind::Fixation)
      })?;

      place_fixation(writer, l2, streams, fixation, r, row, sentence_rows)?;
    }
  }

  Ok(())
}

/// Adds to event `fixation` the EEG extents of segment row `r` and its gaze extent, if the streams have them.
///
/// A slice is one view into its buffer sentence's span. A prefix slice is two extents: its head in that span, and
/// its tail in its own span. An own segment is its own span.
fn place_fixation(
  writer: &mut RecordingWriter,
  l2: &L2File,
  streams: &Streams,
  fixation: EventId,
  r: usize,
  row: &[i64; segment::WIDTH],
  sentence_rows: &[[u64; sentence::WIDTH]],
) -> Result<(), IngestError> {
  if let Some(eeg) = streams.eeg {
    match SegmentKind::from_code(row[segment::KIND]) {
      Some(kind @ (SegmentKind::Slice | SegmentKind::PrefixSlice)) => {
        let buffer = usize::try_from(row[segment::BUFFER]).unwrap_or(usize::MAX);

        let (Some(Some(span)), Some(buffer_row)) = (streams.sentence_spans.get(buffer), sentence_rows.get(buffer))
        else {
          return Err(l2.layout(format!("segment {r} slices sentence {buffer}, which has no EEG")));
        };

        let onset = count(row, segment::START)
          .checked_sub(buffer_row[sentence::EEG_START])
          .ok_or_else(|| l2.layout(format!("segment {r} starts before its buffer")))?;

        let head = count(row, segment::ROWS_IN);
        writer.add_extent(fixation, eeg, *span, onset, head)?;

        // A prefix slice's head is the end of its buffer (verified in L2), so it is placed there, where it was
        // recorded, and its tail in its own span, whose first rows repeat the head and are left unreferenced.
        if kind == SegmentKind::PrefixSlice {
          let own = streams
            .segment_span(r)
            .ok_or_else(|| l2.layout(format!("segment {r} has no span")))?;

          let rows = writer
            .span_rows(eeg, own)
            .ok_or_else(|| l2.layout(format!("prefix slice {r}'s own span is not in the eeg stream")))?;

          let tail = rows
            .checked_sub(head)
            .filter(|&tail| tail > 0)
            .ok_or_else(|| l2.layout(format!("prefix slice {r} has no tail past its {head}-row head")))?;

          writer.add_extent(fixation, eeg, own, head, tail)?;
        }
      }
      Some(SegmentKind::Own) => {
        let span = streams
          .segment_span(r)
          .ok_or_else(|| l2.layout(format!("segment {r} has no span")))?;

        let rows = writer.span_rows(eeg, span).unwrap_or(0);
        writer.add_extent(fixation, eeg, span, 0, rows)?;
      }
      Some(SegmentKind::Absent | SegmentKind::Other) | None => {}
    }
  }

  if let (Some(gaze), Some(span)) = (streams.gaze, streams.gaze_span(r)) {
    let rows = writer.span_rows(gaze, span).unwrap_or(0);
    writer.add_extent(fixation, gaze, span, 0, rows)?;
  }

  Ok(())
}
