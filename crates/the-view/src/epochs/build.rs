//! Building the epochs artifact: each recording's candidate segments, the policy and window applied to each
//! group of anchors, and the tables written in index order.

use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use the_ir::layout::{NONE, event, extent, span};
use the_ir::{EventKind, Recording};
use the_store::{Cancel, FileEntry, NpyWriter};

use super::placement::{Placement, Placer};
use super::spec::{Containment, Epoch, EpochReport, Policy, onset_window};
use super::{EPOCHS, OUTSIDE, RECORDINGS, REPORT, SEGMENTS, epoch, recording, segment};
use crate::batch::in_batches;
use crate::error::ViewError;
use crate::json::write_json;
use crate::table::{at, code};

/// One candidate segment: an anchor's extent in the stream, before the policy and window apply.
#[derive(Debug, Clone, Copy)]
pub(super) struct Candidate {
  /// The group event's row: the anchor's parent, or the anchor itself when it has none or is a word.
  pub(super) group: i64,
  /// The anchor's ordinal among its siblings.
  pub(super) ordinal: i64,
  /// The anchor's event row.
  pub(super) event: i64,
  /// The extent's row in the extents table: an anchor's several extents read in this order.
  pub(super) table: i64,
  /// The span's row.
  pub(super) span: i64,
  /// The first row, counted from the span's start.
  pub(super) onset: i64,
  /// The extent's rows.
  pub(super) duration: i64,
  /// Whether the anchor is grouped under its parent. It keeps a parentless anchor apart from anchors nested in it (a
  /// block trial and the trials it holds), which share its row as `group`.
  pub(super) nested: bool,
  /// Whether an extent of the anchor lies outside its ancestors': an anchor goes whole, so every candidate of one
  /// carries the same flag.
  pub(super) flagged: bool,
  /// Where the extent lies relative to its ancestors' extents.
  pub(super) placement: Placement,
}

impl Candidate {
  /// The group the candidate belongs to.
  fn key(&self) -> (i64, bool) {
    (self.group, self.nested)
  }
}

/// Epochs as they are built, before they are numbered within the dataset: a run of consecutive groups' epochs, their
/// segments, and the flagged segments, with segment rows counted from the run's first.
#[derive(Debug, Default)]
pub(super) struct Rows {
  /// The epoch rows, their recording unset and their first segment counted within these rows.
  pub(super) epochs: Vec<[i64; epoch::WIDTH]>,
  /// The segment rows.
  pub(super) segments: Vec<[i64; segment::WIDTH]>,
  /// The flagged segments, as rows of `segments`, rising.
  pub(super) outside: Vec<i64>,
  /// Groups of anchors seen.
  pub(super) groups: u64,
  /// Epochs a window refused.
  pub(super) refused: u64,
}

/// One recording's epochs before they are appended to the dataset's tables: runs of rows, in order, and the report.
type Local = (Vec<Rows>, EpochReport);

/// Every extent of an `anchor` event in the recording's stream number `stream`, with its group and placement; on all
/// cores.
///
/// The candidates are sorted as the epochs will be, an anchor's several extents in table order. Every candidate of
/// an anchor that has an extent outside is flagged.
///
/// # Errors
///
/// [`ViewError::Ir`] if a table does not read.
fn candidates(recording: &Recording, stream: usize, anchor: EventKind) -> Result<Vec<Candidate>, ViewError> {
  let events = recording.events()?;
  let (anchor, stream) = (anchor.code(), code(stream));

  let in_stream: Vec<(usize, &[i64; extent::WIDTH])> = recording
    .extents()?
    .par_iter()
    .enumerate()
    .filter(|(_, row)| row[extent::STREAM] == stream)
    .collect();

  let placer = Placer::new(events, &in_stream, anchor);

  // A word (or word onset) is one word of its sentence, not a repeat of it: it is its own group, so a policy never
  // picks one word of a sentence, and the group's text and word index are the word's own.
  let own_group = matches!(
    EventKind::from_code(anchor),
    Some(EventKind::Word | EventKind::WordOnset)
  );

  let mut found: Vec<Candidate> = in_stream
    .par_iter()
    .filter_map(|&(table, row)| {
      // `Recording::open` checked every extent's event, so this indexes without a check.
      let anchor_row = &events[extent::event(row)];
      let parent = if own_group { NONE } else { anchor_row[event::PARENT] };

      (anchor_row[event::KIND] == anchor).then(|| Candidate {
        group: if parent == NONE { row[extent::EVENT] } else { parent },
        ordinal: anchor_row[event::ORDINAL],
        event: row[extent::EVENT],
        table: code(table),
        span: row[extent::SPAN],
        onset: row[extent::ONSET],
        duration: row[extent::DURATION],
        nested: parent != NONE,
        flagged: false,
        placement: placer.place(row),
      })
    })
    .collect();

  // Unique per extent (its table row), so an unstable sort gives one order; an anchor's extents in table order.
  found.par_sort_unstable_by_key(|c| (c.group, c.nested, c.ordinal, c.event, c.table));

  // An anchor's group, nesting and ordinal are its event's, so the sort left each anchor's candidates side by side:
  // one extent outside flags them all, with no list of flagged anchors to build or search.
  found.par_chunk_by_mut(|a, b| a.event == b.event).for_each(|anchor| {
    if anchor.iter().any(|c| c.placement == Placement::Outside) {
      for c in anchor {
        c.flagged = true;
      }
    }
  });

  Ok(found)
}

/// Appends to `out` the epoch `member` gives: every extent of its anchors, or under a window each anchor's first
/// extent moved and cut to the window. An epoch whose window leaves its span is refused whole and counted.
///
/// # Arguments
///
/// * `member` - the epoch's candidates, sorted: one anchor's, or under [`Policy::Concat`] a whole group's.
/// * `window` - the onset window in rows, or `None` for extents.
fn epoch_of(member: &[Candidate], window: Option<(i64, i64)>, spans: &[[i64; span::WIDTH]], out: &mut Rows) {
  let (first, flagged) = (out.segments.len(), out.outside.len());

  for anchor in member.chunk_by(|a, b| a.event == b.event) {
    // A window is locked to an anchor's onset: its first extent's, the only one a window is cut around.
    let taken = if window.is_some() { &anchor[..1] } else { anchor };

    for c in taken {
      let located = spans[at(c.span)];
      let (onset, rows) = window.map_or((c.onset, c.duration), |(start, rows)| (c.onset + start, rows));

      if onset < 0 || onset + rows > located[span::ROWS] {
        out.refused += 1;
        out.segments.truncate(first);
        out.outside.truncate(flagged);

        return;
      }

      // Every segment of an anchor with an extent outside is listed, not only that extent's.
      if c.flagged {
        out.outside.push(code(out.segments.len()));
      }

      out
        .segments
        .push([c.event, c.span, located[span::PART], located[span::START] + onset, rows]);
    }
  }

  let total: i64 = out.segments[first..].iter().map(|row| row[segment::ROWS]).sum();

  out
    .epochs
    .push([0, member[0].group, code(first), code(out.segments.len() - first), total]);
}

/// Appends to `out` the epochs one group of anchors gives under `policy`. An anchor is every extent it has in the
/// stream (normally one), so the policies choose among anchors, never among one anchor's extents.
///
/// # Arguments
///
/// * `group` - the group's candidates, sorted.
/// * `window` - the onset window in rows, or `None` for extents.
pub(super) fn choose(
  group: &[Candidate],
  policy: Policy,
  window: Option<(i64, i64)>,
  spans: &[[i64; span::WIDTH]],
  out: &mut Rows,
) {
  out.groups += 1;

  let mut anchors = group.chunk_by(|a, b| a.event == b.event);

  match policy {
    Policy::All => anchors.for_each(|anchor| epoch_of(anchor, window, spans, out)),
    Policy::First => {
      if let Some(anchor) = anchors.next() {
        epoch_of(anchor, window, spans, out);
      }
    }
    Policy::Largest => {
      // The first of the anchors with the most rows: a later one replaces it only with more.
      let largest = anchors
        .map(|anchor| (anchor, anchor.iter().map(|c| c.duration).sum::<i64>()))
        .reduce(|best, next| if next.1 > best.1 { next } else { best });

      if let Some((anchor, _)) = largest {
        epoch_of(anchor, window, spans, out);
      }
    }
    Policy::Concat => epoch_of(group, window, spans, out),
  }
}

/// One recording's epochs under `spec`, as runs of rows numbered within themselves; groups on all cores.
///
/// # Errors
///
/// [`ViewError::Request`] for an empty window or one outside an epoched release's, [`ViewError::Ir`] if a table
/// does not read.
fn local(recording: &Recording, spec: &Epoch) -> Result<Local, ViewError> {
  let anchor = spec.anchor.code();

  let mut report = EpochReport {
    anchors: recording
      .events()?
      .par_iter()
      .filter(|row| row[event::KIND] == anchor)
      .count() as u64,
    ..EpochReport::default()
  };

  let Some(stream) = recording.stream_index(&spec.stream) else {
    return Ok((Vec::new(), report));
  };

  report.has_stream = true;

  let window = onset_window(spec, recording.meta().form, recording.streams()[stream].meta.rate_hz)?;
  let spans = recording.spans(stream)?;
  let mut candidates = candidates(recording, stream, spec.anchor)?;

  // An anchor's candidates lie side by side, so the anchors with samples are the changes of event along them.
  let changes = candidates
    .par_windows(2)
    .filter(|pair| pair[0].event != pair[1].event)
    .count();

  report.anchors_with_samples = (changes + usize::from(!candidates.is_empty())) as u64;

  (report.outside, report.unchecked) = candidates
    .par_iter()
    .map(|c| {
      (
        u64::from(c.placement == Placement::Outside),
        u64::from(c.placement == Placement::Unchecked),
      )
    })
    .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));

  // An anchor goes whole: one extent outside excludes all of its extents, or, kept, lists all of its segments.
  if spec.containment == Containment::Exclude && report.outside > 0 {
    // In place and in order: one pass that moves each kept candidate down, with no second vector.
    candidates.retain(|c| !c.flagged);
  }

  // Each core appends its consecutive groups' epochs to one run of rows: no vector per group or per epoch. Runs come
  // back in group order however the groups were shared out, so the rows laid end to end are the same on any number
  // of threads.
  let runs: Vec<Rows> = candidates
    .par_chunk_by(|a, b| a.key() == b.key())
    .fold(Rows::default, |mut rows, group| {
      choose(group, spec.policy, window, spans, &mut rows);

      rows
    })
    .collect();

  for rows in &runs {
    report.groups += rows.groups;
    report.refused_window += rows.refused;
    report.epochs += rows.epochs.len() as u64;
    report.segments += rows.segments.len() as u64;

    report.rows += rows
      .epochs
      .iter()
      .map(|row| row[epoch::ROWS])
      .sum::<i64>()
      .cast_unsigned();
  }

  Ok((runs, report))
}

/// Writes `spec`'s epochs of every recording (in index order) into `dir`, a bounded batch of recordings at a time.
///
/// # Arguments
///
/// * `recordings` - every recording of the dataset index, opened, in index order.
/// * `anchors` - how many anchor events each of `recordings` has, as the dataset index counts them: what sizes a
///   batch.
/// * `cancel` - polled before each batch and each recording.
/// * `dir` - an empty directory (a store producer's staging directory).
///
/// # Errors
///
/// [`ViewError::Request`] for an empty window or one outside an epoched release's, [`ViewError::Cancelled`] once
/// `cancel` fires, and [`ViewError::Ir`] or [`ViewError::Store`] if a table cannot be read or written.
pub(crate) fn write(
  recordings: &[Arc<Recording>],
  anchors: &[u64],
  spec: &Epoch,
  cancel: &Cancel,
  dir: &Path,
) -> Result<Vec<FileEntry>, ViewError> {
  let mut epochs_out = NpyWriter::<i64>::create(dir, EPOCHS, &[epoch::WIDTH as u64])?;
  let mut segments_out = NpyWriter::<i64>::create(dir, SEGMENTS, &[segment::WIDTH as u64])?;
  let mut outside_out = NpyWriter::<i64>::create(dir, OUTSIDE, &[])?;

  // Small, one entry per recording, so they are held and written at the end.
  let mut ranges: Vec<i64> = Vec::with_capacity(recordings.len() * recording::WIDTH);
  let mut reports = Vec::with_capacity(recordings.len());
  let (mut epoch_rows, mut segment_rows) = (0_usize, 0_usize);

  in_batches(
    anchors,
    cancel,
    |position| local(&recordings[position], spec),
    |position, (runs, report)| {
      let count: usize = runs.iter().map(|rows| rows.epochs.len()).sum();
      ranges.extend([code(epoch_rows), code(count)]);

      // Each run is numbered into the dataset's tables and written as it is: a recording's rows are never gathered
      // into one more vector.
      for mut rows in runs {
        let (position, first) = (code(position), code(segment_rows));

        rows
          .outside
          .par_iter_mut()
          .with_min_len(1 << 12)
          .for_each(|row| *row += first);

        rows.epochs.par_iter_mut().with_min_len(1 << 12).for_each(|row| {
          row[epoch::RECORDING] = position;
          row[epoch::FIRST] += first;
        });

        epochs_out.write(rows.epochs.as_flattened())?;
        segments_out.write(rows.segments.as_flattened())?;
        outside_out.write(&rows.outside)?;
        (epoch_rows, segment_rows) = (epoch_rows + rows.epochs.len(), segment_rows + rows.segments.len());
      }

      reports.push(report);

      Ok(())
    },
  )?;

  let entries = vec![
    epochs_out.finish()?,
    segments_out.finish()?,
    NpyWriter::write_array(
      dir,
      RECORDINGS,
      &[recordings.len() as u64, recording::WIDTH as u64],
      &ranges,
    )?,
    outside_out.finish()?,
  ];

  write_json(dir, REPORT, &reports)?;

  Ok(entries)
}
