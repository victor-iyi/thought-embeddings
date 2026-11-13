//! Writes a recording's streams: the `eeg` stream from L2's EEG columns, and the `gaze` stream from the eye-tracking
//! column at the rate measured from its time values.
//!
//! A single-precision column is adopted whole, with its hash. A double-precision one is rounded to `f32` a batch of
//! runs at a time: the batch is converted on every core into one buffer, then written run by run, in order, so the
//! recording's bytes do not depend on the number of threads.

#[cfg(test)]
mod tests;

use std::ops::Range;

use rayon::prelude::*;
use the_adapter::IngestError;
use the_adapter::samples::{Precision, RoundingLoss, as_f32_le, fill_f32_le, rounding_loss_column};
use the_ir::{RecordingWriter, SpanId, StreamId, StreamKind};
use the_store::Cancel;

use super::plan::Plan;
use super::{Streams, count};
use crate::zuco::adapter::Corpus;
use crate::zuco::l2::L2File;
use crate::zuco::layout::{self, ET_CHANNELS, segment, sentence};

// 8 MiB of `f32`. Short runs share a batch, so the conversion has pieces for every core; a run is never split, since
// each run is one span.
/// The most values converted per batch: the conversion buffer holds at most this many, or one run when a run is
/// longer.
const BATCH_VALUES: usize = 2 << 20;

/// Values converted per task: large enough that a task outweighs its hand-off to another thread.
const TASK_VALUES: usize = 64 << 10;

/// Tasks a batch holds for each thread of the pool: a few, so a thread that finishes early finds another to take.
const TASKS_PER_THREAD: usize = 4;

// A batch larger than the pool can work on at once buys no speed and holds memory for as long as the lowering runs.
// Most units of a build are lowered on a pool of one thread, where a batch is then 1 MiB of `f32` and not 8.
/// Values converted per batch on the current rayon pool: [`TASKS_PER_THREAD`] tasks for each of its threads, and at
/// most [`BATCH_VALUES`].
///
/// What is written does not depend on it: runs are appended one by one whatever batch converted them.
fn batch_values() -> usize {
  rayon::current_num_threads()
    .saturating_mul(TASKS_PER_THREAD * TASK_VALUES)
    .min(BATCH_VALUES)
}

/// The batches a list of runs is converted in: consecutive runs, as many whole ones as hold at most `limit` values
/// together, and at least one (a run longer than `limit` is a batch of its own).
fn batches(lengths: &[usize], limit: usize) -> Vec<Range<usize>> {
  let mut batches = Vec::new();
  let (mut start, mut held) = (0, 0_usize);

  for (run, &length) in lengths.iter().enumerate() {
    if run > start && held.saturating_add(length) > limit {
      batches.push(start..run);
      (start, held) = (run, 0);
    }

    held = held.saturating_add(length);
  }

  if start < lengths.len() {
    batches.push(start..lengths.len());
  }

  batches
}

// Single samples are `f32` as they lie in the mapped column, so a run of them is appended from where it is; only a
// run that does not start on an `f32` boundary is copied. Doubles must be rounded, which is the work worth sharing
// out: a batch of runs is converted into one buffer on every core, then appended run by run.
/// Appends each of `runs` (little-endian samples of `precision`) to `stream` as one span, in order.
///
/// Single-precision runs are appended as they are, with no copy when they are aligned. Double-precision runs are
/// converted to `f32` through `scratch`, at most `limit` values at a time (or one run). `cancel` is polled once per
/// single-precision run, or once per batch of double-precision ones.
fn append_runs(
  writer: &mut RecordingWriter,
  stream: StreamId,
  runs: &[&[u8]],
  precision: Precision,
  (scratch, limit): (&mut Vec<f32>, usize),
  cancel: &Cancel,
) -> Result<Vec<SpanId>, IngestError> {
  if precision == Precision::Single {
    return runs
      .iter()
      .map(|bytes| {
        cancel.check()?;

        Ok(writer.append_span(stream, as_f32_le(bytes, precision, scratch), None)?)
      })
      .collect();
  }

  let lengths: Vec<usize> = runs.iter().map(|bytes| bytes.len() / precision.bytes()).collect();
  let mut spans = Vec::with_capacity(runs.len());

  for batch in batches(&lengths, limit) {
    cancel.check()?;

    let values: usize = lengths[batch.clone()].iter().sum();

    // Grown, never shrunk or cleared: every value of the batch is overwritten below.
    if scratch.len() < values {
      scratch.resize(values, 0.0);
    }

    let mut pieces = Vec::new();
    let mut rest = &mut scratch[..values];

    for run in batch.clone() {
      let (out, tail) = std::mem::take(&mut rest).split_at_mut(lengths[run]);
      rest = tail;

      pieces.extend(
        runs[run]
          .chunks(TASK_VALUES * precision.bytes())
          .zip(out.chunks_mut(TASK_VALUES)),
      );
    }

    // Each value depends on its own bytes alone, so the pieces can be filled in any order.
    pieces
      .into_par_iter()
      .for_each(|(bytes, out)| fill_f32_le(bytes, precision, out));

    let mut at = 0;

    // Written one run after another: the part's rows are in span order.
    for run in batch {
      spans.push(writer.append_span(stream, &scratch[at..at + lengths[run]], None)?);
      at += lengths[run];
    }
  }

  Ok(spans)
}

/// Adds the runs `rows` (start, count) of the L2 sample column `column` to `stream`; returns their spans, in order.
///
/// A single-precision column is adopted whole as one part, reusing its hash when `l2` came from the store. A
/// double-precision one is rounded to `f32` through `scratch`, run by run, and appended. `cancel` is polled before
/// the adoption, or once per batch of runs.
fn add_spans(
  writer: &mut RecordingWriter,
  stream: StreamId,
  l2: &L2File,
  column: &str,
  rows: &[(u64, u64)],
  scratch: &mut Vec<f32>,
  cancel: &Cancel,
) -> Result<Vec<SpanId>, IngestError> {
  if l2.precision() == Precision::Single {
    cancel.check()?;

    let part = writer.adopt_part(stream, &l2.dir().join(column), l2.entry(column))?;

    return rows
      .iter()
      .map(|&(start, count)| Ok(writer.add_span(stream, part, start, count, None)?))
      .collect();
  }

  let runs = rows
    .iter()
    .map(|&(start, count)| match column {
      layout::EEG => l2.eeg_bytes(start, count),
      layout::EEG_OWN => l2.eeg_own_bytes(start, count),
      layout::EEG_PREFIX => l2.eeg_prefix_bytes(start, count),
      _ => l2.et_bytes(start, count),
    })
    .collect::<Result<Vec<&[u8]>, _>>()?;

  append_runs(writer, stream, &runs, l2.precision(), (scratch, batch_values()), cancel)
}

/// Writes the `eeg` stream into `writer`: the sentence buffers, own segments and whole prefix slices of `l2`, each
/// L2 column a part ([`add_spans`]).
///
/// Records in `streams` the stream (if any EEG exists), each sentence's span and each own or prefix segment's span.
/// `scratch` converts double runs. `cancel` is polled as [`add_spans`] does.
pub(super) fn write_eeg(
  writer: &mut RecordingWriter,
  corpus: &Corpus,
  l2: &L2File,
  plan: &Plan<'_>,
  streams: &mut Streams,
  scratch: &mut Vec<f32>,
  cancel: &Cancel,
) -> Result<(), IngestError> {
  let sentence_rows = l2.sentences();
  let has_raw = |row: &[u64; sentence::WIDTH]| row[sentence::HAS_RAW] == 1 && row[sentence::ROWS] > 0;

  let raw: Vec<usize> = (0..sentence_rows.len())
    .filter(|&s| has_raw(&sentence_rows[s]))
    .collect();

  if raw.is_empty() && plan.own.is_empty() && plan.prefix.is_empty() {
    return Ok(());
  }

  let eeg = writer.add_stream(
    "eeg",
    StreamKind::Neural,
    corpus.eeg_rate_hz,
    corpus.eeg_rate_source,
    (corpus.montage)()?,
  )?;

  // Spans of a part come in row order, and parts in order: buffers, own segments, then prefix slices.
  if !raw.is_empty() {
    let runs: Vec<(u64, u64)> = raw
      .iter()
      .map(|&s| (sentence_rows[s][sentence::EEG_START], sentence_rows[s][sentence::ROWS]))
      .collect();

    let spans = add_spans(writer, eeg, l2, layout::EEG, &runs, scratch, cancel)?;

    for (s, span) in raw.into_iter().zip(spans) {
      streams.sentence_spans[s] = Some(span);
    }
  }

  if !plan.own.is_empty() {
    let runs: Vec<(u64, u64)> = plan
      .own
      .iter()
      .map(|&r| {
        (
          count(plan.row(r), segment::OWN_START),
          count(plan.row(r), segment::OWN_ROWS),
        )
      })
      .collect();

    let spans = add_spans(writer, eeg, l2, layout::EEG_OWN, &runs, scratch, cancel)?;

    for (&r, span) in plan.own.iter().zip(spans) {
      streams.segment_spans[r] = Some(span);
    }
  }

  if !plan.prefix.is_empty() {
    let runs: Vec<(u64, u64)> = plan
      .prefix
      .iter()
      .map(|&r| {
        let row = plan.row(r);

        (
          count(row, segment::PREFIX_START),
          count(row, segment::ROWS_IN) + count(row, segment::OWN_ROWS),
        )
      })
      .collect();

    let spans = add_spans(writer, eeg, l2, layout::EEG_PREFIX, &runs, scratch, cancel)?;

    for (&r, span) in plan.prefix.iter().zip(spans) {
      streams.segment_spans[r] = Some(span);
    }
  }

  streams.eeg = Some(eeg);

  Ok(())
}

/// What one pass over the eye-tracking time column finds.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct GazeScan {
  /// The tracker's rate: (rate in Hz, median step in ms, steps), or `None` when no segment has two samples or the
  /// median step is not positive and finite.
  pub(super) rate: Option<(f64, f64, usize)>,
  /// What rounding the time column's doubles to `f32` changes; nothing for a single-precision file.
  pub(super) time_loss: RoundingLoss,
}

/// Segments scanned per task: a fixation's samples are few, so a task takes many segments to outweigh its hand-off
/// to another thread.
const SCAN_SEGMENTS: usize = 256;

/// Writes the steps between the consecutive times of one segment's eye-tracking samples `bytes` (rows of
/// `precision`) into `steps`, at full precision; returns what rounding each time to `f32` loses (nothing for
/// singles).
fn time_steps(bytes: &[u8], precision: Precision, steps: &mut [f64]) -> RoundingLoss {
  let row_bytes = ET_CHANNELS * precision.bytes();

  // The time column, at full precision: a double's step is not rounded before it is measured.
  let times = bytes.chunks_exact(row_bytes).map(|sample| match precision {
    Precision::Single => sample
      .first_chunk()
      .map_or(0.0, |&time| f64::from(f32::from_le_bytes(time))),
    Precision::Double => sample.first_chunk().map_or(0.0, |&time| f64::from_le_bytes(time)),
  });

  // A segment of n samples has n - 1 steps: each time is paired with the one after it.
  for (step, (previous, time)) in steps.iter_mut().zip(times.clone().zip(times.skip(1))) {
    *step = time - previous;
  }

  // One scan of the whole segment's time column, where a call per sample would pay a call for one value.
  match precision {
    Precision::Single => RoundingLoss::default(),
    Precision::Double => rounding_loss_column(bytes, row_bytes, 0),
  }
}

/// Scans the time column of the eye-tracking segments of `plan` once: measures the tracker's rate from the steps
/// within each segment (never across two) at full precision, and for a double-precision file what rounding each
/// time to `f32` loses.
///
/// The segments are scanned side by side, each writing its steps into its own stretch of one buffer. The median does
/// not depend on the steps' order, and the loss is a count and a maximum, so the result is the same for any number
/// of threads.
pub(super) fn scan_gaze(l2: &L2File, plan: &Plan<'_>) -> Result<GazeScan, IngestError> {
  let precision = l2.precision();

  let columns = plan
    .et
    .iter()
    .map(|&r| {
      let row = plan.row(r);

      l2.et_bytes(count(row, segment::ET_START), count(row, segment::ET_ROWS))
    })
    .collect::<Result<Vec<&[u8]>, _>>()?;

  // A segment of n samples has n - 1 steps.
  let in_segment = |bytes: &[u8]| (bytes.len() / (ET_CHANNELS * precision.bytes())).saturating_sub(1);
  let mut steps = vec![0.0; columns.iter().copied().map(in_segment).sum()];
  let mut pieces = Vec::with_capacity(columns.len());
  let mut rest = steps.as_mut_slice();

  for bytes in columns {
    let (piece, tail) = std::mem::take(&mut rest).split_at_mut(in_segment(bytes));
    rest = tail;
    pieces.push((bytes, piece));
  }

  let time_loss = pieces
    .into_par_iter()
    .with_min_len(SCAN_SEGMENTS)
    .map(|(bytes, piece)| time_steps(bytes, precision, piece))
    .reduce(RoundingLoss::default, |a, b| RoundingLoss {
      changed: a.changed + b.changed,
      max_abs: a.max_abs.max(b.max_abs),
    });

  let mut scan = GazeScan { rate: None, time_loss };

  if steps.is_empty() {
    return Ok(scan);
  }

  let middle = steps.len() / 2;
  let (_, &mut median, _) = steps.select_nth_unstable_by(middle, f64::total_cmp);
  scan.rate = (median.is_finite() && median > 0.0).then(|| (1000.0 / median, median, steps.len()));

  Ok(scan)
}

/// The eye tracker's four channels, in `rawET` row order: time (ms), gaze x and y (pixels) and pupil (arbitrary).
fn gaze_montage() -> the_ir::Montage {
  let channel = |name: &str, kind, unit| the_ir::Channel {
    name: name.to_owned(),
    kind,
    unit,
    position: None,
    orientation: None,
    status: the_ir::ChannelStatus::Good,
  };

  the_ir::Montage {
    name: "ZuCo eye tracking (rawET rows)".to_owned(),
    frame: None,
    provenance: None,
    positions_source: "eye-tracker channels have no electrode position".to_owned(),
    reference: None,
    channels: vec![
      channel("time", the_ir::ChannelKind::Time, the_ir::Unit::Millisecond),
      channel("gaze_x", the_ir::ChannelKind::GazeX, the_ir::Unit::Pixel),
      channel("gaze_y", the_ir::ChannelKind::GazeY, the_ir::Unit::Pixel),
      channel("pupil", the_ir::ChannelKind::Pupil, the_ir::Unit::Arbitrary),
    ],
  }
}

// L2 writes segments one after another, so an overlap would be new; it is reassembled into a written part rather
// than refused.
/// Writes the `gaze` stream into `writer` at `rate` (Hz, median step in ms, steps): `et.npy` of `l2` as one part
/// ([`add_spans`]), with one span per eye-tracking segment of `plan`, by start.
///
/// Records the stream and each segment's span in `streams`. A segment overlapping an earlier one is copied into a
/// part of its own, converted through `scratch`. `cancel` is polled as [`add_spans`] does.
pub(super) fn write_gaze(
  writer: &mut RecordingWriter,
  l2: &L2File,
  plan: &Plan<'_>,
  (rate, median, steps): (f64, f64, usize),
  streams: &mut Streams,
  scratch: &mut Vec<f32>,
  cancel: &Cancel,
) -> Result<(), IngestError> {
  let source = format!("measured: median step {median} ms over {steps} steps of the eye-tracking time column");
  let gaze = writer.add_stream("gaze", StreamKind::Gaze, rate, &source, gaze_montage())?;
  let mut end = 0;
  let (mut placed, mut overlapping) = (Vec::new(), Vec::new());

  for &r in &plan.et {
    let row = plan.row(r);
    let (start, rows) = (count(row, segment::ET_START), count(row, segment::ET_ROWS));

    if start < end {
      overlapping.push(r);
      continue;
    }

    placed.push((r, (start, rows)));
    end = start + rows;
  }

  let runs: Vec<(u64, u64)> = placed.iter().map(|&(_, run)| run).collect();
  let spans = add_spans(writer, gaze, l2, layout::ET, &runs, scratch, cancel)?;

  for (&(r, _), span) in placed.iter().zip(spans) {
    streams.gaze_spans[r] = Some(span);
  }

  let copies = overlapping
    .iter()
    .map(|&r| {
      let row = plan.row(r);

      l2.et_bytes(count(row, segment::ET_START), count(row, segment::ET_ROWS))
    })
    .collect::<Result<Vec<&[u8]>, _>>()?;

  let spans = append_runs(writer, gaze, &copies, l2.precision(), (scratch, batch_values()), cancel)?;

  for (r, span) in overlapping.into_iter().zip(spans) {
    streams.gaze_spans[r] = Some(span);
  }

  streams.gaze = Some(gaze);

  Ok(())
}
