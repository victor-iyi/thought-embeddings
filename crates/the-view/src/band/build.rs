//! [`Frame::band_power`]: every epoch's band power, computed a recording at a time and, within it, a bounded batch of
//! spans at a time, each (span, channel) on its own core.
//!
//! Sums are folded in a fixed order (span, then segment), so the bytes do not depend on the thread count.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use the_store::{FileEntry, NpyWriter, Recipe, producer};

use super::kernel::{self, Plan, Plans, Scratch, fft_len, tail};
use super::{BAND_POWER_VERSION, BAND_REPORT, BAND_ROWS, BAND_VALUES, BandPower, BandReport, Bands};
use crate::batch::batches;
use crate::epochs::{epoch, segment};
use crate::error::ViewError;
use crate::frame::{Frame, Source};
use crate::json::write_json;
use crate::produce::produce;
use crate::table::{at, code};

// A batch holds its spans' prepared rows (f32) and, per task, one channel padded to twice its length (f64); at 128
// channels a batch of this many rows holds 32 MiB of rows.
/// The rows a batch of spans may hold before it is closed.
const BATCH_ROWS: u64 = 1 << 16;

/// One epoch's segment inside a span: the epoch's place among its recording's epochs, the first row in the span,
/// the rows.
type Piece = (usize, usize, usize);

/// A span and the pieces of epochs it holds, in (epoch, row) order.
type SpanWork = (usize, Vec<Piece>);

/// Each span's runs of valid rows, as `[start, end)`.
type Runs = Vec<Vec<(usize, usize)>>;

/// Each span's pieces' runs: the run that holds a piece, or `None` for one that crosses a gap.
type Holders = Vec<Vec<Option<usize>>>;

/// One task: a span, a run of it, a channel.
type Task = (usize, usize, usize);

/// A span's rows read as the frame reads them: the kept channels, re-referenced, `rows x channels`, and each row's
/// validity.
struct Prepared {
  /// The rows.
  rows: Vec<f32>,
  /// Whether each row is valid.
  valid: Vec<bool>,
}

/// One epoch's running sums: per channel and band, its rows, and whether it has a gap.
#[derive(Default)]
struct EpochSums {
  /// `channels x bands`; empty until the epoch's first piece.
  values: Vec<f64>,
  /// The epoch's rows.
  rows: u64,
  /// Whether the epoch has a row with a gap.
  gap: bool,
}

// An epoch's sums exist from its first piece to its last, and are written and dropped as soon as every epoch before
// it is written too: what a recording holds is its unfinished epochs, not all of them. Only `left`, four bytes an
// epoch, spans the recording.
/// One recording's epochs that are partly summed, and the order they are flushed in.
struct Open {
  /// The sums of the epochs started and not yet flushed.
  sums: BTreeMap<usize, EpochSums>,
  /// Pieces each epoch still waits for.
  left: Vec<u32>,
  /// The first epoch not flushed.
  next: usize,
  /// Values in one epoch's sums: channels times bands.
  size: usize,
}

impl Open {
  /// The sums of `epoch`, started if this is its first piece.
  fn of(&mut self, epoch: usize) -> &mut EpochSums {
    let size = self.size;

    self.sums.entry(epoch).or_insert_with(|| EpochSums {
      values: vec![0.0; size],
      ..EpochSums::default()
    })
  }

  /// Hands `emit` each epoch, in order, from the first not flushed while it waits for no piece, and drops its sums.
  ///
  /// # Errors
  ///
  /// The error of `emit`.
  fn flush(&mut self, emit: &mut dyn FnMut(&EpochSums) -> Result<(), ViewError>) -> Result<(), ViewError> {
    while self.left.get(self.next) == Some(&0) {
      emit(&self.sums.remove(&self.next).unwrap_or_default())?;
      self.next += 1;
    }

    Ok(())
  }
}

impl Frame {
  /// Every epoch's band power in this frame: one value per (epoch, channel, band), stored once per (frame without its
  /// fold, `bands`) and mapped after.
  ///
  /// Each span is band-passed whole, so an epoch's value is not cut short by its own edges; the span's own edges, as
  /// with any filter, damp the first and last rows of a span a little.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`], before any work, if a band is not inside 0 to half the frame's rate or the transition
  /// is not a finite width; then as the store and the IR fail.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Bands, Epoch, Signal, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::trials(&store, "trials")?;
  ///
  /// let view = View::open(&store, "trials")?;
  /// let frame = view.frame(&view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?, &Signal::default())?;
  /// let power = frame.band_power(&Bands::classic())?;
  ///
  /// // Five bands of 64 channels for every trial with samples.
  /// assert_eq!((power.rows().len(), power.width()), (frame.all().len(), 64 * 5));
  /// assert_eq!(power.of(frame.all()[0]).map(<[f32]>::len), Some(64 * 5));
  /// # Ok(())
  /// # }
  /// ```
  pub fn band_power(&self, bands: &Bands) -> Result<BandPower, ViewError> {
    self.cancel().check()?;

    bands.check(self.rate_hz()).map_err(ViewError::Request)?;

    let recipe = Recipe::new("view.band_power", producer!("the-view/band_power", BAND_POWER_VERSION))
      .input(self.base_id())
      .input(self.epochs().key())
      .params(bands)?;

    let (artifact, outcome) = produce(self.store(), &recipe, |dir| self.write_band_power(bands, dir))?;

    BandPower::open(&artifact.dir, artifact.key(), outcome)
  }

  /// Computes every epoch's band power and writes the artifact into `dir`.
  fn write_band_power(&self, bands: &Bands, dir: &Path) -> Result<Vec<FileEntry>, ViewError> {
    let (width, count) = (self.channels().len(), bands.bands().len());
    let mut writer = NpyWriter::<f32>::create(
      dir,
      BAND_VALUES,
      &[code(width).cast_unsigned(), code(count).cast_unsigned()],
    )?;
    let mut missing = 0_u64;
    let mut values: Vec<f32> = Vec::with_capacity(width * count);

    // The frame's epochs are rising rows, and a recording's rows are contiguous: one run per recording, in order.
    let all = self.all();
    let mut start = 0;

    while start < all.len() {
      let Some(source) = self.source(all[start]) else {
        return Err(ViewError::Request(format!(
          "epoch row {} is not in the frame",
          all[start]
        )));
      };

      let end =
        start + all[start..].partition_point(|&row| self.source(row).is_some_and(|s| s.position == source.position));
      let good = source.kept.good();

      // Each epoch is written, in order, as soon as its last piece is summed.
      let mut write_epoch = |sums: &EpochSums| -> Result<(), ViewError> {
        let empty = sums.gap || sums.rows == 0;
        missing += u64::from(empty);

        // Rows are far below 2^53, so exact in f64.
        #[expect(clippy::cast_precision_loss, reason = "a row count, far below 2^53")]
        let rows = sums.rows as f64;

        values.clear();
        values.extend((0..width * count).map(|at| {
          if empty || !good[at / count] {
            return f32::NAN;
          }

          // A mean of f32 envelopes fits an f32.
          #[expect(clippy::cast_possible_truncation, reason = "a mean of f32 envelopes fits an f32")]
          let mean = (sums.values[at] / rows) as f32;

          mean
        }));

        Ok(writer.write(&values)?)
      };

      self.recording_sums(source, &all[start..end], bands, &mut write_epoch)?;

      start = end;
    }

    let rows = NpyWriter::write_vec(dir, BAND_ROWS, all)?;

    write_json(
      dir,
      BAND_REPORT,
      &BandReport {
        bands: bands.clone(),
        channels: self.channels().to_vec(),
        rate_hz: self.rate_hz(),
        epochs: code(all.len()).cast_unsigned(),
        missing,
      },
    )?;

    Ok(vec![writer.finish()?, rows])
  }

  /// One recording's sums over `rows` (its epochs in the frame, rising): its spans a bounded batch at a time, each
  /// (span, channel) on its own core. `emit` gets each epoch's finished sums, in order.
  ///
  /// # Errors
  ///
  /// [`ViewError::Cancelled`] once the frame's token fires, the error of `emit`, and as the IR fails.
  fn recording_sums(
    &self,
    source: &Source,
    rows: &[u32],
    bands: &Bands,
    emit: &mut dyn FnMut(&EpochSums) -> Result<(), ViewError>,
  ) -> Result<(), ViewError> {
    let (width, count) = (self.channels().len(), bands.bands().len());
    let spans = self.spans_of(source, rows)?;

    let tail = tail(self.rate_hz(), bands.transition_hz());
    let mut planner = Plans::new();

    // Bad channels read zero and are written NaN: they are never transformed.
    let good: Vec<usize> = (0..width).filter(|&c| source.kept.good()[c]).collect();

    let mut open = Open {
      sums: BTreeMap::new(),
      left: vec![0; rows.len()],
      next: 0,
      size: width * count,
    };

    for &(epoch, _, _) in spans.iter().flat_map(|(_, pieces)| pieces) {
      open.left[epoch] += 1;
    }

    // Epochs with no piece (none of their segments in a span) are complete from the start.
    open.flush(emit)?;

    let weights: Vec<u64> = spans
      .iter()
      .map(|(span, _)| {
        source
          .span_rows(*span)
          .map_or(0, |all| (all.len() / source.channels.max(1)) as u64)
      })
      .collect();

    for range in batches(&weights, BATCH_ROWS) {
      self.cancel().check()?;

      let work = &spans[range];

      let prepared = work
        .par_iter()
        .map(|(span, _)| {
          self.cancel().check()?;

          prepare(source, *span, width)
        })
        .collect::<Result<Vec<Prepared>, ViewError>>()?;

      let (runs, holders) = layout(work, &prepared);

      let plans = self.batch_plans(&mut planner, &runs, bands, tail);

      let (tasks, first) = tasks_of(&runs, &good);

      let computed = tasks
        .par_iter()
        .map_init(
          || (Scratch::default(), Vec::new(), Vec::new()),
          |(scratch, column, pieces), &(s, r, c)| -> Result<Vec<f64>, ViewError> {
            self.cancel().check()?;

            let (a, b) = runs[s][r];

            column.clear();
            column.extend(
              prepared[s].rows[a * width..b * width]
                .chunks_exact(width)
                .map(|row| f64::from(row[c])),
            );

            pieces.clear();
            pieces.extend(
              work[s]
                .1
                .iter()
                .zip(&holders[s])
                .filter(|&(_, &holder)| holder == Some(r))
                .map(|(&(_, start, length), _)| (start - a, length)),
            );

            let mut out = vec![0.0; pieces.len() * count];
            let plan = &plans[&fft_len(b - a, tail)];

            kernel::sums(plan, scratch, column, bands.measure_of(), pieces, &mut out).map_err(ViewError::Request)?;

            Ok(out)
          },
        )
        .collect::<Result<Vec<_>, _>>()?;

      for (s, (_, pieces)) in work.iter().enumerate() {
        // Each piece's place among its run's pieces: where its sums sit in that run's tasks.
        let mut placed = vec![0_usize; runs[s].len()];

        for (piece, &(epoch, start, length)) in pieces.iter().enumerate() {
          open.left[epoch] -= 1;

          let sums = open.of(epoch);
          sums.rows += length as u64;

          let Some(r) = holders[s][piece] else {
            sums.gap = true;

            continue;
          };

          let k = placed[r];
          placed[r] += 1;

          debug_assert!(prepared[s].valid[start..start + length].iter().all(|&valid| valid));

          for (g, &c) in good.iter().enumerate() {
            let from = &computed[first[s][r] + g][k * count..(k + 1) * count];
            let into = &mut sums.values[c * count..(c + 1) * count];

            for (sum, &add) in into.iter_mut().zip(from) {
              *sum += add;
            }
          }
        }
      }

      open.flush(emit)?;
    }

    Ok(())
  }

  /// Every plan a batch whose valid runs are `runs` needs, made once and shared by every task.
  fn batch_plans(&self, planner: &mut Plans, runs: &Runs, bands: &Bands, tail: usize) -> HashMap<usize, Arc<Plan>> {
    runs
      .iter()
      .flatten()
      .map(|&(a, b)| fft_len(b - a, tail))
      .collect::<BTreeSet<_>>()
      .into_iter()
      .map(|len| {
        (
          len,
          planner.plan(len, self.rate_hz(), bands.bands(), bands.transition_hz()),
        )
      })
      .collect()
  }

  /// The spans `rows` (one recording's epochs, rising) lie in, each with its pieces, in span order.
  fn spans_of(&self, source: &Source, rows: &[u32]) -> Result<Vec<SpanWork>, ViewError> {
    let tables = self.epochs().tables();
    let mut located: Vec<(usize, usize, usize, usize)> = Vec::new();

    for (epoch, &row) in rows.iter().enumerate() {
      let found = tables.epochs()[row as usize];
      let first = at(found[epoch::FIRST]);

      for segment in &tables.segments()[first..first + at(found[epoch::COUNT])] {
        let (start, length) = source
          .local(segment)
          .ok_or_else(|| ViewError::Request(format!("epoch row {row}: a segment names a span the stream lacks")))?;

        located.push((at(segment[segment::SPAN]), epoch, start, length));
      }
    }

    located.sort_unstable();

    let mut spans: Vec<SpanWork> = Vec::new();

    for (span, epoch, start, length) in located {
      match spans.last_mut() {
        Some((last, pieces)) if *last == span => pieces.push((epoch, start, length)),
        _ => spans.push((span, vec![(epoch, start, length)])),
      }
    }

    Ok(spans)
  }
}

/// Span `span` of `source` read as the frame reads it, `width` values a row.
fn prepare(source: &Source, span: usize, width: usize) -> Result<Prepared, ViewError> {
  let input = source.span_rows(span)?;
  let rows = input.len() / source.channels.max(1);
  let mut prepared = Prepared {
    rows: vec![0.0; rows * width],
    valid: vec![false; rows],
  };

  for ((input, out), valid) in input
    .chunks_exact(source.channels.max(1))
    .zip(prepared.rows.chunks_exact_mut(width.max(1)))
    .zip(&mut prepared.valid)
  {
    *valid = source.kept.row(input, out);

    if !*valid {
      out.fill(0.0);
    }
  }

  Ok(prepared)
}

/// The maximal runs of valid rows, as `[start, end)`, in order.
fn valid_runs(valid: &[bool]) -> Vec<(usize, usize)> {
  let mut runs = Vec::new();
  let mut start = None;

  for (row, &ok) in valid.iter().chain(std::iter::once(&false)).enumerate() {
    match (ok, start) {
      (true, None) => start = Some(row),
      (false, Some(first)) => {
        runs.push((first, row));
        start = None;
      }
      _ => {}
    }
  }

  runs
}

/// Each span's runs of valid rows, filtered one by one so a gap never spreads into its neighbours; and the run that
/// holds each piece, or `None` for a piece that crosses a gap (its epoch is then NaN).
fn layout(work: &[SpanWork], prepared: &[Prepared]) -> (Runs, Holders) {
  let runs: Vec<Vec<(usize, usize)>> = prepared.iter().map(|span| valid_runs(&span.valid)).collect();

  let holders = work
    .iter()
    .zip(&runs)
    .map(|((_, pieces), runs)| {
      pieces
        .iter()
        .map(|&(_, first, length)| runs.iter().position(|&(a, b)| first >= a && first + length <= b))
        .collect()
    })
    .collect();

  (runs, holders)
}

/// Every (span, run, good channel) of a batch, in that order, and each run's first task: `first[s][r]`.
fn tasks_of(runs: &[Vec<(usize, usize)>], good: &[usize]) -> (Vec<Task>, Vec<Vec<usize>>) {
  let mut tasks = Vec::new();
  let mut first: Vec<Vec<usize>> = Vec::with_capacity(runs.len());

  for (s, span_runs) in runs.iter().enumerate() {
    first.push(Vec::with_capacity(span_runs.len()));

    for r in 0..span_runs.len() {
      first[s].push(tasks.len());
      tasks.extend(good.iter().map(|&c| (s, r, c)));
    }
  }

  (tasks, first)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_span_splits_at_its_gaps_and_a_piece_that_crosses_one_has_no_run() {
    let valid = [true, true, false, true, true, true, false, false, true];

    assert_eq!(valid_runs(&valid), [(0, 2), (3, 6), (8, 9)]);
    assert_eq!(valid_runs(&[]), []);
    assert_eq!(valid_runs(&[false, false]), []);

    let prepared = [Prepared {
      rows: vec![0.0; valid.len()],
      valid: valid.to_vec(),
    }];

    // Epoch 0 before the first gap, epoch 1 across it, epoch 2 inside the second run, epoch 3 after the last gap.
    let work: [SpanWork; 1] = [(0, vec![(0, 0, 2), (1, 1, 3), (2, 3, 2), (3, 8, 1)])];
    let (runs, holders) = layout(&work, &prepared);

    assert_eq!(runs[0].len(), 3);
    assert_eq!(holders[0], [Some(0), None, Some(1), Some(2)]);

    let (tasks, first) = tasks_of(&runs, &[0, 2]);
    assert_eq!(
      (tasks.len(), first[0].clone()),
      (6, vec![0, 2, 4]),
      "a task per run and good channel"
    );
  }
}
