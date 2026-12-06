//! [`Frame::band_power`]: every epoch's band power, computed a recording at a time and, within it, a bounded batch of
//! blocks at a time, each (block, channel) on its own core.
//!
//! Sums are folded in a fixed order (block, then piece), so the bytes do not depend on the thread count.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use the_store::{FileEntry, NpyWriter, Recipe, producer};

use super::blocks::{self, BLOCK_ROWS, Block, SpanWork};
use super::kernel::{self, Plan, Plans, Scratch, fft_len, tail};
use super::{BAND_POWER_VERSION, BAND_REPORT, BAND_ROWS, BAND_VALUES, BandPower, BandReport, Bands};
use crate::batch::batches;
use crate::epochs::{epoch, segment};
use crate::error::ViewError;
use crate::frame::{Frame, Source};
use crate::json::write_json;
use crate::produce::produce;
use crate::table::{at, code};

// A batch holds its blocks' prepared rows (f32) and, per task, one channel padded to twice its length (f64). It is
// closed once its rows reach this, so it holds under this plus one block: at 128 channels, under 64 MiB of rows and
// their overlaps.
/// The rows a batch of blocks may hold before it is closed.
const BATCH_ROWS: u64 = 1 << 16;

/// One task: a block of the batch, a channel.
type Task = (usize, usize);

/// One epoch's running sums: per channel and band, its rows, and whether it has a gap.
#[derive(Default)]
struct EpochSums {
  /// `channels x bands`; empty until the epoch's first piece with rows to sum.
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
  /// Credits each epoch still waits for: its pieces, or a long piece's parts, still to be summed.
  left: Vec<u32>,
  /// The first epoch not flushed.
  next: usize,
  /// Values in one epoch's sums: channels times bands.
  size: usize,
}

impl Open {
  /// The sums of `epoch`, started if this is its first piece; its values are made only when `values` asks.
  fn of(&mut self, epoch: usize, values: bool) -> &mut EpochSums {
    let size = self.size;
    let sums = self.sums.entry(epoch).or_default();

    if values && sums.values.is_empty() {
      sums.values = vec![0.0; size];
    }

    sums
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
  /// Each run of valid rows is band-passed whole, or a run longer than a block in blocks that overlap by the filter's
  /// tail, so an epoch's value is not cut short by its own edges; the run's own edges, as with any filter, damp its
  /// first and last rows a little.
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

  /// One recording's sums over `rows` (its epochs in the frame, rising): its runs of valid rows cut into blocks, a
  /// bounded batch of blocks at a time, each (block, channel) on its own core. `emit` gets each epoch's finished sums,
  /// in order.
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

    let runs = spans
      .par_iter()
      .map(|(span, _)| {
        self.cancel().check()?;

        blocks::span_runs(source, *span)
      })
      .collect::<Result<Vec<_>, ViewError>>()?;

    let layout = blocks::layout(&spans, &runs, BLOCK_ROWS, tail);

    // A run cut into blocks has its own mean removed from each, as when it is transformed whole.
    let means = layout
      .long
      .par_iter()
      .map(|(span, rows)| {
        self.cancel().check()?;

        blocks::run_means(source, *span, rows, width)
      })
      .collect::<Result<Vec<_>, ViewError>>()?;

    let mut open = Open {
      sums: BTreeMap::new(),
      left: vec![0; rows.len()],
      next: 0,
      size: width * count,
    };

    for &(epoch, _, _) in layout.blocks.iter().flat_map(|block| &block.credits) {
      open.left[epoch] += 1;
    }

    // A piece across a gap makes its epoch NaN; an epoch with no piece left to sum (none of its segments in a span, or
    // all across gaps) is complete from the start.
    for &(epoch, length) in &layout.gaps {
      let sums = open.of(epoch, false);
      sums.rows += length as u64;
      sums.gap = true;
    }

    open.flush(emit)?;

    let weights: Vec<u64> = layout.blocks.iter().map(|block| block.rows.len() as u64).collect();

    for range in batches(&weights, BATCH_ROWS) {
      self.cancel().check()?;

      let work = &layout.blocks[range];

      let prepared = work
        .par_iter()
        .map(|block| {
          self.cancel().check()?;

          prepare(source, block, width)
        })
        .collect::<Result<Vec<Vec<f32>>, ViewError>>()?;

      let plans = self.batch_plans(&mut planner, work, bands, tail);
      let tasks: Vec<Task> = (0..work.len())
        .flat_map(|b| good.iter().map(move |&c| (b, c)))
        .collect();

      let computed = tasks
        .par_iter()
        .map_init(
          || (Scratch::default(), Vec::new(), Vec::new()),
          |(scratch, column, pieces), &(b, c)| -> Result<Vec<f64>, ViewError> {
            self.cancel().check()?;

            column.clear();
            column.extend(prepared[b].chunks_exact(width).map(|row| f64::from(row[c])));

            pieces.clear();
            pieces.extend(work[b].credits.iter().map(|&(_, first, length)| (first, length)));

            let mut out = vec![0.0; pieces.len() * count];
            let plan = &plans[&fft_len(work[b].rows.len(), tail)];

            let mean = work[b].long.map(|long| means[long][c]);

            kernel::sums(plan, scratch, column, mean, bands.measure_of(), pieces, &mut out)
              .map_err(ViewError::Request)?;

            Ok(out)
          },
        )
        .collect::<Result<Vec<_>, _>>()?;

      // Each block's tasks are its good channels, in order: its sums sit from `b * good.len()`.
      for (b, block) in work.iter().enumerate() {
        for (k, &(epoch, _, length)) in block.credits.iter().enumerate() {
          open.left[epoch] -= 1;

          let sums = open.of(epoch, true);
          sums.rows += length as u64;

          for (g, &c) in good.iter().enumerate() {
            let from = &computed[b * good.len() + g][k * count..(k + 1) * count];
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

  /// Every plan a batch of `blocks` needs, made once and shared by every task.
  fn batch_plans(
    &self,
    planner: &mut Plans,
    blocks: &[Block],
    bands: &Bands,
    tail: usize,
  ) -> HashMap<usize, Arc<Plan>> {
    blocks
      .iter()
      .map(|block| fft_len(block.rows.len(), tail))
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

/// The rows `block` reads, as the frame reads them: the kept channels, re-referenced, `rows x width`.
///
/// # Errors
///
/// [`ViewError::Ir`] if the stream has no such span or rows.
fn prepare(source: &Source, block: &Block, width: usize) -> Result<Vec<f32>, ViewError> {
  let channels = source.channels.max(1);
  let input = source.span_rows(block.span)?;

  let input = input
    .get(block.rows.start * channels..block.rows.end * channels)
    .ok_or_else(|| ViewError::Request(format!("rows {:?} are past span {}", block.rows, block.span)))?;

  let mut rows = vec![0.0; block.rows.len() * width];

  // A block lies inside a run of valid rows, so its rows are copied without looking at their validity again.
  for (input, out) in input.chunks_exact(channels).zip(rows.chunks_exact_mut(width.max(1))) {
    debug_assert!(source.kept.valid(input), "a block lies inside a run of valid rows");
    source.kept.fill(input, out);
  }

  Ok(rows)
}
