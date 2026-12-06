//! Where band power reads a recording: each span's runs of valid rows, each run cut into blocks of bounded length that
//! overlap their neighbours by the filter's tail, and the rows of each block every epoch piece is credited to.
//!
//! A run no longer than a block is one block that reads the run whole, so short runs are transformed as they always
//! were. A longer run is cut into blocks of about equal centres; each reads its centre plus up to a tail on each side,
//! inside the run, and removes the run's mean, not its own; a piece is credited, row by row, to the blocks whose
//! centres hold those rows.

use std::ops::Range;

use rayon::prelude::*;

use crate::error::ViewError;
use crate::frame::Source;

// At 128 channels a block's centre is 32 MiB of f32 rows, and one channel of it padded for the transform a few MiB of
// f64 per worker: what a transform holds no longer grows with the longest continuous span.
/// The most rows a block's centre holds: a longer run is cut into blocks of about equal centres.
pub(super) const BLOCK_ROWS: usize = 1 << 16;

/// One epoch's segment inside a span: the epoch's place among its recording's epochs, the first row in the span,
/// the rows.
pub(super) type Piece = (usize, usize, usize);

/// A span and the pieces of epochs it holds, in (epoch, row) order.
pub(super) type SpanWork = (usize, Vec<Piece>);

/// One transform: the rows it reads and the pieces it credits.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Block {
  /// The span, as the stream numbers it.
  pub(super) span: usize,
  /// The rows read, counted from the span's start: the centre and up to a tail on each side, inside the run.
  pub(super) rows: Range<usize>,
  /// The rows whose envelope this block credits, counted from the span's start.
  centre: Range<usize>,
  /// For a block cut from a longer run, that run's place in [`Layout::long`].
  pub(super) long: Option<usize>,
  /// What it credits, as (epoch, first row counted from `rows.start`, rows), in (epoch, row) order.
  pub(super) credits: Vec<Piece>,
}

/// A recording's blocks, in (span, row) order, and the pieces no block can hold.
#[derive(Debug, Default)]
pub(super) struct Layout {
  /// Every block that credits a piece; a run that holds none is never transformed.
  pub(super) blocks: Vec<Block>,
  /// Each piece that crosses a gap, as (epoch, rows): its epoch is NaN.
  pub(super) gaps: Vec<(usize, usize)>,
  /// Each run cut into more than one block, as (span, rows): its mean is removed from every block.
  pub(super) long: Vec<(usize, Range<usize>)>,
}

/// The maximal runs of rows where `valid` holds, as `[start, end)`, in order.
pub(super) fn valid_runs(valid: impl IntoIterator<Item = bool>) -> Vec<(usize, usize)> {
  let mut runs = Vec::new();
  let mut start = None;

  for (row, ok) in valid.into_iter().chain(std::iter::once(false)).enumerate() {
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

// The runs are known before a block is cut, so a span's rows are read twice: here, for their validity alone, and
// then, only those inside a block that credits a piece, to be copied. One read would hold the whole span prepared.
/// Span `span`'s runs of valid rows at the frame's rate, scanned a block of rows at a time on all cores and joined
/// where a run crosses from one block into the next.
///
/// # Errors
///
/// [`ViewError::Ir`] if the stream has no such span.
pub(super) fn span_runs(source: &Source, span: usize) -> Result<Vec<(usize, usize)>, ViewError> {
  let input = source.span_rows(span)?;
  let channels = source.channels.max(1);
  let rows = input.len() / channels;

  let scanned: Vec<Vec<(usize, usize)>> = (0..rows.div_ceil(BLOCK_ROWS))
    .into_par_iter()
    .map(|chunk| {
      let first = chunk * BLOCK_ROWS;
      let end = (first + BLOCK_ROWS).min(rows);

      valid_runs(
        input[first * channels..end * channels]
          .chunks_exact(channels)
          .map(|row| source.kept.valid(row)),
      )
      .into_iter()
      .map(|(a, b)| (first + a, first + b))
      .collect()
    })
    .collect();

  let mut runs: Vec<(usize, usize)> = Vec::new();

  for (a, b) in scanned.into_iter().flatten() {
    match runs.last_mut() {
      Some(last) if last.1 == a => last.1 = b,
      _ => runs.push((a, b)),
    }
  }

  Ok(runs)
}

// Every block of a long run removes the run's mean, so the run is read once for it before any block is transformed:
// a third read of those rows, and only of runs longer than a block, in exchange for a heap that holds a block.
/// Each kept channel's mean over rows `rows` of span `span`, a run of valid rows, read as the frame reads them (`width`
/// values a row): summed a block of rows at a time on all cores, the blocks' sums added in order.
///
/// # Errors
///
/// [`ViewError::Ir`] if the stream has no such span, [`ViewError::Request`] if the rows pass its end.
#[expect(clippy::cast_precision_loss, reason = "a row count, far below 2^53")]
pub(super) fn run_means(
  source: &Source,
  span: usize,
  rows: &Range<usize>,
  width: usize,
) -> Result<Vec<f64>, ViewError> {
  let channels = source.channels.max(1);
  let input = source
    .span_rows(span)?
    .get(rows.start * channels..rows.end * channels)
    .ok_or_else(|| ViewError::Request(format!("rows {rows:?} are past span {span}")))?;

  let chunks: Vec<Vec<f64>> = input
    .par_chunks(BLOCK_ROWS * channels)
    .map(|chunk| {
      let (mut sums, mut row) = (vec![0.0; width], vec![0.0; width]);

      for input in chunk.chunks_exact(channels) {
        source.kept.fill(input, &mut row);

        for (sum, &value) in sums.iter_mut().zip(&row) {
          *sum += f64::from(value);
        }
      }

      sums
    })
    .collect();

  let mut means = vec![0.0; width];

  for sums in &chunks {
    for (mean, &sum) in means.iter_mut().zip(sums) {
      *mean += sum;
    }
  }

  let count = rows.len().max(1) as f64;
  for mean in &mut means {
    *mean /= count;
  }

  Ok(means)
}

/// The run of `runs` (sorted, disjoint) that holds rows `[first, first + length)`, or `None` if they cross a gap.
pub(super) fn holder(runs: &[(usize, usize)], first: usize, length: usize) -> Option<usize> {
  let r = runs.partition_point(|&(a, _)| a <= first).checked_sub(1)?;

  (first + length <= runs[r].1).then_some(r)
}

/// Run `[a, b)` of span `span` cut into blocks whose centres hold at most `block` rows, each reading up to `tail` rows
/// past its centre on each side, inside the run.
fn cut(span: usize, (a, b): (usize, usize), block: usize, tail: usize) -> Vec<Block> {
  let n = b - a;
  let parts = n.div_ceil(block.max(1)).max(1);

  (0..parts)
    .map(|part| {
      let centre = a + n * part / parts..a + n * (part + 1) / parts;

      Block {
        span,
        rows: centre.start.saturating_sub(tail).max(a)..(centre.end + tail).min(b),
        centre,
        long: None,
        credits: Vec::new(),
      }
    })
    .collect()
}

/// The blocks of a recording whose spans are `spans` and their valid runs `runs`, each centre at most `block` rows and
/// overlapping its neighbours by `tail`; each piece credited to the blocks whose centres hold its rows.
pub(super) fn layout(spans: &[SpanWork], runs: &[Vec<(usize, usize)>], block: usize, tail: usize) -> Layout {
  let mut layout = Layout::default();

  for ((span, pieces), runs) in spans.iter().zip(runs) {
    // A run's blocks are cut when a piece first lands in it, and kept only if they credit something.
    let mut cuts: Vec<Option<Vec<Block>>> = (0..runs.len()).map(|_| None).collect();

    for &(epoch, first, length) in pieces {
      let Some(r) = holder(runs, first, length) else {
        layout.gaps.push((epoch, length));

        continue;
      };

      let blocks = cuts[r].get_or_insert_with(|| {
        let mut blocks = cut(*span, runs[r], block, tail);

        if blocks.len() > 1 {
          for block in &mut blocks {
            block.long = Some(layout.long.len());
          }

          layout.long.push((*span, runs[r].0..runs[r].1));
        }

        blocks
      });

      let end = first + length;

      // The block whose centre holds the first row; a piece of no rows at the run's end belongs to its last block.
      let mut at = blocks
        .partition_point(|block| block.centre.start <= first)
        .saturating_sub(1);

      loop {
        let block = &mut blocks[at];
        let (low, high) = (first.max(block.centre.start), end.min(block.centre.end));

        if high > low || length == 0 {
          block
            .credits
            .push((epoch, low - block.rows.start, high.saturating_sub(low)));
        }

        at += 1;

        if end <= block.centre.end || at == blocks.len() {
          break;
        }
      }
    }

    layout.blocks.extend(
      cuts
        .into_iter()
        .flatten()
        .flatten()
        .filter(|block| !block.credits.is_empty()),
    );
  }

  layout
}

#[cfg(test)]
mod tests;
