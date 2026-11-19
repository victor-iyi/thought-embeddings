//! Tests of the blocks: runs split at gaps, a piece across a gap held by no run, blocks of bounded length on a long run,
//! every row of a piece credited once, and blocked sums within a thousandth of a run transformed whole.

use super::*;
use crate::band::kernel::{self, Plans, Scratch, fft_len, tail};
use crate::band::{Band, Measure};

#[test]
fn a_span_splits_at_its_gaps_and_a_piece_that_crosses_one_has_no_run() {
  let valid = [true, true, false, true, true, true, false, false, true];

  assert_eq!(valid_runs(valid), [(0, 2), (3, 6), (8, 9)]);
  assert_eq!(valid_runs(std::iter::empty()), []);
  assert_eq!(valid_runs([false, false]), []);

  let runs = valid_runs(valid);

  // Epoch 0 before the first gap, epoch 1 across it, epoch 2 inside the second run, epoch 3 after the last gap.
  let pieces = [(0, 0, 2), (1, 1, 3), (2, 3, 2), (3, 8, 1)];
  let held: Vec<Option<usize>> = pieces
    .iter()
    .map(|&(_, first, length)| holder(&runs, first, length))
    .collect();

  assert_eq!(held, [Some(0), None, Some(1), Some(2)]);

  let work: [SpanWork; 1] = [(7, pieces.to_vec())];
  let laid = layout(&work, &[runs], BLOCK_ROWS, 4);

  assert_eq!(laid.gaps, [(1, 3)], "the piece across the gap");
  assert_eq!(
    laid.blocks.iter().map(|block| block.rows.clone()).collect::<Vec<_>>(),
    [0..2, 3..6, 8..9],
    "a short run is one block that reads it whole, past no edge"
  );
  assert!(
    laid
      .blocks
      .iter()
      .all(|block| block.span == 7 && block.credits.len() == 1 && block.long.is_none()),
    "a short run is read whole and removes its own mean"
  );
  assert_eq!(
    laid.blocks[1].credits,
    [(2, 0, 2)],
    "counted from the block's first row"
  );
}

#[test]
fn a_run_with_no_piece_is_never_transformed() {
  let laid = layout(
    &[(0, vec![(0, 10, 5)])],
    &[vec![(0, 4), (8, 20), (30, 40)]],
    BLOCK_ROWS,
    2,
  );

  assert_eq!(laid.blocks.len(), 1);
  assert_eq!(laid.blocks[0].rows, 8..20);
}

#[test]
fn a_long_run_is_cut_into_bounded_blocks_and_every_row_of_a_piece_is_credited_once() {
  let (rows, tail) = (1_000_000, 4_000);

  // Pieces of 700 rows every 1,000 rows: many cross a block's edge.
  let pieces: Vec<Piece> = (0..rows / 1_000 - 1)
    .map(|epoch| (epoch, epoch * 1_000 + 650, 700))
    .collect();
  let laid = layout(&[(0, pieces.clone())], &[vec![(0, rows)]], BLOCK_ROWS, tail);

  assert!(laid.blocks.len() > 1 && laid.gaps.is_empty());
  assert_eq!(laid.long, [(0, 0..rows)], "the run's mean is taken over all of it");
  assert!(laid.blocks.iter().all(|block| block.long == Some(0)));
  assert!(
    laid
      .blocks
      .iter()
      .all(|block| block.rows.len() <= BLOCK_ROWS + 2 * tail),
    "what a transform reads does not grow with the run"
  );

  // The centres tile the run, in order.
  let mut next = 0;

  for block in &laid.blocks {
    assert_eq!(block.centre.start, next);
    assert!(block.centre.len() <= BLOCK_ROWS);
    next = block.centre.end;
  }

  assert_eq!(next, rows);

  // Every row of every piece, once, at its place in the span.
  let mut credited: Vec<Vec<(usize, usize)>> = vec![Vec::new(); pieces.len()];

  for block in &laid.blocks {
    for &(epoch, first, length) in &block.credits {
      assert!(block.centre.contains(&(block.rows.start + first)));
      credited[epoch].push((block.rows.start + first, length));
    }
  }

  for (&(epoch, first, length), got) in pieces.iter().zip(&credited) {
    let mut row = first;

    for &(start, rows) in got {
      assert_eq!(start, row, "epoch {epoch}");
      row += rows;
    }

    assert_eq!(row, first + length, "epoch {epoch}");
  }
}

/// Each piece's sums, `bands` per piece, of `samples` (one channel of one run) at `rate` cut into blocks of `block`.
#[expect(clippy::cast_precision_loss, reason = "a row count, far below 2^53")]
fn blocked(samples: &[f64], rate: f64, bands: &[Band], pieces: &[Piece], block: usize) -> Result<Vec<f64>, String> {
  let tail = tail(rate, 1.0);
  let laid = layout(&[(0, pieces.to_vec())], &[vec![(0, samples.len())]], block, tail);
  let mut planner = Plans::new();
  let mean = samples.iter().sum::<f64>() / samples.len() as f64;
  let mut totals = vec![0.0; pieces.len() * bands.len()];

  for block in &laid.blocks {
    let plan = planner.plan(fft_len(block.rows.len(), tail), rate, bands, 1.0);
    let segments: Vec<(usize, usize)> = block.credits.iter().map(|&(_, first, rows)| (first, rows)).collect();
    let mut out = vec![0.0; segments.len() * bands.len()];

    kernel::sums(
      &plan,
      &mut Scratch::default(),
      &samples[block.rows.clone()],
      block.long.map(|_| mean),
      Measure::Amplitude,
      &segments,
      &mut out,
    )?;

    for (k, &(epoch, _, _)) in block.credits.iter().enumerate() {
      for b in 0..bands.len() {
        totals[epoch * bands.len() + b] += out[k * bands.len() + b];
      }
    }
  }

  Ok(totals)
}

#[test]
fn blocked_sums_stay_within_a_thousandth_of_the_run_transformed_whole() -> Result<(), String> {
  let rate = 500.0;
  let bands = [
    Band::new("theta", 4.0, 8.0),
    Band::new("alpha", 8.0, 13.0),
    Band::new("beta", 13.0, 30.0),
  ];

  // A deterministic noise-like run on a slow drift, so each block's mean differs from the run's.
  let mut state = 12_345_u64;
  let samples: Vec<f64> = (0..30_000_i32)
    .map(|t| {
      state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
      let noise = f64::from(u32::try_from(state >> 40).unwrap_or(0)) / f64::from(1_u32 << 24) - 0.5;

      noise + 3.0 * (2.0 * std::f64::consts::PI * 0.05 * f64::from(t) / rate).sin()
    })
    .collect();

  let pieces: Vec<Piece> = (0..42).map(|epoch| (epoch, epoch * 700 + 150, 400)).collect();

  let whole = blocked(&samples, rate, &bands, &pieces, usize::MAX)?;
  let cut = blocked(&samples, rate, &bands, &pieces, 4_096)?;

  for (at, (got, reference)) in cut.iter().zip(&whole).enumerate() {
    assert!(
      (got - reference).abs() <= 1e-3 * reference,
      "piece {}, band {}: {got} against {reference}",
      at / bands.len(),
      at % bands.len()
    );
  }

  Ok(())
}
