//! Building a dataset's tables a bounded batch of recordings at a time.
//!
//! Each batch is built on all cores, then appended in index order. A build therefore holds one batch's rows, however
//! many recordings and cores there are.

use std::ops::Range;

use rayon::prelude::*;
use the_store::Cancel;

use crate::error::ViewError;

// A build holds every row of the recordings it is working on. Sized by cores, a batch on a machine with many cores is
// the whole dataset; sized by rows, it holds the same amount whatever the machine. While epochs are built a row is a
// 64-byte candidate and its 40-byte epoch and segment rows, so a batch of this many rows holds 36 MiB of them (and the
// placement index beside them). One recording is itself built on all cores, so a batch of a single long recording
// still uses them.
/// The rows (anchors for epochs; unit events, fixation events and epochs for masks) a batch of recordings may hold
/// before it is closed.
pub(crate) const BATCH_ROWS: u64 = 1 << 18;

/// Consecutive index ranges over `weights`, each closed as soon as its weights reach `limit`: none is empty, and
/// together they cover every index in order.
pub(crate) fn batches(weights: &[u64], limit: u64) -> Vec<Range<usize>> {
  let mut ranges = Vec::new();
  let (mut first, mut held) = (0, 0_u64);

  for (index, &weight) in weights.iter().enumerate() {
    held = held.saturating_add(weight);

    if held >= limit {
      ranges.push(first..index + 1);
      (first, held) = (index + 1, 0);
    }
  }

  if first < weights.len() {
    ranges.push(first..weights.len());
  }

  ranges
}

/// Builds one item per entry of `weights` with `build`, and hands each to `append` in index order.
///
/// A batch of items is built at a time, on all cores; it is closed as soon as its weights reach [`BATCH_ROWS`], so
/// it can pass that by one item. `append` runs on the calling thread. `cancel` is polled before each batch and each item.
///
/// # Errors
///
/// The first error `build` or `append` returns, and [`ViewError::Cancelled`] once `cancel` fires; later batches are
/// then not built.
pub(crate) fn in_batches<T: Send>(
  weights: &[u64],
  cancel: &Cancel,
  build: impl Fn(usize) -> Result<T, ViewError> + Sync,
  mut append: impl FnMut(usize, T) -> Result<(), ViewError>,
) -> Result<(), ViewError> {
  for range in batches(weights, BATCH_ROWS) {
    cancel.check()?;

    let first = range.start;

    let items = range
      .into_par_iter()
      .map(|index| {
        cancel.check()?;

        build(index)
      })
      .collect::<Result<Vec<T>, ViewError>>()?;

    for (offset, item) in items.into_iter().enumerate() {
      append(first + offset, item)?;
    }
  }

  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn batches_close_on_the_limit_cover_every_index_and_are_never_empty() {
    // One batch of the first `end` items.
    let whole = |end: usize| vec![Range { start: 0, end }];

    assert_eq!(batches(&[], 10), []);
    assert_eq!(batches(&[1, 2, 3], 10), whole(3), "under the limit: one batch");
    assert_eq!(batches(&[4, 6, 1, 20, 0, 3], 10), [0..2, 2..4, 4..6]);

    assert_eq!(
      batches(&[50, 50], 10),
      [0..1, 1..2],
      "a heavy item is a batch of its own"
    );

    assert_eq!(batches(&[0, 0, 0], 10), whole(3), "weightless items still get a batch");
    assert_eq!(batches(&[u64::MAX, u64::MAX], 10), [0..1, 1..2], "sums saturate");
  }

  #[test]
  fn items_are_appended_in_index_order_whatever_the_batches() -> Result<(), ViewError> {
    // Weights that close a batch every third item, and one far over the limit.
    let weights: Vec<u64> = (0..20)
      .map(|i| if i == 7 { 2 * BATCH_ROWS } else { BATCH_ROWS / 3 + 1 })
      .collect();

    let mut seen = Vec::new();

    in_batches(
      &weights,
      &Cancel::new(),
      |index| Ok(index * 2),
      |index, doubled| {
        seen.push((index, doubled));

        Ok(())
      },
    )?;

    assert_eq!(seen, (0..20).map(|i| (i, i * 2)).collect::<Vec<_>>());

    let refused = in_batches(
      &weights,
      &Cancel::new(),
      |index| {
        if index == 4 {
          Err(ViewError::Request("four".into()))
        } else {
          Ok(index)
        }
      },
      |_, _| Ok(()),
    );

    assert!(matches!(refused, Err(ViewError::Request(reason)) if reason == "four"));

    Ok(())
  }

  #[test]
  fn a_fired_token_stops_the_build_before_any_item_and_between_batches() {
    let weights = [BATCH_ROWS; 4];

    let fired = Cancel::new();
    fired.cancel();

    let built = std::sync::atomic::AtomicUsize::new(0);

    let refused = in_batches(
      &weights,
      &fired,
      |_| {
        built.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        Ok(())
      },
      |_, ()| Ok(()),
    );

    assert!(matches!(refused, Err(ViewError::Cancelled)));
    assert_eq!(built.load(std::sync::atomic::Ordering::Relaxed), 0, "nothing built");

    // Fired by the first append: the next batch is not started.
    let cancel = Cancel::new();
    let mut appended = 0;

    let stopped = in_batches(&weights, &cancel, Ok, |_, _| {
      appended += 1;
      cancel.cancel();

      Ok(())
    });

    assert!(matches!(stopped, Err(ViewError::Cancelled)));
    assert_eq!(appended, 1, "one batch finished, the rest never started");
  }
}
