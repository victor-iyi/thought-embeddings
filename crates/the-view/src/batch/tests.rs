//! Tests of the batches: their limits, the order items are appended in, and cancelling between batches.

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
