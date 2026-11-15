//! Tests of the scheduling rule: order, the memory bound, the count bound, the oversized binary.

use super::*;

/// Items with the given budgets, indexed in order.
fn items(budgets: &[u64]) -> Vec<Item> {
  budgets
    .iter()
    .enumerate()
    .map(|(index, &memory)| Item {
      index,
      memory,
      wall_secs: 10,
    })
    .collect()
}

#[test]
fn the_largest_budget_starts_first_among_equal_times() {
  let mut scheduler = Scheduler::new(items(&[10, 50, 30]), 1000, 8);

  let order: Vec<usize> = std::iter::from_fn(|| scheduler.start())
    .map(|item| item.index)
    .collect();

  assert_eq!(order, [1, 2, 0]);
  assert!(scheduler.is_drained());
}

#[test]
fn equal_budgets_keep_the_list_order() {
  let mut scheduler = Scheduler::new(items(&[5, 5, 5]), 1000, 8);

  let order: Vec<usize> = std::iter::from_fn(|| scheduler.start())
    .map(|item| item.index)
    .collect();

  assert_eq!(order, [0, 1, 2]);
}

#[test]
fn the_running_budgets_never_pass_the_capacity() {
  let mut scheduler = Scheduler::new(items(&[60, 50, 40, 30]), 100, 8);

  let first = scheduler.start();
  let second = scheduler.start();

  // 60 runs; 50 would make 110, so the next one that fits (40) goes instead.
  assert_eq!(first.map(|item| item.index), Some(0));
  assert_eq!(second.map(|item| item.index), Some(2));
  assert_eq!(scheduler.start(), None, "60 + 40 = 100 leaves no room for 30");
  assert_eq!(scheduler.running(), 2);
}

#[test]
fn a_finished_binary_frees_its_share() {
  let mut scheduler = Scheduler::new(items(&[60, 50]), 100, 8);

  let first = scheduler.start();

  assert_eq!(scheduler.start(), None);

  if let Some(first) = first {
    scheduler.finish(first);
  }

  assert_eq!(scheduler.start().map(|item| item.index), Some(1));
}

#[test]
fn the_count_never_passes_the_limit() {
  let mut scheduler = Scheduler::new(items(&[1, 1, 1, 1]), 1000, 2);

  assert!(scheduler.start().is_some());
  assert!(scheduler.start().is_some());
  assert_eq!(scheduler.start(), None);
  assert!(!scheduler.is_drained());
}

#[test]
fn a_binary_over_the_whole_capacity_runs_alone() {
  let mut scheduler = Scheduler::new(items(&[500, 10]), 100, 8);

  let big = scheduler.start();

  assert_eq!(big.map(|item| item.index), Some(0));
  assert_eq!(scheduler.start(), None, "nothing joins it");

  if let Some(big) = big {
    scheduler.finish(big);
  }

  assert_eq!(scheduler.start().map(|item| item.index), Some(1));
}

#[test]
fn a_limit_of_zero_still_lets_one_run() {
  let mut scheduler = Scheduler::new(items(&[1, 1]), 1000, 0);

  assert!(scheduler.start().is_some());
  assert_eq!(scheduler.start(), None);
}

#[test]
fn the_longest_binary_starts_first_whatever_its_memory() {
  let long_small = Item {
    index: 0,
    memory: 1,
    wall_secs: 200,
  };
  let short_big = Item {
    index: 1,
    memory: 900,
    wall_secs: 10,
  };

  let mut scheduler = Scheduler::new(vec![short_big, long_small], 10_000, 8);

  assert_eq!(scheduler.start().map(|item| item.index), Some(0));
  assert_eq!(scheduler.start().map(|item| item.index), Some(1));
}
