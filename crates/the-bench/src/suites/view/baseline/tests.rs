//! The counts of the cohort rows.

use super::*;
use crate::suites::probe::counted;
use crate::suites::view::view;
use crate::testing::TestResult;

#[test]
fn a_prefetch_costs_the_tier_calls_the_code_makes() -> TestResult {
  let ops = counted(view, "prefetch/36-recordings")?;

  // Opening one recording from a store that lacks it asks the tier `has` twice (the store's `get`, then its lookup) and
  // fetches it once: 3 calls for each of the recordings, two to a subject.
  let recordings = size(QUICK_PREFETCH_SUBJECTS).recordings() as u64;

  assert_eq!(
    (ops.what.as_str(), ops.count, ops.range),
    ("tier calls", 3 * recordings, 0)
  );

  Ok(())
}

#[test]
fn the_legs_read_the_files_the_code_reads() -> TestResult {
  // The store reads back each file of a view it publishes to hash it: the epochs' report; the masks' report and
  // names; the split's report, folds and skipped units; and the fit's one file. Seven in all. Opening a recording and
  // finding its epochs and frame read none.
  assert_eq!(counted(view, "legs/serial")?.count, 7);

  Ok(())
}

#[test]
fn a_narrowed_view_opens_each_recording_once() -> TestResult {
  // Epochs, masks and a split built cold on a view narrowed to one task: each recording of the index is opened once,
  // selected or not.
  let ops = counted(view, "open/narrowed")?;

  assert_eq!(
    (ops.what.as_str(), ops.count),
    ("recording opens", size(NARROWED_SUBJECTS).recordings() as u64)
  );

  Ok(())
}

#[test]
fn a_fit_in_every_fold_reads_the_files_the_code_reads() -> TestResult {
  // Each fold's fit publishes one file the store hashes by reading it back, and so does each subject's stored sums
  // (made once, by the first fold that trains on the subject): twelve fits and twelve subjects. Everything else the
  // fits read was built before the clock.
  assert_eq!(counted(view, "fit/loso-12-folds/cold")?.count, 2 * SUBJECTS as u64);

  Ok(())
}
