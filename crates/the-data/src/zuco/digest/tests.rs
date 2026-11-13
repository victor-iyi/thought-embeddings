//! Unit tests of the digest's parts: the fan-out over patterns, the grouping of rows by path, and what a pattern's
//! hasher is fed.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use super::*;
use crate::support::{TestResult, pool};
use crate::zuco::testing::{parsed, scalar, structure, text};
use crate::zuco1::ZUCO1;

/// A poll that counts its calls in `calls` and reports a cancellation from call number `fires_at` on (1-based).
fn counting(calls: &AtomicUsize, fires_at: usize) -> impl Fn() -> Result<(), IngestError> + Sync + '_ {
  move || {
    let call = calls.fetch_add(1, Ordering::Relaxed) + 1;

    if call >= fires_at {
      Err(IngestError::Cancelled)
    } else {
      Ok(())
    }
  }
}

/// A [`Failure`] at `row`, naming `what`.
fn failure(row: usize, what: &str) -> Failure {
  (row, IngestError::NotBuilt(what.to_owned()))
}

#[test]
fn two_patterns_are_hashed_at_the_same_time_on_a_pool_of_two_threads() -> TestResult {
  let started = (Mutex::new(0), Condvar::new());

  // Each task waits until both have started: on a pool that ran them one after the other the first would wait
  // for ever, so it gives up after a while and fails instead.
  let work = |index: usize| {
    let (count, both) = &started;
    let mut count = count.lock().map_err(|_| failure(index, "poisoned"))?;
    *count += 1;
    both.notify_all();

    let (count, waited) = both
      .wait_timeout_while(count, Duration::from_secs(30), |count| *count < 2)
      .map_err(|_| failure(index, "poisoned"))?;

    if waited.timed_out() {
      return Err(failure(index, "the other pattern never started"));
    }

    Ok(*count)
  };

  assert_eq!(pool(2)?.install(|| fan_out(2, work))?, [2, 2]);

  Ok(())
}

#[test]
fn the_failure_at_the_lowest_row_is_returned_and_results_keep_their_index_order() -> TestResult {
  for threads in [1, 4] {
    let pool = pool(threads)?;

    let squares = pool.install(|| fan_out(50, |index| Ok(index * index)))?;
    assert_eq!(squares, (0..50).map(|index| index * index).collect::<Vec<_>>());

    // Task 3 fails at row 40 and task 9 at row 7: row 7 is first in the file, whichever task ran first.
    let result = pool.install(|| {
      fan_out(12, |index| match index {
        3 => Err(failure(40, "row 40")),
        9 => Err(failure(7, "row 7")),
        _ => Ok(index),
      })
    });

    assert!(
      matches!(&result, Err(IngestError::NotBuilt(what)) if what == "row 7"),
      "{threads} threads: {result:?}"
    );
  }

  assert_eq!(fan_out(0, Ok)?, [] as [usize; 0]);

  Ok(())
}

#[test]
fn rows_are_grouped_by_path_in_file_order_and_cover_the_index_once() -> TestResult {
  let work = tempfile::tempdir()?;

  // Three sentences: the root, then `content` and `omissionRate` alternating.
  let sentence = |content: &str| vec![text(content), scalar(0.5)];

  let sentences = structure(
    &["content", "omissionRate"],
    vec![sentence("a"), sentence("b"), sentence("c")],
  );

  let l2 = parsed(&ZUCO1, &sentences, work.path())?;
  let rows = ByPath::of(&l2)?;

  let path = |pattern: &str| l2.patterns().iter().position(|p| p == pattern).ok_or("no such pattern");

  assert_eq!(rows.of_path(path("sentenceData")?), [0]);
  assert_eq!(rows.of_path(path("sentenceData.content")?), [1, 3, 5]);
  assert_eq!(rows.of_path(path("sentenceData.omissionRate")?), [2, 4, 6]);

  assert_eq!(
    rows.of_path(l2.patterns().len()),
    [] as [u32; 0],
    "a path no pattern has"
  );

  let mut all: Vec<u32> = (0..l2.patterns().len())
    .flat_map(|p| rows.of_path(p).to_vec())
    .collect();

  all.sort_unstable();

  assert_eq!(all, (0..7).collect::<Vec<u32>>(), "every row, once");

  Ok(())
}

#[test]
fn a_long_value_hashed_on_every_core_feeds_the_same_bytes_as_one_hashed_on_one() -> TestResult {
  let long: Vec<u8> = (0..=u8::MAX).cycle().take(PARALLEL_MIN * 3 + 5).collect();
  let mut pattern = Pattern::default();
  pattern.tag("uint8", &[1, 3]);
  pattern.data(&long, &|| Ok(()))?;

  let mut by_hand = blake3::Hasher::new();
  by_hand.update(&5_u64.to_le_bytes());
  by_hand.update(b"uint8");

  for word in [2_u64, 1, 3] {
    by_hand.update(&word.to_le_bytes());
  }

  by_hand.update(&long);

  assert_eq!(pattern.hasher.finalize(), by_hand.finalize());

  Ok(())
}

#[test]
fn long_data_is_hashed_in_pieces_with_a_poll_between_and_stops_at_the_first_failed_poll() -> TestResult {
  let long: Vec<u8> = (0..=u8::MAX).cycle().take(PIECE * 2 + 5).collect();

  // Fed whole: two polls (before the second and the third piece), and the hash of the bytes in one run.
  let calls = AtomicUsize::new(0);
  let mut whole = Pattern::default();
  whole.data(&long, &counting(&calls, usize::MAX))?;

  assert_eq!(
    calls.load(Ordering::Relaxed),
    2,
    "a poll between pieces, none before the first"
  );
  assert_eq!(whole.hasher.finalize(), blake3::hash(&long), "pieces hash as the whole");

  // The second poll fires: the first two pieces are fed, the third is not.
  let calls = AtomicUsize::new(0);
  let mut stopped = Pattern::default();
  let result = stopped.data(&long, &counting(&calls, 2));

  assert!(result.is_err_and(|error| error.is_cancelled()));
  assert_eq!(calls.load(Ordering::Relaxed), 2);
  assert_eq!(stopped.hasher.finalize(), blake3::hash(&long[..PIECE * 2]));

  Ok(())
}

#[test]
fn a_pattern_is_polled_before_every_value_and_stops_at_the_value_where_the_poll_fires() -> TestResult {
  let work = tempfile::tempdir()?;
  let sentences = structure(&["content"], vec![vec![text("a")], vec![text("b")], vec![text("c")]]);
  let l2 = parsed(&ZUCO1, &sentences, work.path())?;
  let rows = ByPath::of(&l2)?;

  let content = l2
    .patterns()
    .iter()
    .position(|p| p == "sentenceData.content")
    .ok_or("no content pattern")?;

  assert_eq!(rows.of_path(content), [1, 2, 3]);

  let calls = AtomicUsize::new(0);
  let slots = digest_path(&l2, rows.of_path(content), &counting(&calls, usize::MAX)).map_err(|(_, error)| error)?;

  assert_eq!(calls.load(Ordering::Relaxed), 3, "one poll per value");
  assert_eq!(slots[0].as_ref().map(|p| p.count), Some(3));

  // The second poll fires: the failure names the second value's row, whatever followed it.
  let calls = AtomicUsize::new(0);
  let stopped = digest_path(&l2, rows.of_path(content), &counting(&calls, 2));

  assert!(
    matches!(&stopped, Err((2, error)) if error.is_cancelled()),
    "{:?}",
    stopped.err()
  );
  assert_eq!(calls.load(Ordering::Relaxed), 2);

  Ok(())
}

#[test]
fn a_tag_is_length_prefixed_so_name_and_dims_cannot_run_together() {
  let hash = |name: &str, dims: &[u32]| {
    let mut pattern = Pattern::default();
    pattern.tag(name, dims);

    pattern.hasher.finalize()
  };

  let mut by_hand = blake3::Hasher::new();
  by_hand.update(&6_u64.to_le_bytes());
  by_hand.update(b"double");

  for word in [2_u64, 1, 3] {
    by_hand.update(&word.to_le_bytes());
  }

  assert_eq!(
    hash("double", &[1, 3]),
    by_hand.finalize(),
    "u64 length, name, u64 count, u64 dims"
  );

  assert_ne!(hash("double", &[1, 3]), hash("double", &[3, 1]));

  assert_ne!(
    hash("empty", &EMPTY_DIMS),
    hash("empty", &[]),
    "a zero-byte [] digests as 1 x 0"
  );
}
