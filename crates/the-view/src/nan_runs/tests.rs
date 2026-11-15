//! Unit tests of the NaN scan: runs across blocks, buffers and ranges, parts of the wrong type, and a table that
//! breaks what its readers rely on.

use std::path::{Path, PathBuf};

use the_store::{Cancel, Npy, NpyWriter};

use super::build::{Scanner, scan_recording};
use super::read::NanTable;
use super::scan::{BLOCK, BUFFER_BYTES, RANGE_BYTES, RUN, is_nan, scan};
use super::{NanReport, RUNS, part_run, recording_run};
use crate::epochs::REPORT;
use crate::error::ViewError;
use crate::json::write_json;
use crate::table::by_hand::{key, write_rows};
use crate::table::code;

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Writes `values` as part file `name` of two channels in `dir`.
fn part(dir: &Path, name: &str, values: &[f32]) -> Result<PathBuf, ViewError> {
  NpyWriter::write_array(dir, name, &[(values.len() / 2) as u64, 2], values)?;

  Ok(dir.join(name))
}

/// One recording's runs table and its report.
type Scanned = (Vec<[i64; recording_run::WIDTH]>, NanReport);

/// The runs table and report `scan_recording` gives for `parts` with ranges of `range_bytes`.
fn scanned(parts: &[PathBuf], range_bytes: usize) -> Result<Scanned, Box<dyn std::error::Error>> {
  let out = crate::testing::tempdir()?;
  let (entry, report) = scan_recording(parts, range_bytes, &Cancel::new(), out.path())?;
  let table = Npy::open(out.path().join(&entry.path))?;

  Ok((table.rows::<i64, { recording_run::WIDTH }>()?.to_vec(), report))
}

#[test]
fn runs_are_found_across_blocks_and_buffers_and_close_at_the_end() {
  let bytes = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();

  let mut values = vec![1.0_f32; 3 * BLOCK];
  values[5] = f32::NAN;
  values[BLOCK - 2..BLOCK + 3].fill(f32::NAN);
  values[3 * BLOCK - 1] = f32::NAN;

  let data = bytes(&values);

  // In one call, and in two that split a run.
  let (mut runs, mut open) = (Vec::new(), None);
  scan(&data, 0, &mut open, &mut runs);

  assert_eq!(
    (runs.as_slice(), open),
    (&[[5, 1], [code(BLOCK) - 2, 5]][..], Some(code(3 * BLOCK) - 1))
  );

  let (mut split, mut open) = (Vec::new(), None);
  scan(&data[..4 * BLOCK], 0, &mut open, &mut split);
  scan(&data[4 * BLOCK..], code(BLOCK), &mut open, &mut split);

  assert_eq!(split, runs);

  assert!(is_nan(f32::NAN.to_bits()) && is_nan((-f32::NAN).to_bits()));
  assert!(!is_nan(f32::INFINITY.to_bits()) && !is_nan(f32::NEG_INFINITY.to_bits()) && !is_nan(0));
}

#[test]
fn ranges_scanned_apart_give_the_runs_of_one_scan_whatever_their_size() -> TestResult {
  let dir = crate::testing::tempdir()?;

  // Part 0: 3,000 elements with a run inside a block, one across a block's edge, one reaching the end.
  let mut first = vec![1.0_f32; 3000];
  first[7] = f32::NAN;
  first[1020..1030].fill(f32::NAN);
  first[2990..].fill(f32::NAN);

  // Part 1: starts with NaN (it must not join part 0's last run), and is NaN from element 100 to its end.
  let mut second = vec![2.0_f32; 400];
  second[..3].fill(f32::NAN);
  second[100..].fill(f32::NAN);

  let parts = [
    part(dir.path(), "part-0.npy", &first)?,
    part(dir.path(), "part-1.npy", &second)?,
  ];

  let expected = [[0, 7, 1], [0, 1020, 10], [0, 2990, 10], [1, 0, 3], [1, 100, 300]];

  // One element per range, ranges that cut every run, ranges that are no whole number of elements, one range per
  // part, and the size a build uses.
  for range_bytes in [1, 4, 12, 40, 4096, 4099, 1 << 20, RANGE_BYTES] {
    let (runs, report) = scanned(&parts, range_bytes)?;
    assert_eq!(runs, expected, "ranges of {range_bytes} bytes");

    assert_eq!(
      report,
      NanReport {
        has_stream: true,
        elements: 3400,
        nan: 1 + 10 + 10 + 3 + 300,
        runs: 5,
      },
      "ranges of {range_bytes} bytes"
    );
  }

  Ok(())
}

#[test]
fn recordings_scanned_together_keep_their_own_runs_whatever_the_range_size() -> TestResult {
  let dir = crate::testing::tempdir()?;

  // Three recordings of one part each. The first ends in NaN and the second starts with it: two runs, not one,
  // although they arrive one after the other. The third has no NaN.
  let mut first = vec![1.0_f32; 600];
  first[10..14].fill(f32::NAN);
  first[590..].fill(f32::NAN);

  let mut second = vec![2.0_f32; 400];
  second[..6].fill(f32::NAN);
  second[200] = f32::NAN;

  let third = vec![3.0_f32; 200];

  let files = [
    part(dir.path(), "a.npy", &first)?,
    part(dir.path(), "b.npy", &second)?,
    part(dir.path(), "c.npy", &third)?,
  ];

  // Owners 4, 7 and 9: the positions of three recordings in some dataset.
  let expected = [[4, 0, 10, 4], [4, 0, 590, 10], [7, 0, 0, 6], [7, 0, 200, 1]];

  for range_bytes in [4, 40, 4096, RANGE_BYTES] {
    // All queued, then scanned once; and scanned after each recording, as a full queue is.
    for scan_each in [false, true] {
      let mut scanner = Scanner::default();
      let mut found: Vec<i64> = Vec::new();
      let mut elements = Vec::new();

      for (owner, file) in [4, 7, 9].into_iter().zip(&files) {
        elements.push(scanner.queue(owner, std::slice::from_ref(file), range_bytes)?);

        if scan_each {
          scanner.scan(&mut |rows| {
            found.extend(rows);

            Ok(())
          })?;
        }
      }

      scanner.finish(&mut |rows| {
        found.extend(rows);

        Ok(())
      })?;

      assert_eq!(elements, [600, 400, 200]);

      assert_eq!(
        found.as_chunks::<RUN>().0,
        expected,
        "ranges of {range_bytes} bytes, scanned after each recording: {scan_each}"
      );
    }
  }

  Ok(())
}

#[test]
fn read_buffers_are_lent_from_batch_to_batch_so_no_more_are_made_than_threads_read_at_once() -> TestResult {
  let dir = crate::testing::tempdir()?;
  let file = part(dir.path(), "a.npy", &vec![1.0_f32; 4000])?;
  let threads = 2;

  let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;

  // Four hundred ranges of ten elements: a hundred batches on two threads, in each of three scans.
  let idle = pool.install(|| -> Result<Vec<usize>, ViewError> {
    let mut scanner = Scanner::default();
    let mut idle = Vec::new();

    for owner in 0..3 {
      scanner.queue(owner, std::slice::from_ref(&file), 40)?;
      scanner.scan(&mut |_| Ok(()))?;
      idle.push(scanner.idle_buffers());
    }

    Ok(idle)
  })?;

  assert!(
    idle.iter().all(|held| (1..=threads).contains(held)),
    "{idle:?} buffers after each scan: one per thread at most, kept for the next scan"
  );

  Ok(())
}

#[test]
fn a_part_longer_than_a_read_buffer_is_read_whole() -> TestResult {
  let dir = crate::testing::tempdir()?;

  // Two and a half buffers of elements, NaN on both sides of each buffer's edge and at the very end.
  let elements = BUFFER_BYTES / 4 * 5 / 2;
  let mut values = vec![0.5_f32; elements];
  let edge = BUFFER_BYTES / 4;
  values[edge - 1..=edge].fill(f32::NAN);
  values[2 * edge - 3..2 * edge + 3].fill(f32::NAN);
  values[elements - 1] = f32::NAN;

  let parts = [part(dir.path(), "part-0.npy", &values)?];
  let (runs, report) = scanned(&parts, RANGE_BYTES)?;

  assert_eq!(
    runs,
    [
      [0, code(edge) - 1, 2],
      [0, code(2 * edge) - 3, 6],
      [0, code(elements) - 1, 1]
    ]
  );

  assert_eq!((report.elements, report.nan, report.runs), (elements as u64, 9, 3));

  // The same with a range that ends in the middle of a buffer.
  assert_eq!(scanned(&parts, BUFFER_BYTES + 4096)?.0, runs);

  Ok(())
}

#[test]
fn the_runs_are_the_same_bytes_on_one_thread_as_on_every_core() -> TestResult {
  let dir = crate::testing::tempdir()?;
  let mut values = vec![1.0_f32; 40_000];

  for start in (0..values.len()).step_by(997) {
    let end = (start + start % 13).min(values.len());
    values[start..end].fill(f32::NAN);
  }

  let parts = [
    part(dir.path(), "part-0.npy", &values)?,
    part(dir.path(), "part-1.npy", &values[..10_000])?,
  ];

  let build = |threads: usize| -> Result<_, Box<dyn std::error::Error>> {
    let out = crate::testing::tempdir()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let (entry, report) = pool.install(|| scan_recording(&parts, 4096, &Cancel::new(), out.path()))?;

    Ok((entry.blake3, entry.bytes, report))
  };

  assert_eq!(build(1)?, build(8)?);

  Ok(())
}

#[test]
fn a_part_that_does_not_hold_f32_is_refused_not_read_as_f32() -> TestResult {
  let dir = crate::testing::tempdir()?;
  // Every i32 here has the bit pattern of an f32 NaN.
  NpyWriter::write_array(dir.path(), "part-0.npy", &[4, 1], &[0x7fc0_0000_i32; 4])?;

  let out = crate::testing::tempdir()?;
  let refused = scan_recording(
    &[dir.path().join("part-0.npy")],
    RANGE_BYTES,
    &Cancel::new(),
    out.path(),
  );

  assert!(matches!(refused, Err(ViewError::Ir(_))), "{refused:?}");

  Ok(())
}

#[test]
fn a_scan_stops_when_its_token_fires_and_publishes_nothing() -> TestResult {
  let dir = crate::testing::tempdir()?;
  let parts = [part(dir.path(), "part-0.npy", &vec![f32::NAN; 40_000])?];

  let cancel = Cancel::new();
  cancel.cancel();

  let out = crate::testing::tempdir()?;
  let stopped = scan_recording(&parts, 4096, &cancel, out.path());

  assert!(matches!(stopped, Err(ViewError::Cancelled)), "{stopped:?}");

  Ok(())
}

/// Writes a dataset's NaN runs artifact by hand and opens it for two recordings.
fn open(runs: &[[i64; part_run::WIDTH]], reports: &[NanReport]) -> Result<NanTable, ViewError> {
  let dir = crate::testing::tempdir().map_err(|error| ViewError::Request(error.to_string()))?;

  write_rows(dir.path(), RUNS, runs)?;
  write_json(dir.path(), REPORT, &reports)?;

  NanTable::open(dir.path(), "eeg", key("test.nan"), 2)
}

#[test]
fn a_runs_table_that_breaks_what_its_readers_rely_on_is_refused() {
  let report = |elements: u64| NanReport {
    has_stream: true,
    elements,
    ..NanReport::default()
  };

  let reports = [report(100), report(50)];
  let runs = [[0, 0, 10, 5], [0, 1, 0, 2], [1, 0, 40, 10]];

  assert!(open(&runs, &reports).is_ok(), "the well-formed table opens");

  let refused = |runs: &[[i64; part_run::WIDTH]], reports: &[NanReport], why: &str| {
    assert!(matches!(open(runs, reports), Err(ViewError::Ir(_))), "{why}");
  };

  refused(&runs, &reports[..1], "one report for two recordings");
  refused(&[runs[1], runs[0], runs[2]], &reports, "runs out of order");
  refused(&[[0, 0, 10, 5], [0, 0, 14, 2], runs[2]], &reports, "runs that overlap");

  refused(
    &[runs[0], runs[1], [1, 0, 45, 10]],
    &reports,
    "a run past its recording's elements",
  );

  refused(&[[0, 0, 10, 0], runs[1], runs[2]], &reports, "an empty run");
  refused(&[[0, 0, -1, 5], runs[1], runs[2]], &reports, "a run before its part");

  refused(
    &[runs[0], runs[1], [2, 0, 0, 1]],
    &reports,
    "a run of a recording that does not exist",
  );

  refused(&[[-1, 0, 0, 1], runs[0], runs[1]], &reports, "a negative recording");
}
