//! What a reader opens: the system files it reads, sealed and live, and none when it is asked for none.

use std::path::{Path, PathBuf};

use the_store::Store;

use super::{ReadOptions, RunReader};
use crate::error::RunsError;
use crate::event::Why;
use crate::probe::SystemSample;
use crate::testing::{Attempt, EPOCH, Synthetic};

/// The segments of the run a reader's count is taken on.
const READER_SEGMENTS: u64 = 64;

/// A run of [`READER_SEGMENTS`] segments, each with one system sample, and its store's folder.
fn sampled_run(seed: u64) -> Result<(tempfile::TempDir, Store, Attempt), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  let mut attempt = Attempt::start(
    &store,
    &Synthetic {
      seed,
      segments: 1,
      units: 1,
      ..Synthetic::default()
    },
  )?;

  for index in 0..READER_SEGMENTS {
    attempt.work(1)?;
    attempt.sample(&SystemSample {
      t: 1_700_000_000.0 + f64::from(u32::try_from(index)?),
      cpu: Some(0.5),
      ..SystemSample::default()
    })?;
    attempt.seal(Why::Cadence)?;
  }

  Ok((root, store, attempt))
}

#[test]
fn a_reader_counts_the_system_files_it_opens() -> Result<(), Box<dyn std::error::Error>> {
  let (root, store, attempt) = sampled_run(4_100)?;
  let before = opened::system_under(root.path());

  let reader = RunReader::open(&store, &attempt.run(), EPOCH)?;
  let count = opened::system_under(root.path()) - before;

  println!("reader/open: {count} system files opened for {READER_SEGMENTS} segments");

  assert_eq!(reader.system().len() as u64, READER_SEGMENTS, "every sample is read");
  assert!(
    count as u64 >= READER_SEGMENTS,
    "one system file per sealed segment at least"
  );

  let before = opened::system_under(root.path());
  let bare = RunReader::open_with(&store, &attempt.run(), EPOCH, ReadOptions { system: false })?;

  assert_eq!(opened::system_under(root.path()) - before, 0, "no system file opened");
  assert_eq!(bare.system(), []);
  assert_eq!(bare.live_samples(), 0);

  Ok(())
}

/// The lines a reader holds, by `seq`, attempt and whether lost.
fn lines(reader: &RunReader) -> Vec<(u64, u32, bool)> {
  reader
    .lines()
    .iter()
    .map(|read| (read.line.seq, read.attempt, read.lost))
    .collect()
}

/// Sets the permission bits of `path`.
#[cfg(unix)]
fn chmod(path: &Path, mode: u32) -> std::io::Result<()> {
  use std::os::unix::fs::PermissionsExt;

  std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
}

#[cfg(unix)]
#[test]
fn a_reader_without_system_reads_no_system_file() -> Result<(), Box<dyn std::error::Error>> {
  use std::os::unix::fs::PermissionsExt;

  let (root, store, mut attempt) = sampled_run(4_101)?;
  let run = attempt.run();

  // A live sample past the last seal, so the open stretch's system file holds one.
  attempt.sample(&SystemSample {
    t: 1_800_000_000.0,
    ..SystemSample::default()
  })?;

  let intact = RunReader::open(&store, &run, EPOCH)?;
  assert!(intact.live_samples() > 0, "a live sample is read");

  // The live file alone: a sealed one whose mode changed is re-hashed by the store on its next `get`, which fails
  // whatever the reader asks. That no sealed system file is opened is counted instead.
  let live = crate::journal::list(&crate::live::folder(&store, &run)?)?
    .system
    .pop()
    .ok_or("a live system file")?;
  let locked: [PathBuf; 1] = [live];
  let modes = locked
    .iter()
    .map(|path| Ok(std::fs::metadata(path)?.permissions().mode()))
    .collect::<std::io::Result<Vec<u32>>>()?;
  let restore = || {
    locked
      .iter()
      .zip(&modes)
      .try_for_each(|(path, mode)| chmod(path, *mode))
  };

  for path in &locked {
    chmod(path, 0o000)?;
  }

  // Root reads what no one may: nothing here can be shown then.
  if std::fs::read(&locked[0]).is_ok() {
    restore()?;

    return Ok(());
  }

  let bare = RunReader::open_with(&store, &run, EPOCH, ReadOptions { system: false });
  let whole = RunReader::open(&store, &run, EPOCH);
  restore()?;

  let before = opened::system_under(root.path());
  let counted = RunReader::open_with(&store, &run, EPOCH, ReadOptions { system: false })?;

  assert_eq!(lines(&bare?), lines(&intact), "the same lines without the system files");
  assert_eq!(lines(&counted), lines(&intact));
  assert_eq!(
    opened::system_under(root.path()) - before,
    0,
    "no sealed or live system file opened"
  );
  assert!(matches!(whole, Err(RunsError::Io { .. })), "{whole:?}");

  Ok(())
}

/// The system files readers of this test binary opened, by path: a test counts those under its own folder.
pub(crate) mod opened {
  use std::path::{Path, PathBuf};
  use std::sync::Mutex;

  /// Every system file opened so far.
  static SYSTEM: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

  /// Counts one system file opened at `path`.
  pub(crate) fn system(path: &Path) {
    SYSTEM
      .lock()
      .unwrap_or_else(std::sync::PoisonError::into_inner)
      .push(path.to_path_buf());
  }

  /// The system files opened so far under `root`.
  pub(crate) fn system_under(root: &Path) -> usize {
    SYSTEM
      .lock()
      .unwrap_or_else(std::sync::PoisonError::into_inner)
      .iter()
      .filter(|path| path.starts_with(root))
      .count()
  }
}
