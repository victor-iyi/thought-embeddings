//! Counters the tests read back, keyed by a download's partial file: buffers alive, writers in flight, the inode each
//! write went to, the fingerprints recorded, a delay a test puts on every write, and a shorter checkpoint interval.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

/// What a gauge counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Kind {
  /// Buffers of a stream alive at once.
  Buffers,
  /// Leaf write tasks of a partial file in flight at once.
  Writers,
}

/// Each gauge's value now and the most it reached.
static GAUGES: Mutex<BTreeMap<(PathBuf, Kind), (u64, u64)>> = Mutex::new(BTreeMap::new());

/// The inode of each partial file a download opened, in order.
static INODES: Mutex<BTreeMap<PathBuf, Vec<u64>>> = Mutex::new(BTreeMap::new());

/// The files whose fingerprint was recorded.
static RECORDED: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// The delay a test put on every write to a partial file.
static SLOW: Mutex<BTreeMap<PathBuf, Duration>> = Mutex::new(BTreeMap::new());

/// The delay a test put on the hashing of a partial file's kept bytes.
static SLOW_BEGIN: Mutex<BTreeMap<PathBuf, Duration>> = Mutex::new(BTreeMap::new());

/// The checkpoint interval a test set for a partial file, in bytes.
static CHECKPOINTS: Mutex<BTreeMap<PathBuf, u64>> = Mutex::new(BTreeMap::new());

/// One more of `kind` for `path`.
pub(super) fn rise(path: &Path, kind: Kind) {
  let mut gauges = GAUGES.lock().unwrap_or_else(PoisonError::into_inner);
  let (now, most) = gauges.entry((path.to_path_buf(), kind)).or_default();

  *now += 1;
  *most = (*most).max(*now);
}

/// One fewer of `kind` for `path`.
pub(super) fn fall(path: &Path, kind: Kind) {
  let mut gauges = GAUGES.lock().unwrap_or_else(PoisonError::into_inner);

  if let Some((now, _)) = gauges.get_mut(&(path.to_path_buf(), kind)) {
    *now = now.saturating_sub(1);
  }
}

/// The most of `kind` there were at once for `path`.
pub(super) fn most(path: &Path, kind: Kind) -> u64 {
  GAUGES
    .lock()
    .unwrap_or_else(PoisonError::into_inner)
    .get(&(path.to_path_buf(), kind))
    .map_or(0, |(_, most)| *most)
}

/// Records that a download opened the partial file `path`, whose inode is `inode`.
pub(super) fn opened(path: &Path, inode: u64) {
  INODES
    .lock()
    .unwrap_or_else(PoisonError::into_inner)
    .entry(path.to_path_buf())
    .or_default()
    .push(inode);
}

/// The inodes of the partial file `path` each download opened, in order.
pub(super) fn inodes(path: &Path) -> Vec<u64> {
  INODES
    .lock()
    .unwrap_or_else(PoisonError::into_inner)
    .get(path)
    .cloned()
    .unwrap_or_default()
}

/// Records that the fingerprint of `target` was recorded in the store.
pub(super) fn recorded(target: &Path) {
  RECORDED
    .lock()
    .unwrap_or_else(PoisonError::into_inner)
    .push(target.to_path_buf());
}

/// Whether the fingerprint of `target` was recorded.
pub(super) fn was_recorded(target: &Path) -> bool {
  RECORDED
    .lock()
    .unwrap_or_else(PoisonError::into_inner)
    .iter()
    .any(|path| path == target)
}

/// Makes every write to the partial file `path` wait `delay` first.
pub(super) fn slow_writes(path: &Path, delay: Duration) {
  SLOW
    .lock()
    .unwrap_or_else(PoisonError::into_inner)
    .insert(path.to_path_buf(), delay);
}

/// The delay a test put on writes to `path`, if any.
pub(super) fn write_delay(path: &Path) -> Option<Duration> {
  SLOW.lock().unwrap_or_else(PoisonError::into_inner).get(path).copied()
}

/// Makes the hashing of the kept bytes of the partial file `path` take `delay` longer, as a large file would.
pub(super) fn slow_begin(path: &Path, delay: Duration) {
  SLOW_BEGIN
    .lock()
    .unwrap_or_else(PoisonError::into_inner)
    .insert(path.to_path_buf(), delay);
}

/// The delay a test put on hashing the kept bytes of `path`, if any.
pub(super) fn begin_delay(path: &Path) -> Option<Duration> {
  SLOW_BEGIN
    .lock()
    .unwrap_or_else(PoisonError::into_inner)
    .get(path)
    .copied()
}

/// Makes a download to the partial file `path` save a checkpoint every `bytes` instead of the writer's default.
pub(super) fn checkpoint_every(path: &Path, bytes: u64) {
  CHECKPOINTS
    .lock()
    .unwrap_or_else(PoisonError::into_inner)
    .insert(path.to_path_buf(), bytes);
}

/// The checkpoint interval a test set for `path`, if any.
pub(super) fn checkpoint_interval(path: &Path) -> Option<u64> {
  CHECKPOINTS
    .lock()
    .unwrap_or_else(PoisonError::into_inner)
    .get(path)
    .copied()
}
