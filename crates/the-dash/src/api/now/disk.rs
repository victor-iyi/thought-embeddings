//! The warning for a store whose disk is nearly full: which disk holds the store, when it counts as full, and the
//! words the Now page prints.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde::Serialize;

use self::watch::Watch;
use crate::api::sourced::Source;

mod watch;

// Either bound alone is wrong: a percentage is too lax on a large disk (5% of 8 TB is 400 GB), a size too lax on a
// small one (10 GiB is most of a 32 GiB volume), so the warning fires on whichever is hit first.
/// The share of the disk, in percent, under which the free space is a warning.
const MIN_FREE_PERCENT: u128 = 5;

/// The free bytes under which the disk is a warning, whatever its size.
const MIN_FREE_BYTES: u64 = 10 << 30;

/// Bytes in a GiB.
const GIB: u64 = 1 << 30;

/// What was read of one disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Reading {
  /// Bytes free to this user.
  pub(super) free: u64,
  /// Bytes on the disk.
  pub(super) total: u64,
  /// Where the disk is mounted.
  pub(super) mount: PathBuf,
}

/// A warning about the store itself rather than one run: the disk it lives on is nearly full.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct StoreAttention {
  /// A short stable code.
  code: &'static str,
  /// The words.
  text: String,
  /// Bytes free.
  free: u64,
  /// Bytes on the disk.
  total: u64,
  /// Where the disk is mounted.
  mount: String,
  /// Where it was read.
  source: Source,
}

/// Whether `free` of `total` bytes is little enough to warn about: under 5% of the disk, or under 10 GiB.
///
/// A disk of no bytes reports nothing: there is nothing on it to run out of.
pub(super) fn nearly_full(free: u64, total: u64) -> bool {
  total > 0 && (free < MIN_FREE_BYTES || u128::from(free) * 100 < u128::from(total) * MIN_FREE_PERCENT)
}

/// The index of the mount point that is the longest prefix of `root`, by whole path components.
pub(super) fn holding<'a>(root: &Path, mounts: impl IntoIterator<Item = &'a Path>) -> Option<usize> {
  mounts
    .into_iter()
    .enumerate()
    .filter(|(_, mount)| root.starts_with(mount))
    .max_by_key(|(_, mount)| mount.components().count())
    .map(|(index, _)| index)
}

/// The disk of `disks` that holds `root`: the one whose mount point is the longest prefix of it.
pub(super) fn disk_of<'a>(root: &Path, disks: &'a [Reading]) -> Option<&'a Reading> {
  holding(root, disks.iter().map(|disk| disk.mount.as_path())).and_then(|index| disks.get(index))
}

/// The bytes a write to `root` can use now, on the file system that holds it, through any link; `None` when `root`
/// does not exist or its file system does not say.
///
/// # Examples
///
/// ```
/// let root = std::env::temp_dir();
/// let free = the_dash::free_bytes(&root);
///
/// // The temporary folder's file system says how much it holds on every host the tests run on.
/// assert!(free.is_some(), "no free space read for {}", root.display());
/// ```
#[must_use]
pub fn free_bytes(root: &Path) -> Option<u64> {
  read_disk(root).map(|disk| disk.free)
}

/// `bytes` in GiB with one decimal, cut rather than rounded so that a disk just under a bound never prints as on it.
fn gib(bytes: u64) -> String {
  let tenths = u128::from(bytes) * 10 / u128::from(GIB);

  format!("{}.{} GiB", tenths / 10, tenths % 10)
}

/// The warning for `reading` made at `read_unix_ms`, or `None` when the disk has room.
pub(super) fn warning(reading: &Reading, read_unix_ms: u64) -> Option<StoreAttention> {
  if !nearly_full(reading.free, reading.total) {
    return None;
  }

  let mount = reading.mount.display().to_string();

  Some(StoreAttention {
    code: "disk_full",
    text: format!(
      "the store's disk is nearly full: {} free of {} on {mount}",
      gib(reading.free),
      gib(reading.total),
    ),
    free: reading.free,
    total: reading.total,
    mount,
    source: Source::live(Source::STORE, read_unix_ms),
  })
}

/// The file system that holds `root`, through any link: its free and total bytes, and its mount point; `None` when
/// `root` does not exist or the file system does not say.
fn read_disk(root: &Path) -> Option<Reading> {
  let root = root.canonicalize().ok()?;
  let mount = mount_of(&root)?;

  stat_disk(&root, mount)
}

/// The mount point of the file system that holds `root` (already resolved through any link): the highest folder above
/// it on the same device; `None` when `root` does not exist.
#[cfg(unix)]
fn mount_of(root: &Path) -> Option<PathBuf> {
  use std::os::unix::fs::MetadataExt;

  let device = std::fs::metadata(root).ok()?.dev();
  let mut mount = root;

  while let Some(parent) = mount.parent() {
    match std::fs::metadata(parent) {
      Ok(metadata) if metadata.dev() == device => mount = parent,
      _ => break,
    }
  }

  Some(mount.to_path_buf())
}

// The free space a write can use now: the blocks free to an unprivileged user, as `statvfs` counts them. On APFS
// that leaves out purgeable space, which the system frees only on demand, so the warning comes before a write fails.
/// The free and total bytes of the file system that holds `root` (already resolved), mounted at `mount`; `None` when
/// the file system does not say.
#[cfg(unix)]
fn stat_disk(root: &Path, mount: PathBuf) -> Option<Reading> {
  let stat = nix::sys::statvfs::statvfs(root).ok()?;
  let fragment = wide(stat.fragment_size());

  Some(Reading {
    free: wide(stat.blocks_available()).saturating_mul(fragment),
    total: wide(stat.blocks()).saturating_mul(fragment),
    mount,
  })
}

/// No mount where `statvfs` does not exist: nothing is read there.
#[cfg(not(unix))]
fn mount_of(_root: &Path) -> Option<PathBuf> {
  None
}

/// No reading where `statvfs` does not exist: the warning never fires there.
#[cfg(not(unix))]
fn stat_disk(_root: &Path, _mount: PathBuf) -> Option<Reading> {
  None
}

// The block counts are 32 or 64 bits wide depending on the platform; one widening serves both without a cast.
/// `value` as a `u64`.
#[cfg(unix)]
fn wide(value: impl Into<u64>) -> u64 {
  value.into()
}

// Each served store has its own watch: a reading is one `statvfs` of its root, so nothing is shared between stores,
// and the state is bounded by construction (one reading and one reader flag per store).
/// The store's disk as a server watches it: the store root, resolved once, how often the disk is read, and the watch
/// that reads it.
#[derive(Clone, Debug)]
pub(crate) struct StoreDisk {
  /// The store root, through any link, so that it names the disk the store is on.
  root: PathBuf,
  /// How old a reading may be before another starts.
  every: Duration,
  /// The readings of the disk that holds `root`, shared by every clone.
  watch: Arc<Watch>,
}

impl StoreDisk {
  // A served store's root never moves, so the link and the mount are resolved here, once, and each reading is one
  // `statvfs`. A root that does not exist yet has no mount: its readings resolve one until it does.
  /// The disk of the store at `root`, read every `every`; `None` when `every` is `None`, so nothing is ever read.
  pub(crate) fn new(root: &Path, every: Option<Duration>) -> Option<Self> {
    let every = every?;
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let mount = mount_of(&root);
    let read = root.clone();
    let watch = Arc::new(Watch::new(move || {
      let disk = match &mount {
        Some(mount) => stat_disk(&read, mount.clone()),
        None => read_disk(&read),
      };

      disk.map(|disk| vec![disk])
    }));

    Some(Self { root, every, watch })
  }
}

/// The warning for the store `disk` names from the last finished reading of `watch`, starting a new reading when it
/// is older than the cadence; `None` reads nothing and warns of nothing.
fn warnings(watch: &Watch, disk: Option<&StoreDisk>, now_ms: u64) -> Vec<StoreAttention> {
  disk.map_or_else(Vec::new, |disk| watch.scan(&disk.root, disk.every, now_ms))
}

/// The warning for the store `disk` names, from its own watch.
pub(super) fn store_warning(disk: Option<&StoreDisk>) -> Vec<StoreAttention> {
  disk.map_or_else(Vec::new, |disk| {
    warnings(&disk.watch, Some(disk), the_store::now_unix_ms())
  })
}

#[cfg(test)]
mod tests;
