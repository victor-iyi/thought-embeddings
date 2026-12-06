//! What the stream's tests count: the writes (frames) each subscriber's stream makes, the run summaries each scan of
//! the run list reads, the threads the scans run on, and the locks each tail's batches take. Kept per subscriber, per
//! store and per run, so tests that run side by side never mix their counts.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use the_store::Key;

/// The writes of one subscriber's stream.
#[derive(Clone, Debug, Default)]
pub(crate) struct Writes {
  /// The runs the stream carries.
  pub(crate) runs: BTreeSet<Key>,
  /// Writes of its opening: head, `retry:`, the latest messages and the lines it missed.
  pub(crate) opening: u64,
  /// Writes after its opening.
  pub(crate) after: u64,
  /// Bytes of its opening.
  pub(crate) opening_bytes: u64,
  /// Whether its opening is done.
  pub(crate) opened: bool,
}

/// Every subscriber's writes, by a process-wide subscriber id.
static WRITES: Mutex<Vec<Writes>> = Mutex::new(Vec::new());

/// The run summaries each store's scans read, by the store's root.
static ROWS: Mutex<Option<HashMap<PathBuf, Vec<u64>>>> = Mutex::new(None);

/// The locks each run's poll batches took, by run: (columns, hub).
static LOCKS: Mutex<Option<HashMap<Key, (u64, u64)>>> = Mutex::new(None);

/// The threads each store's scans ran on, by the store's root.
static THREADS: Mutex<Option<HashMap<PathBuf, Vec<String>>>> = Mutex::new(None);

/// A new subscriber carrying `runs`: its process-wide id.
pub(crate) fn subscriber(runs: &BTreeSet<Key>) -> usize {
  let mut writes = crate::locked(&WRITES);
  writes.push(Writes {
    runs: runs.clone(),
    ..Writes::default()
  });

  writes.len() - 1
}

/// One write (a frame) of `bytes` by subscriber `id`.
pub(crate) fn wrote(id: usize, bytes: usize) {
  if let Some(writes) = crate::locked(&WRITES).get_mut(id) {
    if writes.opened {
      writes.after += 1;
    } else {
      writes.opening += 1;
      writes.opening_bytes += bytes as u64;
    }
  }
}

/// Subscriber `id`'s opening is done.
pub(crate) fn opened(id: usize) {
  if let Some(writes) = crate::locked(&WRITES).get_mut(id) {
    writes.opened = true;
  }
}

/// The writes of every subscriber that carried exactly `runs`.
pub(crate) fn writes_of(runs: &BTreeSet<Key>) -> Vec<Writes> {
  crate::locked(&WRITES)
    .iter()
    .filter(|writes| writes.runs == *runs)
    .cloned()
    .collect()
}

/// One scan of the store at `root` read `rows` run summaries.
pub(crate) fn read_rows(root: &Path, rows: usize) {
  crate::locked(&ROWS)
    .get_or_insert_with(HashMap::new)
    .entry(root.to_path_buf())
    .or_default()
    .push(rows as u64);
}

/// The run summaries each scan of the store at `root` read, scan by scan.
pub(crate) fn rows_of(root: &Path) -> Vec<u64> {
  crate::locked(&ROWS)
    .as_ref()
    .and_then(|rows| rows.get(root).cloned())
    .unwrap_or_default()
}

/// A scan of the store at `root` ran on the thread named `name`.
pub(crate) fn scanned_on(root: &Path, name: Option<&str>) {
  crate::locked(&THREADS)
    .get_or_insert_with(HashMap::new)
    .entry(root.to_path_buf())
    .or_default()
    .push(name.unwrap_or_default().to_owned());
}

/// The names of the threads the scans of the store at `root` ran on.
pub(crate) fn scan_threads(root: &Path) -> Vec<String> {
  crate::locked(&THREADS)
    .as_ref()
    .and_then(|threads| threads.get(root).cloned())
    .unwrap_or_default()
}

/// One poll batch of `run` took `columns` locks of the columns and `hub` of the hub.
pub(crate) fn locked_for(run: &Key, columns: u64, hub: u64) {
  let mut locks = crate::locked(&LOCKS);
  let counted = locks.get_or_insert_with(HashMap::new).entry(*run).or_default();

  counted.0 += columns;
  counted.1 += hub;
}

/// The locks `run`'s poll batches took so far: (columns, hub).
pub(crate) fn locks_of(run: &Key) -> (u64, u64) {
  crate::locked(&LOCKS)
    .as_ref()
    .and_then(|locks| locks.get(run).copied())
    .unwrap_or_default()
}
