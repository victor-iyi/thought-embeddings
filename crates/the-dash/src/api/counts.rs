//! Exact counts of the API's own work, for the tests: reader opens, view builds and report reads, each by store root,
//! so tests that run at once each read their own.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// What was counted for one store.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counted {
  /// Run readers opened.
  pub(crate) opens: usize,
  /// Per-run views built.
  pub(crate) builds: usize,
  /// `report.json` files read.
  pub(crate) reports: usize,
  /// Run listings made.
  pub(crate) listings: usize,
  /// Plan files read.
  pub(crate) plans: usize,
  /// Views built on a thread of the store's call lane.
  pub(crate) builds_on_call_lane: usize,
  /// Views built off the call lane and the runtime: on the global rayon pool, where a server builds them.
  pub(crate) builds_on_pool: usize,
}

/// Every count, by store root.
static COUNTED: Mutex<Option<HashMap<PathBuf, Counted>>> = Mutex::new(None);

/// Adds to the counts of the store at `root`.
fn add(root: &Path, change: impl FnOnce(&mut Counted)) {
  let mut counted = crate::locked(&COUNTED);
  change(counted.get_or_insert_default().entry(root.to_owned()).or_default());
}

/// A reader of a run was opened on the store at `root`.
pub(crate) fn opened(root: &Path) {
  add(root, |counted| counted.opens += 1);
}

/// A view was built on the store at `root`.
pub(crate) fn built(root: &Path) {
  let on_call_lane = the_store::io::pool(the_store::io::Lane::Call)
    .current_thread_index()
    .is_some();
  let on_pool = !on_call_lane && !the_store::io::on_runtime();

  add(root, |counted| {
    counted.builds += 1;
    counted.builds_on_call_lane += usize::from(on_call_lane);
    counted.builds_on_pool += usize::from(on_pool);
  });
}

/// A report was read on the store at `root`.
pub(crate) fn report_read(root: &Path) {
  add(root, |counted| counted.reports += 1);
}

/// The runs of the store at `root` were listed.
pub(crate) fn listed(root: &Path) {
  add(root, |counted| counted.listings += 1);
}

/// A plan file of the store at `root` was read.
pub(crate) fn plan_read(root: &Path) {
  add(root, |counted| counted.plans += 1);
}

/// What was counted for the store at `root` so far.
pub(crate) fn of(root: &Path) -> Counted {
  crate::locked(&COUNTED)
    .as_ref()
    .and_then(|counted| counted.get(root).copied())
    .unwrap_or_default()
}
