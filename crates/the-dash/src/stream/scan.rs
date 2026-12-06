//! The incremental scan of the run list: each run's summary is read again only when its live folder, its heartbeat or
//! its pins changed, and the whole list is read again on a timer and whenever something new appears.
//!
//! A run's stamp is its live folder's length and mtime, `status.json`'s length, mtime and (on unix) inode, and its
//! pins as content addresses. The inode is there because the heartbeat is replaced by a rename on every write, and a
//! coarse mtime (a network mount) can hide two writes. A process that dies without writing leaves its stamp as it was:
//! the next full listing, at most [`FULL_EVERY`] later, shows it.

#[cfg(test)]
mod tests;

use std::collections::{BTreeSet, HashMap};
use std::fs::Metadata;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime};

use the_runs::error::RunsError;
use the_runs::list::RunSummary;
use the_runs::pins::{PLAN_PREFIX, RUN_PREFIX};
use the_store::{Key, Store};

use crate::error::DashError;

/// The wall time between two full listings of the run list.
pub(crate) const FULL_EVERY: Duration = Duration::from_secs(5);

/// The heartbeat file of a live folder.
const STATUS: &str = "status.json";

/// What one scan did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rescanned {
  /// The run summaries it read.
  pub(crate) summarised: usize,
  /// Whether it read the whole list.
  pub(crate) full: bool,
}

/// A file's length and mtime, and on unix its inode.
type FileStamp = (u64, Option<SystemTime>, u64);

/// What says a run's summary may have changed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Stamp {
  /// The live folder's length and mtime; `None` without one.
  folder: Option<FileStamp>,
  /// The heartbeat's length, mtime and inode; `None` without one.
  status: Option<FileStamp>,
  /// The run's pins, by name.
  pins: Vec<(String, Key)>,
}

/// One known run: its summary as [`the_runs::list::summary`] read it, and the stamp taken before that read.
#[derive(Debug)]
struct Entry {
  /// The stamp.
  stamp: Stamp,
  /// The summary.
  summary: RunSummary,
}

/// What a scan reads before it decides what to summarise again.
struct Looked {
  /// The run pins, by the short id they name.
  pins: HashMap<String, Vec<(String, Key)>>,
  /// The plan pins.
  plans: Vec<(String, Key)>,
  /// The live folders, by run.
  folders: BTreeSet<Key>,
}

/// The run list, kept between scans: raw summaries and stamps by key, the plan pins, and when the last full listing
/// ran.
#[derive(Debug, Default)]
pub(crate) struct Scanner {
  /// Each known run.
  entries: HashMap<Key, Entry>,
  /// The short ids the run pins named at the last scan.
  ids: BTreeSet<String>,
  /// The live folders at the last scan.
  folders: BTreeSet<Key>,
  /// The plan pins at the last scan.
  plans: Vec<(String, Key)>,
  /// When the last full listing ran.
  full_at: Option<Instant>,
}

impl Scanner {
  /// Nothing known yet: the first scan reads the whole list.
  pub(crate) fn new() -> Self {
    Self::default()
  }

  /// Scans the local store at `now`: the whole list on the first scan, [`FULL_EVERY`] after the last full listing,
  /// when a plan pin changed, or when a run id or a live folder appeared; else only the runs whose stamp changed.
  ///
  /// # Errors
  ///
  /// The store's errors, and those of [`the_runs::list()`] and [`the_runs::list::summary`].
  pub(crate) fn next(&mut self, store: &Store, now: Instant) -> Result<Rescanned, DashError> {
    let local = store.without_tier();
    let looked = look(&local)?;

    let appeared = looked.pins.keys().any(|id| !self.ids.contains(id))
      || looked.folders.iter().any(|run| !self.folders.contains(run));
    let full = self
      .full_at
      .is_none_or(|at| now.saturating_duration_since(at) >= FULL_EVERY)
      || looked.plans != self.plans
      || appeared;

    let summarised = if full {
      self.list(&local, &looked)?;
      self.full_at = Some(now);

      self.entries.len()
    } else {
      self.resummarise(&local, &looked)?
    };

    self.ids = looked.pins.keys().cloned().collect();
    self.folders = looked.folders;
    self.plans = looked.plans;

    #[cfg(test)]
    super::counts::read_rows(store.root(), summarised);

    Ok(Rescanned { summarised, full })
  }

  /// The raw summaries, in [`the_runs::list()`]'s order: newest `updated_unix_ms` first, then name, then key.
  pub(crate) fn summaries(&self) -> Vec<RunSummary> {
    let mut summaries: Vec<RunSummary> = self.entries.values().map(|entry| entry.summary.clone()).collect();

    summaries.sort_by(|left, right| {
      right
        .updated_unix_ms
        .cmp(&left.updated_unix_ms)
        .then_with(|| left.name.cmp(&right.name))
        .then_with(|| left.key.cmp(&right.key))
    });

    summaries
  }

  /// Reads the whole list, each run stamped before it.
  ///
  /// # Errors
  ///
  /// As [`Scanner::next`].
  fn list(&mut self, local: &Store, looked: &Looked) -> Result<(), DashError> {
    let area = local.local(the_runs::live::AREA)?;
    let stamps: HashMap<Key, Stamp> = self
      .entries
      .keys()
      .chain(looked.folders.iter())
      .map(|run| (*run, stamp(&area, looked, run)))
      .collect();

    // A run seen for the first time by this listing is stamped after it: its next change shows all the same.
    let listed = super::tail::scan(local)?;

    self.entries = listed
      .into_iter()
      .map(|summary| {
        let stamp = stamps
          .get(&summary.key)
          .cloned()
          .unwrap_or_else(|| stamp(&area, looked, &summary.key));

        (summary.key, Entry { stamp, summary })
      })
      .collect();

    Ok(())
  }

  /// Reads again the summary of each run whose stamp changed, and lets go of a run that is no longer known; the
  /// summaries read.
  ///
  /// # Errors
  ///
  /// As [`Scanner::next`].
  fn resummarise(&mut self, local: &Store, looked: &Looked) -> Result<usize, DashError> {
    let area = local.local(the_runs::live::AREA)?;
    let changed: Vec<(Key, Stamp)> = self
      .entries
      .iter()
      .filter_map(|(run, entry)| {
        let stamp = stamp(&area, looked, run);

        (stamp != entry.stamp).then_some((*run, stamp))
      })
      .collect();

    // A handful of runs at a time, each a few small reads: one after another.
    for (run, stamp) in &changed {
      match the_runs::list::summary(local, run)? {
        Some(summary) => {
          self.entries.insert(
            *run,
            Entry {
              stamp: stamp.clone(),
              summary,
            },
          );
        }
        None => {
          self.entries.remove(run);
        }
      }
    }

    Ok(changed.len())
  }
}

/// The run pins, the plan pins and the live folders of `local`: two pin listings and one directory listing.
///
/// # Errors
///
/// The store's errors, and [`RunsError::Io`] when the live area cannot be listed.
fn look(local: &Store) -> Result<Looked, DashError> {
  let mut pins: HashMap<String, Vec<(String, Key)>> = HashMap::new();

  for (name, key) in local.pins_with_prefix(RUN_PREFIX)? {
    let id = name[RUN_PREFIX.len()..]
      .split('.')
      .next()
      .unwrap_or_default()
      .to_owned();
    pins.entry(id).or_default().push((name, key));
  }

  for named in pins.values_mut() {
    named.sort();
  }

  let plans = local.pins_with_prefix(PLAN_PREFIX)?;
  let area = local.local(the_runs::live::AREA)?;
  let listing = std::fs::read_dir(&area).map_err(|source| RunsError::Io {
    path: area.clone(),
    source,
  })?;
  let mut folders = BTreeSet::new();

  for entry in listing {
    let entry = entry.map_err(|source| RunsError::Io {
      path: area.clone(),
      source,
    })?;

    if let Some(run) = entry.file_name().to_str().and_then(|name| name.parse::<Key>().ok()) {
      folders.insert(run);
    }
  }

  Ok(Looked { pins, plans, folders })
}

/// `run`'s stamp now: two `metadata` calls when it has a live folder under `area`, none otherwise.
fn stamp(area: &Path, looked: &Looked, run: &Key) -> Stamp {
  let pins = looked
    .pins
    .get(the_runs::pins::id(run).to_string().as_str())
    .cloned()
    .unwrap_or_default();

  if !looked.folders.contains(run) {
    return Stamp {
      folder: None,
      status: None,
      pins,
    };
  }

  let folder = area.join(run.to_hex());

  Stamp {
    folder: std::fs::metadata(&folder).ok().as_ref().map(file_stamp),
    status: std::fs::metadata(folder.join(STATUS)).ok().as_ref().map(file_stamp),
    pins,
  }
}

/// A file's length, mtime and inode (0 off unix).
fn file_stamp(metadata: &Metadata) -> FileStamp {
  #[cfg(unix)]
  let inode = std::os::unix::fs::MetadataExt::ino(metadata);
  #[cfg(not(unix))]
  let inode = 0;

  (metadata.len(), metadata.modified().ok(), inode)
}
