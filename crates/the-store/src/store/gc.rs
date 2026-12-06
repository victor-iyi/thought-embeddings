//! Garbage collection: removing the artifacts no pin reaches, then sweeping the staging and quarantine entries that
//! interrupted runs and failed reads left behind.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Duration;

use rayon::prelude::*;
use serde::Serialize;

use super::sweep::is_older;
use super::{Store, now_unix_ms, unique_name};
use crate::cancel::Cancel;
use crate::error::{StoreError, io};
use crate::key::Key;
use crate::manifest::Manifest;

/// Options for garbage collection, for [`Store::gc`].
///
/// The default only reports, removes staging older than a day, and spares artifacts younger than an hour.
///
/// # Examples
///
/// ```
/// use std::time::Duration;
///
/// use the_store::GcOptions;
///
/// let report_only = GcOptions::default();
/// assert!(!report_only.apply);
/// assert_eq!(report_only.min_age, Duration::from_hours(1));
///
/// // Delete for real, keeping the default ages.
/// let apply = GcOptions { apply: true, ..GcOptions::default() };
/// assert_eq!(apply.staging_older_than, Duration::from_hours(24));
/// ```
#[derive(Clone, Copy, Debug)]
pub struct GcOptions {
  /// Delete for real; otherwise only report.
  pub apply: bool,
  /// Staging directories (and quarantined artifacts) older than this are removed, unless their producer still holds
  /// the key's lock.
  pub staging_older_than: Duration,
  /// Artifacts younger than this are never collected, so a result produced moments ago is safe before it is pinned.
  pub min_age: Duration,
}

impl Default for GcOptions {
  fn default() -> Self {
    Self {
      apply: false,
      staging_older_than: Duration::from_hours(24),
      min_age: Duration::from_hours(1),
    }
  }
}

/// What garbage collection found (and removed, when applied), from [`Store::gc`].
///
/// Serialises to JSON as it is, for `the --json store gc`. [`Store::gc`] has an example.
#[derive(Clone, Debug, Default, Serialize)]
pub struct GcReport {
  /// Artifacts reachable from a pin.
  pub kept: usize,
  /// Artifacts not reachable from any pin, oldest first: the ones removed, when applied.
  pub unreachable: Vec<Key>,
  /// Bytes those artifacts hold.
  pub unreachable_bytes: u64,
  /// Stale staging directories.
  pub stale_staging: usize,
  /// Unreachable artifacts kept because they are younger than `min_age` or their key is locked.
  pub spared: usize,
  /// Old quarantined artifacts.
  pub old_quarantine: usize,
  /// Records in the source-fingerprint cache that can never answer again: their source file is gone (on a drive
  /// that is still there), or they were left torn or half-written.
  pub gone_sources: usize,
  /// Whether anything was deleted.
  pub applied: bool,
}

/// What garbage collection keeps of one manifest: enough to follow pins through inputs and to judge the rest.
struct Summary {
  /// The artifact.
  key: Key,
  /// The keys its recipe names as inputs.
  inputs: Vec<Key>,
  /// The size of its files.
  bytes: u64,
  /// When it was published, milliseconds since the Unix epoch.
  created_unix_ms: u64,
}

impl Summary {
  /// What garbage collection keeps of `manifest`.
  fn of(manifest: &Manifest) -> Self {
    Self {
      key: manifest.key,
      bytes: manifest.total_bytes(),
      created_unix_ms: manifest.created_unix_ms,
      inputs: manifest.recipe.inputs.clone(),
    }
  }
}

/// What became of one unreachable artifact when garbage collection was applied.
enum Collected {
  /// Its directory and stamp are gone.
  Removed,
  /// A producer or fetcher holds its key's lock: left alone.
  Locked,
  /// Not looked at: the collection was cancelled first.
  Cancelled,
}

impl Store {
  /// Collects garbage: the artifacts no pin reaches, and what interrupted runs left behind.
  ///
  /// An artifact is reachable when a pin names it, or when a reachable artifact's recipe names it as an input.
  /// Everything else goes, with stale staging directories, old quarantined copies and the fingerprint records of
  /// source files that are gone. Nothing is deleted unless `options.apply` is set: the default only reports.
  ///
  /// # Errors
  ///
  /// [`StoreError::GcRefused`] if any manifest or pin is unreadable (a manifest in another format included), since
  /// reachability cannot then be known, and [`StoreError::Io`] if the store cannot be listed or an entry cannot be
  /// removed. A forced [`Store::verify`] quarantines the unreadable artifacts.
  ///
  /// A collection that removes (`options.apply`) and [`Store::pin`] exclude each other: a pin waits for the
  /// collection to end, or the collection waits for the pin and then reads it.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::time::Duration;
  ///
  /// use the_store::{Determinism, GcOptions, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.unpinned", Producer::built_in("doc-example", "1"));
  /// store.get_or_create(&recipe, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("x.txt"), "x")?))?;
  ///
  /// // A dry run names what would go; nothing is deleted. `min_age` zero: even an artifact made just now counts.
  /// let options = GcOptions { min_age: Duration::ZERO, ..GcOptions::default() };
  /// let dry = store.gc(options)?;
  /// assert_eq!(dry.unreachable, [recipe.key()]);
  /// assert!(!dry.applied && store.contains(&recipe.key()));
  ///
  /// let applied = store.gc(GcOptions { apply: true, ..options })?;
  /// assert_eq!(applied.unreachable, [recipe.key()]);
  /// assert!(!store.contains(&recipe.key()));
  /// # Ok(())
  /// # }
  /// ```
  pub fn gc(&self, options: GcOptions) -> Result<GcReport, StoreError> {
    self.gc_cancellable(options, &Cancel::new())
  }

  // Removals are idempotent, so stopping part-way loses nothing: what went was unreachable, and a rerun finds the
  // rest. Artifacts go in parallel, each under its own key's lock; the report lists them in the order they were
  // judged (oldest first), whatever the number of threads.
  /// [`Store::gc`], stopping at the next artifact or entry once `cancel` is set.
  ///
  /// `cancel` is checked before the store is read, and before each artifact and each group of staging or quarantine
  /// entries is removed.
  ///
  /// # Errors
  ///
  /// As [`Store::gc`], plus [`StoreError::Cancelled`] if `cancel` stopped it before it finished. What was removed
  /// before then stays removed; run it again to collect the rest. When an entry cannot be removed, others may be
  /// gone by the time the error is returned.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Cancel, GcOptions, Store, StoreError};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let cancel = Cancel::new();
  /// assert_eq!(store.gc_cancellable(GcOptions::default(), &cancel)?.kept, 0);
  ///
  /// cancel.cancel();
  /// assert!(matches!(store.gc_cancellable(GcOptions::default(), &cancel), Err(StoreError::Cancelled)));
  /// # Ok(())
  /// # }
  /// ```
  pub fn gc_cancellable(&self, options: GcOptions, cancel: &Cancel) -> Result<GcReport, StoreError> {
    cancel.check()?;

    // Held from before the pins are read until the last removal: a pin written meanwhile would name an artifact this
    // collection already judged unreachable. A report removes nothing, so it leaves pins free.
    let _exclusive = if options.apply { Some(self.gc_lock(true)?) } else { None };

    let (artifacts, unreadable) = self.read_manifests(|manifest| Summary::of(&manifest))?;
    let (mut report, unreachable) = self.judge(artifacts, &unreadable, options)?;

    if options.apply {
      let collected: Vec<Result<Collected, StoreError>> = unreachable
        .par_iter()
        .map(|(key, _)| self.collect(key, cancel))
        .collect();

      let mut cancelled = false;

      for ((key, bytes), collected) in unreachable.into_iter().zip(collected) {
        match collected? {
          Collected::Removed => {
            report.unreachable.push(key);
            report.unreachable_bytes += bytes;
          }
          Collected::Locked => report.spared += 1,
          Collected::Cancelled => cancelled = true,
        }
      }

      if cancelled {
        return Err(StoreError::Cancelled);
      }
    } else {
      report.unreachable_bytes = unreachable.iter().map(|(_, bytes)| bytes).sum();
      report.unreachable = unreachable.into_iter().map(|(key, _)| key).collect();
    }

    self.sweep_leftovers(&mut report, options, cancel)?;

    Ok(report)
  }

  // Only a report is safe from manifests read earlier: an artifact published since, with a pin that reaches inputs
  // this list calls unreachable, would lose them to a removal, so nothing is removed here whatever `apply` says.
  /// What [`Store::gc`] would find, from the manifests a [`Store::scan`] already returned: no manifest is read again,
  /// and nothing is removed.
  ///
  /// `manifests` and `unreadable` are the scan's two lists. `options.apply` is ignored, and the report says
  /// `applied: false`; its ages are used as [`Store::gc`] uses them. Pins, staging, quarantine and the source records
  /// are read now.
  ///
  /// # Errors
  ///
  /// As [`Store::gc`]: [`StoreError::GcRefused`] if `unreadable` is not empty or a pin is unreadable, and
  /// [`StoreError::Io`] if the store cannot be listed.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::time::Duration;
  ///
  /// use the_store::{Determinism, GcOptions, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.unpinned", Producer::built_in("doc-example", "1"));
  /// store.get_or_create(&recipe, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("x.txt"), "x")?))?;
  ///
  /// let (manifests, unreadable) = store.scan()?;
  /// let options = GcOptions { apply: true, min_age: Duration::ZERO, ..GcOptions::default() };
  /// let report = store.gc_report(&manifests, &unreadable, options)?;
  ///
  /// assert_eq!(report.unreachable, [recipe.key()]);
  /// assert!(!report.applied && store.contains(&recipe.key()), "a report only");
  /// # Ok(())
  /// # }
  /// ```
  pub fn gc_report(
    &self,
    manifests: &[Manifest],
    unreadable: &[Key],
    options: GcOptions,
  ) -> Result<GcReport, StoreError> {
    let options = GcOptions {
      apply: false,
      ..options
    };
    let artifacts = manifests.iter().map(Summary::of).collect();
    let (mut report, unreachable) = self.judge(artifacts, unreadable, options)?;

    report.unreachable_bytes = unreachable.iter().map(|(_, bytes)| bytes).sum();
    report.unreachable = unreachable.into_iter().map(|(key, _)| key).collect();
    self.sweep_leftovers(&mut report, options, &Cancel::new())?;

    Ok(report)
  }

  /// Sorts the artifacts into kept, spared and unreachable: the report with `kept` and `spared` counted, and the
  /// unreachable artifacts with their bytes, oldest first.
  ///
  /// # Errors
  ///
  /// [`StoreError::GcRefused`] if `unreadable` is not empty or a pin is unreadable, [`StoreError::Io`] if the pins
  /// cannot be listed.
  fn judge(
    &self,
    mut artifacts: Vec<Summary>,
    unreadable: &[Key],
    options: GcOptions,
  ) -> Result<(GcReport, Vec<(Key, u64)>), StoreError> {
    // An unreadable manifest hides the inputs it would keep alive, so nothing can be called unreachable past one.
    if !unreadable.is_empty() {
      let keys: Vec<String> = unreadable.iter().map(Key::to_hex).collect();

      return Err(StoreError::GcRefused(format!(
        "unreadable manifest for {}",
        keys.join(", ")
      )));
    }

    // Oldest first, and in key order within one millisecond: the order the report lists artifacts in.
    artifacts.sort_by_key(|artifact| artifact.created_unix_ms);

    let by_key: HashMap<Key, &[Key]> = artifacts
      .iter()
      .map(|artifact| (artifact.key, artifact.inputs.as_slice()))
      .collect();

    let mut reachable = HashSet::new();
    let mut stack: Vec<Key> = self.read_pins(true, "")?.into_iter().map(|(_, key)| key).collect();

    while let Some(key) = stack.pop() {
      if reachable.insert(key)
        && let Some(inputs) = by_key.get(&key)
      {
        stack.extend(inputs.iter().copied());
      }
    }

    let mut report = GcReport {
      applied: options.apply,
      ..GcReport::default()
    };

    let now = now_unix_ms();
    let min_age_ms = u64::try_from(options.min_age.as_millis()).unwrap_or(u64::MAX);
    let mut unreachable = Vec::new();

    for artifact in &artifacts {
      if reachable.contains(&artifact.key) {
        report.kept += 1;
      } else if now.saturating_sub(artifact.created_unix_ms) < min_age_ms {
        report.spared += 1;
      } else {
        unreachable.push((artifact.key, artifact.bytes));
      }
    }

    Ok((report, unreachable))
  }

  // After the artifacts, not beside them: a quarantined copy is named after its artifact's key, and a sweep that met
  // that key locked by a removal would spare the copy.
  /// Counts (and, when `options.apply` is set, removes) stale staging, old quarantine entries and the source records
  /// that can never answer again, into `report`.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if an entry cannot be listed or removed, [`StoreError::Cancelled`] if `cancel` is set.
  fn sweep_leftovers(&self, report: &mut GcReport, options: GcOptions, cancel: &Cancel) -> Result<(), StoreError> {
    let old = |path: &Path, _named: bool| is_older(path, options.staging_older_than);
    report.stale_staging = self.sweep_entries("tmp", old, options.apply, cancel)?.stale;
    report.old_quarantine = self.sweep_entries("quarantine", old, options.apply, cancel)?.stale;
    report.gone_sources = self.prune_sources(options.apply, options.staging_older_than, cancel)?;

    Ok(())
  }

  // The directory leaves the objects by one rename, which unpublishes it whole: a crash during the removal that
  // follows leaves a key-named entry in `tmp/`, which a sweep removes, never a manifest over half its files. The lock
  // file goes last, while it is still held, after which the next locker of the key makes a new one.
  /// Removes one unreachable artifact, its stamp and its lock file, unless `cancel` is set or its key is locked.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the key's lock file cannot be opened or removed, or the artifact's directory cannot be
  /// moved out of the objects or removed.
  fn collect(&self, key: &Key, cancel: &Cancel) -> Result<Collected, StoreError> {
    if cancel.is_cancelled() {
      return Ok(Collected::Cancelled);
    }

    // Holding the key's lock keeps a producer from re-creating this key while it is being removed.
    // Renames and removals only, nothing fanned out: the section needs no lent pool.
    let Some(lock) = self.try_lock_unfanned(key)? else {
      return Ok(Collected::Locked);
    };

    let dir = self.object_dir(key);
    let doomed = self.root.join("tmp").join(unique_name(key));

    match fs::rename(&dir, &doomed) {
      Ok(()) => {}
      // Quarantined by a reader since it was listed: nothing is published to remove.
      Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
      Err(source) => return Err(StoreError::Io { path: dir, source }),
    }

    let _ = fs::remove_file(self.stamp_path(key));

    if doomed.exists() {
      fs::remove_dir_all(&doomed).map_err(io(&doomed))?;
    }

    self.unlink_lock(key, lock)?;

    Ok(Collected::Removed)
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::testing::TestResult;
  use crate::{Determinism, Producer, Recipe};

  #[test]
  fn a_cancel_stops_a_collection_before_each_artifact() -> TestResult {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let recipe = Recipe::new("test.gc", Producer::built_in("test", "1"));

    let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
      Ok(fs::write(dir.join("a.txt"), "x")?)
    })?;

    let cancel = Cancel::new();
    cancel.cancel();

    assert!(matches!(store.collect(&artifact.key(), &cancel)?, Collected::Cancelled));
    assert!(store.contains(&artifact.key()), "a cancelled removal removes nothing");

    assert!(matches!(
      store.collect(&artifact.key(), &Cancel::new())?,
      Collected::Removed
    ));

    assert!(!store.contains(&artifact.key()));

    Ok(())
  }
}
