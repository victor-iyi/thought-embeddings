//! Many keys against the remote tier at once: their manifests in windows, prefetches and pushes spread over the call
//! lane, rows always in the order of the keys asked for.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use super::verify::unreadable;
use super::{Artifact, Pushed, Store};
use crate::cancel::Cancel;
use crate::error::StoreError;
use crate::io::{LONG_CALLS, Lane, lane, pool};
use crate::key::Key;
use crate::manifest::Manifest;

/// Keys [`Store::tier_manifests`] hands the tier in one call, with a cancel looked at between two calls.
const TIER_MANIFEST_WINDOW: usize = 64;

/// One row of a batch, filled by whichever thread worked on its key; empty while that key was skipped.
type Row<T> = Mutex<Option<Result<T, StoreError>>>;

/// Rows of a batch and the lowest index that failed so far.
struct Rows<T> {
  /// One per key.
  rows: Vec<Row<T>>,
  /// The lowest index whose row is an error; `usize::MAX` while none is.
  failed: AtomicUsize,
}

impl<T> Rows<T> {
  /// `count` empty rows.
  fn new(count: usize) -> Self {
    Self {
      rows: (0..count).map(|_| Mutex::new(None)).collect(),
      failed: AtomicUsize::new(usize::MAX),
    }
  }

  /// Sets row `index`.
  fn set(&self, index: usize, row: Result<T, StoreError>) {
    if row.is_err() {
      self.failed.fetch_min(index, Ordering::Relaxed);
    }

    *self.rows[index]
      .lock()
      .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(row);
  }

  /// Whether the work of `index` is still wanted: nothing is cancelled and no lower index failed.
  fn wanted(&self, index: usize, cancel: &Cancel) -> bool {
    !cancel.is_cancelled() && self.failed.load(Ordering::Relaxed) > index
  }

  // Keys are taken in order and a failure stops the ones after it, so every row below the lowest failure is filled:
  // the first row that is not a value, in order, is that failure, or a key skipped for a cancel.
  /// The values in order; the error of the lowest failing index, else [`StoreError::Cancelled`] for a skipped key.
  ///
  /// # Errors
  ///
  /// As above.
  fn finish(self) -> Result<Vec<T>, StoreError> {
    self
      .rows
      .into_iter()
      .map(|row| {
        row
          .into_inner()
          .unwrap_or_else(std::sync::PoisonError::into_inner)
          .unwrap_or(Err(StoreError::Cancelled))
      })
      .collect()
  }
}

// Counted on the calling thread, so a test proves where the keys ran whatever the lane's size.
#[cfg(test)]
thread_local! {
  /// Keys this thread handed over in a batch: `[run here, spawned on the lane]`.
  static HANDED: std::cell::Cell<[usize; 2]> = const { std::cell::Cell::new([0, 0]) };
}

// A call-lane caller runs the key itself: blocked on a permit, its thread could not run the task that holds one, and
// on a one-thread lane no other thread could either.
/// Runs the work of one key of a batch: a task on the call lane holding a [`LONG_CALLS`] permit, taken here first; on
/// the calling thread at once when that thread is itself a call-lane worker.
fn hand_over<'scope>(scope: &rayon::Scope<'scope>, work: impl FnOnce() + Send + 'scope) {
  if lane() == Some(Lane::Call) {
    #[cfg(test)]
    HANDED.with(|handed| handed.set([handed.get()[0] + 1, handed.get()[1]]));

    work();

    return;
  }

  #[cfg(test)]
  HANDED.with(|handed| handed.set([handed.get()[0], handed.get()[1] + 1]));

  let permit = LONG_CALLS.acquire_blocking();

  scope.spawn(move |_| {
    work();
    drop(permit);
  });
}

impl Store {
  /// The tier's manifest of each of `keys`, never the local one; rows in the order of `keys`, `None` where the tier
  /// lacks the key, all `None` without a tier.
  ///
  /// The tier is asked 64 keys at a time ([`Tier::manifests`](crate::Tier::manifests), side by side on a
  /// [`DirTier`](crate::DirTier)); `cancel` is looked at before each window, and no window is asked after one that
  /// failed.
  ///
  /// # Errors
  ///
  /// The error of the lowest index that failed, as [`Store::tier_manifest`] gives it; [`StoreError::Cancelled`]
  /// once `cancel` is set.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Cancel, Determinism, DirTier, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  /// let store = Store::open(root.path())?.with_remote(DirTier::open(drive.path())?);
  /// let (made, absent) = (
  ///   Recipe::new("demo.made", Producer::built_in("doc-example", "1")),
  ///   Recipe::new("demo.absent", Producer::built_in("doc-example", "1")),
  /// );
  /// store.get_or_create(&made, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("x"), "x")?))?;
  ///
  /// let rows = store.tier_manifests(&[absent.key(), made.key()], &Cancel::new())?;
  /// assert!(rows[0].is_none());
  /// assert_eq!(rows[1].as_ref().map(|manifest| manifest.key), Some(made.key()));
  /// # Ok(())
  /// # }
  /// ```
  pub fn tier_manifests(&self, keys: &[Key], cancel: &Cancel) -> Result<Vec<Option<Manifest>>, StoreError> {
    let mut rows = Vec::with_capacity(keys.len());

    self.in_windows(keys, cancel, |window| {
      for row in window {
        rows.push(row?);
      }

      Ok(())
    })?;

    Ok(rows)
  }

  // Never a parallel iterator over the keys on the call lane: idle call threads would take key tasks and then wait
  // for a permit, leaving no thread for a short call. The caller walks the keys and hands each one, with its permit,
  // to the lane.
  /// Brings each of `keys` into the local store from the tier, without producing anything: `true` where a verified
  /// local copy exists after the call (one already there, or one fetched now), `false` where neither the store nor
  /// the tier has the key. Rows in the order of `keys`, whatever the number of threads.
  ///
  /// Keys are taken in order. A key the store already holds is answered on the calling thread; each other key is a
  /// task on the call lane ([`Lane::Call`](crate::io::Lane::Call)) holding one [`LONG_CALLS`] permit, which the
  /// calling thread takes before it hands the key over. So at most `LONG_CALLS` call threads work for prefetches at
  /// once, and the rest stay free for short calls. A caller that is itself a call-lane thread fetches its keys one
  /// after another on that thread, without a permit: the thread is already the caller's, and a key handed to the lane
  /// it stands on could wait for ever on a one-thread lane. A key fetched by two callers at once is fetched once, as
  /// with [`Store::get`].
  ///
  /// # Errors
  ///
  /// The error of the lowest index that failed, as [`Store::get`] gives it; the keys after a failure that were not
  /// handed over yet are not tried, those already handed over finish. [`StoreError::Cancelled`] once `cancel` is set:
  /// the keys not handed over are not tried, and a fetch under way stops and installs nothing.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Cancel, Determinism, DirTier, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let (laptop, drive, colab) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  /// let recipe = Recipe::new("demo.prefetched", Producer::built_in("doc-example", "1"));
  /// let absent = Recipe::new("demo.nowhere", Producer::built_in("doc-example", "1"));
  ///
  /// Store::open(laptop.path())?
  ///   .with_remote(DirTier::open(drive.path())?)
  ///   .get_or_create(&recipe, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("x"), "x")?))?;
  ///
  /// let store = Store::open(colab.path())?.with_remote(DirTier::open(drive.path())?);
  /// assert_eq!(store.prefetch(&[recipe.key(), absent.key()], &Cancel::new())?, [true, false]);
  /// assert!(store.contains(&recipe.key()), "fetched, so the next read is local");
  /// # Ok(())
  /// # }
  /// ```
  pub fn prefetch(&self, keys: &[Key], cancel: &Cancel) -> Result<Vec<bool>, StoreError> {
    let rows = Rows::new(keys.len());

    pool(Lane::Call).in_place_scope(|scope| {
      for (index, key) in keys.iter().enumerate() {
        if !rows.wanted(index, cancel) {
          break;
        }

        // A local hit takes no permit and no lane.
        match self.local_copy(key) {
          Ok(Some(_)) => {
            rows.set(index, Ok(true));
            continue;
          }
          Ok(None) if self.remote.is_none() => {
            rows.set(index, Ok(false));
            continue;
          }
          Ok(None) => {}
          Err(error) => {
            rows.set(index, Err(error));
            break;
          }
        }

        let rows = &rows;
        hand_over(scope, move || rows.set(index, self.fetch_one(key, cancel)));
      }
    });

    rows.finish()
  }

  /// One key of [`Store::prefetch`] that the store does not hold: whether the tier had it and it is installed now.
  ///
  /// # Errors
  ///
  /// As [`Store::get`], and [`StoreError::Cancelled`] once `cancel` is set during the fetch.
  fn fetch_one(&self, key: &Key, cancel: &Cancel) -> Result<bool, StoreError> {
    let Some(remote) = &self.remote else { return Ok(false) };

    // Asked before the lock, as `get` does: a key the tier lacks costs no lock and no pool.
    if !remote.has(key)? {
      return Ok(false);
    }

    self.apart(|| {
      let _lock = self.lock(key)?;

      Ok(self.lookup_held(key, cancel)?.found().is_some())
    })
  }

  /// [`Store::push_one`] of each of `keys`, its parallel form: the answers in the order of `keys`.
  ///
  /// The local copies are verified side by side on the caller's pool, the tier's manifests read in windows (as
  /// [`Store::tier_manifests`] does), and each key the tier lacks is uploaded as a task on the call lane holding one
  /// [`LONG_CALLS`] permit, taken by the calling thread, in the order of `keys` (a caller on the call lane uploads
  /// them itself, in that order, as [`Store::prefetch`] does); each upload is followed by one more read of the tier's
  /// manifest, which tells who won. [`Store::push`] uploads one after another instead.
  ///
  /// # Errors
  ///
  /// The error of the lowest index that failed, as [`Store::push_one`] gives it ([`StoreError::NothingToPush`]
  /// included); the uploads after a known failure that were not handed over yet are not tried, those handed over
  /// finish. [`StoreError::Cancelled`] once `cancel` is set.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Cancel, Determinism, DirTier, Producer, Pushed, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  /// let store = Store::open(root.path())?.with_remote(DirTier::open(drive.path())?);
  /// let recipe = Recipe::new("demo.many", Producer::built_in("doc-example", "1"));
  /// let (artifact, _) = store
  ///   .without_tier()
  ///   .get_or_create(&recipe, Determinism::Recipe, |dir| Ok(std::fs::write(dir.join("x"), "x")?))?;
  ///
  /// let keys = [artifact.key(), artifact.key()];
  /// assert_eq!(store.push_many(&keys[..1], &Cancel::new())?, [Pushed::Uploaded]);
  /// assert_eq!(store.push_many(&keys, &Cancel::new())?, [Pushed::Same, Pushed::Same]);
  /// # Ok(())
  /// # }
  /// ```
  pub fn push_many(&self, keys: &[Key], cancel: &Cancel) -> Result<Vec<Pushed>, StoreError> {
    if self.remote.is_none() {
      return Ok(vec![Pushed::NoTier; keys.len()]);
    }

    cancel.check()?;

    let local: Vec<Result<Artifact, StoreError>> = keys
      .par_iter()
      .map(|key| self.local_copy(key)?.ok_or(StoreError::NothingToPush { key: *key }))
      .collect();

    // Only the keys with a sound local copy are asked about.
    let sound: Vec<Key> = keys
      .iter()
      .zip(&local)
      .filter_map(|(key, local)| local.is_ok().then_some(*key))
      .collect();

    let mut found = self.tier_manifest_rows(&sound, cancel)?.into_iter();
    let rows = Rows::new(keys.len());
    let mut uploads = Vec::new();

    for (index, (key, local)) in keys.iter().zip(local).enumerate() {
      let artifact = match local {
        Ok(artifact) => artifact,
        Err(error) => {
          rows.set(index, Err(error));
          continue;
        }
      };

      match found.next().unwrap_or(Ok(None)) {
        Ok(Some(theirs)) => rows.set(index, self.upload_unless_held(key, &artifact, Ok(Some(theirs)))),
        Err(error) if !unreadable(&error) => rows.set(index, Err(error)),
        absent => uploads.push((index, key, artifact, absent)),
      }
    }

    pool(Lane::Call).in_place_scope(|scope| {
      for (index, key, artifact, absent) in uploads {
        if !rows.wanted(index, cancel) {
          break;
        }

        let rows = &rows;
        hand_over(scope, move || {
          rows.set(index, self.upload_unless_held(key, &artifact, absent));
        });
      }
    });

    rows.finish()
  }

  /// The tier's manifest of each of `keys`, each row as [`Tier::manifest`](crate::Tier::manifest) gives it.
  ///
  /// # Errors
  ///
  /// [`StoreError::Cancelled`] once `cancel` is set.
  fn tier_manifest_rows(
    &self,
    keys: &[Key],
    cancel: &Cancel,
  ) -> Result<Vec<Result<Option<Manifest>, StoreError>>, StoreError> {
    let mut rows = Vec::with_capacity(keys.len());

    self.in_windows(keys, cancel, |window| {
      rows.extend(window);

      Ok(())
    })?;

    Ok(rows)
  }

  /// Asks the tier for the manifests of `keys`, [`TIER_MANIFEST_WINDOW`] at a time, and hands each window's rows to
  /// `each`, in order; all `None` without a tier. `cancel` is looked at before each window.
  ///
  /// # Errors
  ///
  /// [`StoreError::Cancelled`] once `cancel` is set, and the first error of `each`, after which no window is asked.
  fn in_windows(
    &self,
    keys: &[Key],
    cancel: &Cancel,
    mut each: impl FnMut(Vec<Result<Option<Manifest>, StoreError>>) -> Result<(), StoreError>,
  ) -> Result<(), StoreError> {
    for window in keys.chunks(TIER_MANIFEST_WINDOW) {
      cancel.check()?;

      let rows = match &self.remote {
        Some(remote) => remote.manifests(window),
        None => window.iter().map(|_| Ok(None)).collect(),
      };

      each(rows)?;
    }

    Ok(())
  }
}

#[cfg(test)]
mod tests;
