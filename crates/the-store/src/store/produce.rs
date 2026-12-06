//! Producing artifacts: the three ways to get or create one, and the commit that publishes a staging directory.

use std::fs;
use std::path::Path;
use std::time::Instant;

use super::lock::KeyLock;
use super::staging::Staging;
use super::transfer::TierCopy;
use super::verify::unreadable;
use super::{Artifact, Lookup, Outcome, Store, now_unix_ms};
use crate::cancel::Cancel;
use crate::durable::sync_staging;
use crate::error::{BoxError, StoreError, io};
use crate::hashing::hash_files;
use crate::io::{Lane, pool};
use crate::key::{Key, Recipe};
use crate::manifest::{self, Determinism, FORMAT, FileEntry, MANIFEST, Manifest, safe_path};

impl Store {
  // `produce` writes into an empty staging directory; nothing is visible to readers until the files are hashed, the
  // manifest is written last and the directory is renamed into place. Only one producer per key runs at a time on a
  // machine; a second caller waits for the key's lock and then reuses the result. A producer that fails with
  // `StoreError::Cancelled` makes this return `Cancelled`, with its staging removed.
  /// Returns the artifact for `recipe`, running `produce` only if neither the local store nor the remote tier has it.
  ///
  /// The answer is the verified artifact and how it was obtained. Nothing `produce` writes is visible to a reader
  /// until the whole artifact is published. Only one producer of a key runs at a time on a machine: a second caller
  /// waits, then gets the first one's result. A new artifact is uploaded to the remote tier before this returns,
  /// unless a background publisher is attached ([`Store::with_publisher`]): then it returns once the upload is queued.
  ///
  /// # Arguments
  ///
  /// * `determinism` - whether `produce` gives the same bytes every run; recorded in the manifest, and with
  ///   [`Determinism::Exact`] a disagreement with the remote tier's copy is an error.
  /// * `produce` - writes the artifact's files into the empty directory it is given; may create subdirectories, and
  ///   may not write `manifest.json` or a name the OS file browser uses.
  ///
  /// # Errors
  ///
  /// - [`StoreError::Producer`] if `produce` fails, or [`StoreError::Cancelled`] if it was cancelled; nothing is
  ///   published either way.
  /// - [`StoreError::InvalidPath`], [`StoreError::ReservedPath`] or [`StoreError::SpecialFile`] if staging holds
  ///   something the store may not publish; nothing is published.
  /// - [`StoreError::Nondeterministic`] if a deterministic producer's output differs from the remote tier's copy, or
  ///   from a copy another store sharing this root (without sharing its locks) installed first.
  /// - [`StoreError::Corrupt`] if such a concurrently installed copy fails verification (it is quarantined), or a
  ///   fetched copy installed by such a store does.
  /// - [`StoreError::Io`] or [`StoreError::Json`] if the store cannot be read or written, or, for a
  ///   [`Determinism::Exact`] producer, the remote tier's manifest cannot be read; nothing is installed then.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, Outcome, Producer, Recipe, Store, StoreError};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.table", Producer::built_in("doc-example", "1"));
  ///
  /// // A producer that fails publishes nothing, so the next call starts from scratch.
  /// let failed = store.get_or_create(&recipe, Determinism::Exact, |dir| {
  ///   std::fs::write(dir.join("half.csv"), "a,b\n")?;
  ///   Err("ran out of rows".into())
  /// });
  ///
  /// assert!(matches!(failed, Err(StoreError::Producer { .. })));
  /// assert!(!store.contains(&recipe.key()));
  ///
  /// let (artifact, outcome) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
  ///   std::fs::create_dir(dir.join("tables"))?;
  ///   std::fs::write(dir.join("tables/rows.csv"), "a,b\n1,2\n")?;
  ///   Ok(())
  /// })?;
  ///
  /// assert_eq!(outcome, Outcome::Created);
  /// assert_eq!(std::fs::read_to_string(artifact.path("tables/rows.csv")?)?, "a,b\n1,2\n");
  ///
  /// // From now on the recipe is a hit: the producer is not called.
  /// let (_, outcome) = store.get_or_create(&recipe, Determinism::Exact, |_| Err("not called".into()))?;
  /// assert_eq!(outcome, Outcome::Hit);
  /// # Ok(())
  /// # }
  /// ```
  pub fn get_or_create<F>(
    &self,
    recipe: &Recipe,
    determinism: Determinism,
    produce: F,
  ) -> Result<(Artifact, Outcome), StoreError>
  where
    F: FnOnce(&Path) -> Result<(), BoxError> + Send,
  {
    crate::io::assert_off_runtime("Store::get_or_create");
    self.get_or_create_prehashed(recipe, determinism, |dir| produce(dir).map(|()| Vec::new()))
  }

  // Supplied files are checked by size only (their writer hashed the bytes it wrote; `verify --force` re-reads them);
  // every other file in staging is hashed as usual. An entry for a missing file, a repeated entry or a size mismatch
  // fails with `StoreError::Prehashed` and publishes nothing.
  /// [`Store::get_or_create`] for a producer that hashed some files as it wrote them and returns their entries.
  ///
  /// `produce` writes the files and returns the entries of those it hashed: the ones written through
  /// [`NpyWriter`](crate::NpyWriter), [`BlobWriter`](crate::BlobWriter), [`FileWriter`](crate::FileWriter) or
  /// [`write_file`](crate::write_file). The store checks the size of each of those and does not read them back.
  /// Files without an entry are hashed by the store, as usual.
  ///
  /// # Errors
  ///
  /// As [`Store::get_or_create`], plus [`StoreError::Prehashed`] if a returned entry names a missing file, repeats
  /// one or has the wrong size.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, NpyWriter, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.array", Producer::built_in("doc-example", "1"));
  /// let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
  ///   let entry = NpyWriter::write_array(dir, "x.npy", &[3], &[1_u32, 2, 3])?;
  ///   std::fs::write(dir.join("notes.txt"), "hashed by the store")?;
  ///   Ok(vec![entry])
  /// })?;
  /// assert_eq!(artifact.npy("x.npy")?.as_slice::<u32>()?, [1, 2, 3]);
  /// assert_eq!(artifact.manifest.files.len(), 2);
  /// # Ok(())
  /// # }
  /// ```
  pub fn get_or_create_prehashed<F>(
    &self,
    recipe: &Recipe,
    determinism: Determinism,
    produce: F,
  ) -> Result<(Artifact, Outcome), StoreError>
  where
    F: FnOnce(&Path) -> Result<Vec<FileEntry>, BoxError> + Send,
  {
    crate::io::assert_off_runtime("Store::get_or_create_prehashed");
    let key = recipe.key();

    if let Some(artifact) = self.local_copy(&key)? {
      return Ok((artifact, Outcome::Hit));
    }

    // Everything under the key's lock (the producer, the hashing and syncing of the commit) runs apart.
    let (artifact, outcome, upload) = self.apart(|| {
      // Blocks while another producer (or fetcher) of this key runs; it then finds that one's stamped result.
      let lock = self.lock(&key)?;

      let tier = match self.lookup_held(&key, &Cancel::new())? {
        Lookup::Found(artifact, outcome) => return Ok((artifact, outcome, None)),
        Lookup::Missing => TierCopy::Keep,
        Lookup::CorruptOnTier => TierCopy::Replace,
      };

      let staging = self.staging_dir(&key)?;
      let started = Instant::now();
      let supplied = produce(&staging).map_err(|source| producer_error(key, source))?;

      self.commit(key, recipe, determinism, &staging, supplied, started, lock, tier)
    })?;

    // Queued once `apart` has returned and the key's lock is gone: a caller that waits for room holds neither.
    if let Some(copy) = upload {
      self.queue_upload(&artifact, copy);
    }

    Ok((artifact, outcome))
  }

  // The producer runs before its key is known (a source hashed in the same pass that parses it), so it cannot hold the
  // key's lock while it runs. It holds a shared lock on the provisional key instead, from before its staging exists
  // until that staging is installed or removed: `sweep_staging` and `gc` (which need the lock exclusively) then leave
  // the staging alone, while producers with the same hint still run side by side. The key's lock is taken once the
  // recipe is known (provisional, then real: a provisional key never names a recipe, so no cycle can form), and an
  // artifact another caller published meanwhile wins (this run's copy is dropped, reported as `Raced`).
  /// [`Store::get_or_create_prehashed`] for a producer that learns its recipe only by producing.
  ///
  /// `produce` writes the files, then returns the recipe it learned and the entries of the files it hashed as it
  /// wrote them. The work always runs, since the key is not known before it. If the store already holds the key,
  /// the copy just produced is dropped and the outcome is [`Outcome::Raced`].
  ///
  /// `hint` is a stable description of the work (a source path, say). Its hash is the provisional key: it names
  /// the staging directory, and the producer in errors, while no recipe exists yet to name them.
  ///
  /// # Errors
  ///
  /// As [`Store::get_or_create_prehashed`].
  ///
  /// # Examples
  ///
  /// A source is hashed in the same pass that reads it, so the recipe (which takes that hash as an input) exists only
  /// once the output is written:
  ///
  /// ```
  /// use the_store::{BoxError, Determinism, FileEntry, Key, Outcome, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let source = b"bytes read once".as_slice();
  ///
  /// let parse = |dir: &std::path::Path| -> Result<(Recipe, Vec<FileEntry>), BoxError> {
  ///   std::fs::write(dir.join("parsed.txt"), source.to_ascii_uppercase())?;
  ///
  ///   let content = Key::from(blake3::hash(source));
  ///   Ok((Recipe::new("demo.parsed", Producer::built_in("doc-example", "1")).input(content), Vec::new()))
  /// };
  ///
  /// let (first, outcome) = store.create_keyed_after("demo source", Determinism::Exact, parse)?;
  /// assert_eq!(outcome, Outcome::Created);
  ///
  /// // The work ran again before its key was known, so the copy already published wins.
  /// let (again, outcome) = store.create_keyed_after("demo source", Determinism::Exact, parse)?;
  /// assert_eq!((again.key(), outcome), (first.key(), Outcome::Raced));
  /// # Ok(())
  /// # }
  /// ```
  pub fn create_keyed_after<F>(
    &self,
    hint: &str,
    determinism: Determinism,
    produce: F,
  ) -> Result<(Artifact, Outcome), StoreError>
  where
    F: FnOnce(&Path) -> Result<(Recipe, Vec<FileEntry>), BoxError> + Send,
  {
    crate::io::assert_off_runtime("Store::create_keyed_after");
    let provisional = Key::from(blake3::hash(hint.as_bytes()));

    // The producer and the commit run under locks, so apart.
    let (artifact, outcome, upload) = self.apart(|| {
      // Declared before the staging, so it is released only after the staging is installed or removed.
      let _guard = self.lock_shared(&provisional)?;
      let staging = self.staging_dir(&provisional)?;
      let started = Instant::now();
      let (recipe, supplied) = produce(&staging).map_err(|source| producer_error(provisional, source))?;

      let key = recipe.key();
      let lock = self.lock(&key)?;

      let tier = match self.lookup_held(&key, &Cancel::new())? {
        Lookup::Found(artifact, _) => return Ok((artifact, Outcome::Raced, None)),
        Lookup::Missing => TierCopy::Keep,
        Lookup::CorruptOnTier => TierCopy::Replace,
      };

      self.commit(key, &recipe, determinism, &staging, supplied, started, lock, tier)
    })?;

    // As in `get_or_create_prehashed`: queued after `apart`, with no lock held.
    if let Some(copy) = upload {
      self.queue_upload(&artifact, copy);
    }

    Ok((artifact, outcome))
  }

  /// Writes the manifest of a produced staging directory, installs it under the recipe's key and stamps it.
  ///
  /// Releases `lock` once the local copy is in place, then publishes to the remote tier. With a background publisher
  /// it uploads nothing and hands back how to upload instead, for the caller to queue once it has left `apart`.
  ///
  /// # Arguments
  ///
  /// * `key` - `recipe`'s key, which the caller hashed to take the lock; it is not hashed again here.
  /// * `determinism` - recorded in the manifest; [`Determinism::Exact`] checks the remote tier's copy first.
  /// * `supplied` - the producer's prehashed entries.
  /// * `started` - when the producer started, for [`Manifest::wall_ms`].
  /// * `lock` - the key's lock, held by the caller.
  /// * `tier` - whether the remote tier's copy failed verification and is to be replaced by this one.
  ///
  /// # Errors
  ///
  /// [`StoreError::Prehashed`], [`StoreError::InvalidPath`], [`StoreError::ReservedPath`] or
  /// [`StoreError::SpecialFile`] for staging that cannot be published; [`StoreError::Nondeterministic`] for an exact
  /// producer that disagrees with the remote copy or with a copy another store installed first;
  /// [`StoreError::Corrupt`] if that other copy fails verification; [`StoreError::Io`] or [`StoreError::Json`], also
  /// when an exact producer's check cannot read the remote tier's manifest. Nothing of this run is installed when any
  /// is returned.
  #[expect(
    clippy::too_many_arguments,
    reason = "one private step shared by the two producing paths; each argument is a distinct thing they hold"
  )]
  fn commit(
    &self,
    key: Key,
    recipe: &Recipe,
    determinism: Determinism,
    staging: &Staging,
    supplied: Vec<FileEntry>,
    started: Instant,
    lock: KeyLock,
    tier: TierCopy,
  ) -> Result<(Artifact, Outcome, Option<TierCopy>), StoreError> {
    let wall_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let files = collect_files(key, staging, supplied)?;

    let manifest = Manifest {
      format: FORMAT,
      key,
      recipe: recipe.clone(),
      determinism,
      output: manifest::output_hash(&files),
      files,
      wall_ms,
      created_unix_ms: now_unix_ms(),
    };

    let manifest_hash = manifest.write_hashed(staging)?;

    // Durable before the rename makes them visible, so a stamp (written after it) never vouches for lost blocks.
    let mut durable: Vec<String> = manifest.files.iter().map(|file| file.path.clone()).collect();
    durable.push(MANIFEST.to_owned());

    // A deterministic producer that disagrees with the remote copy is reported before anything is installed, so the
    // disagreement is never served as a later hit. The tier is asked on the leaf lane while the flush runs.
    let (checked, synced) = match &self.remote {
      Some(remote) if determinism == Determinism::Exact => {
        let (theirs, synced) = rayon::join(
          || pool(Lane::Leaf).install(|| remote.manifest(&key)),
          || sync_staging(staging, &durable),
        );

        (Some(theirs), synced)
      }
      _ => (None, sync_staging(staging, &durable)),
    };

    let tier = match checked {
      Some(Ok(Some(theirs))) if theirs.output != manifest.output => {
        return Err(StoreError::Nondeterministic {
          key,
          local: manifest.output,
          remote: theirs.output,
        });
      }
      // No copy there: the upload need not read the tier again first.
      Some(Ok(None)) if tier == TierCopy::Keep => TierCopy::Absent,
      Some(Ok(_)) | None => tier,
      // A remote manifest that does not describe this key is not a copy of it.
      Some(Err(error)) if unreadable(&error) => tier,
      // A tier that could not be read has not answered: installing now would serve a disagreement as a hit.
      Some(Err(error)) => return Err(error),
    };

    synced?;

    let dir = self.object_dir(&key);

    let (artifact, outcome) = if self.install(staging, &key)? {
      self.write_stamp(&key, manifest_hash, Self::file_stamps(&dir, &manifest)?)?;
      (Artifact { manifest, dir }, Outcome::Created)
    } else {
      // Another store sharing this root without sharing its locks published first; check its copy and keep it.
      let (theirs, _) = self.verify_inner(&key, &dir, false)?;

      if determinism == Determinism::Exact && theirs.output != manifest.output {
        return Err(StoreError::Nondeterministic {
          key,
          local: manifest.output,
          remote: theirs.output,
        });
      }

      (Artifact { manifest: theirs, dir }, Outcome::Raced)
    };

    // The local copy is complete and stamped: waiters need not wait for the upload.
    drop(lock);

    if self.publishes_later() {
      return Ok((artifact, outcome, Some(tier)));
    }

    self.publish_remote(&artifact, tier);

    Ok((artifact, outcome, None))
  }
}

/// A producer's failure as the store reports it: its own cancellation stays `Cancelled`.
///
/// `key` is the artifact being produced, or the provisional key of a keyed-after producer.
fn producer_error(key: Key, source: BoxError) -> StoreError {
  match source.downcast::<StoreError>() {
    Ok(error) if matches!(*error, StoreError::Cancelled) => StoreError::Cancelled,
    Ok(error) => StoreError::Producer { key, source: error },
    Err(source) => StoreError::Producer { key, source },
  }
}

/// Merges the entries a producer hashed while writing with hashes of every other file in staging.
///
/// Returns every file's entry, sorted by path. Each entry in `supplied` must name a file in staging, once, with its
/// size. `key` is the artifact being produced, for errors.
///
/// # Errors
///
/// [`StoreError::Prehashed`] for a supplied entry that is repeated, names no file or has the wrong size;
/// [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] for a file in staging the store may not publish; and
/// [`StoreError::Io`] if staging cannot be listed or a file hashed.
fn collect_files(key: Key, staging: &Path, supplied: Vec<FileEntry>) -> Result<Vec<FileEntry>, StoreError> {
  let wrong = |path: &str, reason| StoreError::Prehashed {
    key,
    path: path.to_owned(),
    reason,
  };

  let mut known = std::collections::BTreeMap::new();

  for entry in supplied {
    let path = entry.path.clone();

    if known.insert(path.clone(), entry).is_some() {
      return Err(wrong(&path, "supplied twice"));
    }
  }

  let listed = manifest::list_staging_files(staging)?;

  for path in &listed {
    safe_path(path)?;
  }

  let mut files = Vec::with_capacity(listed.len());
  let mut unhashed = Vec::new();

  // One `stat` per supplied file, in order: an artifact holds few files, so handing them to a pool would cost more.
  for path in listed {
    match known.remove(&path) {
      Some(entry) => {
        // A stat, not a hash: the producer hashed these bytes as it wrote them.
        let on_disk = staging.join(safe_path(&path)?);
        let bytes = fs::metadata(&on_disk).map_err(io(&on_disk))?.len();

        if bytes != entry.bytes {
          return Err(wrong(&path, "its size differs from the file in staging"));
        }

        files.push(entry);
      }
      None => unhashed.push(path),
    }
  }

  if let Some(path) = known.keys().next() {
    return Err(wrong(path, "no such file in staging"));
  }

  files.extend(hash_files(staging, &unhashed)?);
  files.sort_by(|a, b| a.path.cmp(&b.path));

  Ok(files)
}
