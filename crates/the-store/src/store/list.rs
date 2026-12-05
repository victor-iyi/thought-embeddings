//! Listings of what the store holds: its keys, its manifests, and the counts behind `the store status`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::Serialize;

use super::aside::is_set_aside;
use super::sweep::is_older;
use super::verify::unreadable;
use super::{GcOptions, Store};
use crate::cancel::Cancel;
use crate::error::{StoreError, WithCauses, io};
use crate::key::Key;
use crate::manifest::{MANIFEST, Manifest};

/// Counts for `the store status`, from [`Store::status`].
///
/// Serialises to JSON as it is, for `the --json store status`.
#[derive(Clone, Debug, Serialize)]
pub struct StoreStatus {
  /// The store's root directory.
  pub root: PathBuf,
  /// Number of published artifacts whose manifest reads.
  pub artifacts: usize,
  /// Published artifacts whose manifest this build cannot read.
  ///
  /// `the store verify` quarantines one that does not parse or does not describe its key. One written in another
  /// manifest format is left alone, and quarantined only by a forced verify.
  pub unreadable: usize,
  /// Total bytes of their files.
  pub bytes: u64,
  /// Number of pins.
  pub pins: usize,
  /// Staging directories left behind by interrupted producers.
  pub stale_staging: usize,
  /// Quarantined (corrupt) artifacts.
  pub quarantined: usize,
  /// Local copies moved to `quarantine/` by [`Store::set_aside`]: not corrupt, but no longer the key's copy.
  pub set_aside: usize,
  /// The bytes each local area ([`Store::local`]) holds, by area name.
  pub local: BTreeMap<String, u64>,
  /// The remote tier, if any.
  pub remote: Option<String>,
}

impl Store {
  /// The key of every published artifact (every object directory holding a manifest), without reading a manifest.
  ///
  /// Sorted, so the list is the same however the shard directories were walked.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the objects directory cannot be listed.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.listed", Producer::built_in("doc-example", "1"));
  /// store.get_or_create(&recipe, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("x.txt"), "x")?))?;
  ///
  /// assert_eq!(store.keys()?, [recipe.key()]);
  /// let (manifests, unreadable) = store.scan()?;
  /// assert_eq!((manifests[0].recipe.kind.as_str(), unreadable.len()), ("demo.listed", 0));
  /// # Ok(())
  /// # }
  /// ```
  pub fn keys(&self) -> Result<Vec<Key>, StoreError> {
    let objects = self.root.join("objects");
    let mut shards = Vec::new();

    for shard in fs::read_dir(&objects).map_err(io(&objects))? {
      shards.push(shard.map_err(io(&objects))?.path());
    }

    // One listing per shard directory, each on its own core; folded in the order the shards were listed.
    let listed: Vec<Result<Shard, StoreError>> = shards.par_iter().map(|shard| list_shard(shard)).collect();
    let mut out = Vec::new();

    for shard in listed {
      let shard = shard?;
      out.extend(shard.keys);

      for stray in shard.strays {
        tracing::warn!(path = %stray.display(), "skipping an object directory not named after a key");
      }
    }

    out.sort_unstable();

    Ok(out)
  }

  // A key's first two characters name its shard directory, so a prefix that long is answered from one listing. A
  // listing of the whole store costs one per shard, and the caller would then drop all but a few keys.
  /// The keys of the published artifacts whose hexadecimal form starts with `prefix`, sorted.
  ///
  /// This is how a listing's short keys are turned back into whole ones. A prefix of two or more characters reads
  /// one shard directory. A shorter one lists the store, as [`Store::keys`] does. Upper-case digits match too. A
  /// prefix that is not hexadecimal, or longer than a key, matches nothing.
  ///
  /// The caller decides what no match, or several, means.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the objects directory or the prefix's shard cannot be listed.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.resolved", Producer::built_in("doc-example", "1"));
  /// store.get_or_create(&recipe, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("x.txt"), "x")?))?;
  ///
  /// let key = recipe.key();
  /// assert_eq!(store.resolve(&key.to_hex()[..8])?, [key]);
  /// assert_eq!(store.resolve(&key.to_hex())?, [key], "a whole key is a prefix of itself");
  /// assert_eq!(store.resolve("not hex")?, []);
  /// # Ok(())
  /// # }
  /// ```
  pub fn resolve(&self, prefix: &str) -> Result<Vec<Key>, StoreError> {
    let prefix = prefix.to_ascii_lowercase();

    if !prefix.bytes().all(|byte| byte.is_ascii_hexdigit()) {
      return Ok(Vec::new());
    }

    let mut keys = match prefix.get(..2) {
      Some(shard) => {
        let listed = list_shard(&self.root.join("objects").join(shard))?;

        for stray in listed.strays {
          tracing::warn!(path = %stray.display(), "skipping an object directory not named after a key");
        }

        listed.keys
      }
      None => self.keys()?,
    };

    keys.retain(|key| key.hex().starts_with(prefix.as_str()));
    keys.sort_unstable();

    Ok(keys)
  }

  // Each manifest is read, parsed and checked against its key on its own core, and only what `keep` returns is held:
  // a caller after a sum or a few fields never holds every manifest. The fold runs in key order, so the kept values,
  // the unreadable keys, the warnings and the error returned are the same for any number of threads.
  /// Reads every published manifest and keeps `keep` of each, in key order, with the keys whose manifest is
  /// unreadable.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the objects directory cannot be listed or a manifest cannot be read: the one for the
  /// smallest such key.
  pub(super) fn read_manifests<T: Send>(
    &self,
    keep: impl Fn(Manifest) -> T + Sync,
  ) -> Result<(Vec<T>, Vec<Key>), StoreError> {
    let keys = self.keys()?;
    let root = self.root.display();

    tracing::trace!(target: crate::READS, %root, manifests = keys.len(), "reading every manifest");

    let read: Vec<Result<T, StoreError>> = keys
      .par_iter()
      .map(|key| Manifest::read_for(&self.object_dir(key), key).map(&keep))
      .collect();

    let mut kept = Vec::with_capacity(keys.len());
    let mut bad = Vec::new();

    for (key, read) in keys.into_iter().zip(read) {
      match read {
        Ok(value) => kept.push(value),
        Err(error) if unreadable(&error) => {
          let error = WithCauses(&error);

          tracing::warn!(%key, %error, "unreadable manifest; `the store verify` quarantines it");
          bad.push(key);
        }
        // Another build's artifact: listed with the unreadable ones, so nothing is collected past it, and kept.
        Err(error @ StoreError::ManifestFormat { .. }) => {
          let error = WithCauses(&error);

          tracing::warn!(%key, %error, "a manifest this build cannot read; the artifact is left alone");
          bad.push(key);
        }
        Err(error) => return Err(error),
      }
    }

    Ok((kept, bad))
  }

  // A manifest torn by a crash is the likeliest corruption; it is reported, not fatal, so the rest stay visible.
  /// Every readable manifest, oldest first, and the keys whose manifest does not parse or does not describe its key.
  ///
  /// Manifests published in the same millisecond come in key order.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the objects directory cannot be listed.
  pub fn scan(&self) -> Result<(Vec<Manifest>, Vec<Key>), StoreError> {
    let (mut manifests, unreadable) = self.read_manifests(|manifest| manifest)?;
    manifests.sort_by_key(|manifest| manifest.created_unix_ms);

    Ok((manifests, unreadable))
  }

  /// Every published artifact's manifest, oldest first; fails if any manifest is unreadable (see [`Store::scan`]).
  ///
  /// # Errors
  ///
  /// As [`Store::scan`], plus [`StoreError::Corrupt`] for the first unreadable manifest.
  pub fn list(&self) -> Result<Vec<Manifest>, StoreError> {
    let (manifests, unreadable) = self.scan()?;

    if let Some(key) = unreadable.first() {
      return Err(StoreError::Corrupt {
        key: *key,
        path: MANIFEST.to_owned(),
      });
    }

    Ok(manifests)
  }

  /// Counts for status output. Reads every manifest, but hashes nothing.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the store cannot be listed.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.counted", Producer::built_in("doc-example", "1"));
  /// let (artifact, _) =
  ///   store.get_or_create(&recipe, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("x.bin"), [0_u8; 10])?))?;
  /// store.pin("demo", &artifact.key())?;
  ///
  /// let status = store.status()?;
  /// assert_eq!((status.artifacts, status.bytes, status.pins), (1, 10, 1));
  /// assert_eq!((status.unreadable, status.stale_staging, status.quarantined, status.set_aside), (0, 0, 0, 0));
  /// assert!(status.local.is_empty(), "no local area is used");
  /// assert_eq!(status.remote, None, "no tier is attached");
  /// # Ok(())
  /// # }
  /// ```
  pub fn status(&self) -> Result<StoreStatus, StoreError> {
    // Only each artifact's size is kept: a sum needs no manifest once it is read.
    let (sizes, unreadable) = self.read_manifests(|manifest| manifest.total_bytes())?;
    let staging_age = GcOptions::default().staging_older_than;
    let old = |path: &Path, _named: bool| is_older(path, staging_age);
    let (quarantined, set_aside) = self.quarantined()?;

    Ok(StoreStatus {
      root: self.root.clone(),
      artifacts: sizes.len(),
      unreadable: unreadable.len(),
      bytes: sizes.iter().sum(),
      // This store's own: a tier's pins are another home's, and counting them would cost a listing of the mount.
      pins: self.read_pins(false, "")?.len(),
      stale_staging: self.sweep_entries("tmp", old, false, &Cancel::new())?.stale,
      quarantined,
      set_aside,
      local: self.local_sizes()?,
      remote: self.remote.as_ref().map(|tier| tier.describe()),
    })
  }
}

impl Store {
  /// The entries of `quarantine/`: how many are corrupt artifacts moved there by a failed verification, and how many
  /// are local copies [`Store::set_aside`] moved there, in that order.
  ///
  /// What [`Store::status`] reports as `quarantined` and `set_aside`, without reading a manifest.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if `quarantine/` cannot be listed.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.mine", Producer::built_in("doc-example", "1"));
  /// let (artifact, _) =
  ///   store.get_or_create(&recipe, Determinism::Recipe, |dir| Ok(std::fs::write(dir.join("x.txt"), "x")?))?;
  /// assert_eq!(store.quarantined()?, (0, 0));
  ///
  /// store.set_aside(&artifact.key(), &artifact.manifest.output)?;
  /// assert_eq!(store.quarantined()?, (0, 1), "set aside, not corrupt");
  /// # Ok(())
  /// # }
  /// ```
  pub fn quarantined(&self) -> Result<(usize, usize), StoreError> {
    let quarantine = self.root.join("quarantine");
    let mut listed = 0;
    let mut set_aside = 0;

    for entry in fs::read_dir(&quarantine).map_err(io(&quarantine))? {
      listed += 1;

      if is_set_aside(&entry.map_err(io(&quarantine))?.file_name().to_string_lossy()) {
        set_aside += 1;
      }
    }

    Ok((listed - set_aside, set_aside))
  }
}

/// What one shard directory of `objects/` holds.
struct Shard {
  /// The keys of its published artifacts, in the order the directory listed them.
  keys: Vec<Key>,
  /// Directories holding a manifest whose name is not a key.
  strays: Vec<PathBuf>,
}

/// Lists one entry of `objects/`: the artifacts (directories holding a manifest) of a shard directory, and nothing
/// for an entry that is not a directory.
///
/// # Errors
///
/// [`StoreError::Io`] if the shard directory cannot be listed.
fn list_shard(shard: &Path) -> Result<Shard, StoreError> {
  let mut listed = Shard {
    keys: Vec::new(),
    strays: Vec::new(),
  };

  if !shard.is_dir() {
    return Ok(listed);
  }

  for entry in fs::read_dir(shard).map_err(io(shard))? {
    let entry = entry.map_err(io(shard))?;
    let dir = entry.path();

    if !dir.join(MANIFEST).is_file() {
      continue;
    }

    match entry.file_name().to_string_lossy().parse() {
      Ok(key) => listed.keys.push(key),
      Err(_) => listed.strays.push(dir),
    }
  }

  Ok(listed)
}
