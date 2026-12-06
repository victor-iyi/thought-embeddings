//! Setting a local copy aside: one that lost to the tier's copy of its key moves to `quarantine/`, counted apart
//! from corrupt copies.

use super::sweep::entry_key;
use super::{Store, unique_suffix};
use crate::error::StoreError;
use crate::key::Key;
use crate::manifest::Manifest;

impl Store {
  // The output is named, not just the key, because a caller decides from a manifest it read a moment ago: by the time
  // it acts, another process may have published other bytes under the key, and those must stay. The entry's name
  // starts with the key, as a quarantined copy's does, so the collection's sweep of `quarantine/` takes that key's
  // lock before removing it and sweeps it by the age rule it applies to every other entry. The lock is held for a
  // manifest read and one rename, no parallel work, so it is taken here rather than apart.
  /// Moves the local copy of `key` to `quarantine/`, as a failed verification does, when its manifest's output hash
  /// is `output`; `false` when there is no local copy or it holds another output.
  ///
  /// This is for a local copy that lost to the tier's: a key published with [`Determinism::Recipe`] whose tier copy
  /// holds another output (the first published copy wins). Once it is set aside the key reads as absent locally, so
  /// [`Store::get`] fetches the tier's copy and [`Store::get_or_create`] produces afresh. The tier is never touched,
  /// nothing is deleted, and a pin that named the key is left as it is. The entry is counted in
  /// [`StoreStatus::set_aside`](super::StoreStatus::set_aside), not as corrupt, and garbage collection sweeps it once
  /// it is old, as it sweeps quarantined copies.
  ///
  /// [`Determinism::Recipe`]: crate::Determinism::Recipe
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the key's lock cannot be taken, its manifest cannot be read for a reason other than being
  /// absent, or the move fails; the errors of [`Manifest::read_for`] for a local manifest that is unreadable.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.segment", Producer::built_in("doc-example", "1"));
  /// let (artifact, _) =
  ///   store.get_or_create(&recipe, Determinism::Recipe, |dir| Ok(std::fs::write(dir.join("s.bin"), "mine")?))?;
  ///
  /// let other = recipe.key(); // not an output hash: names nothing this store holds
  /// assert!(!store.set_aside(&artifact.key(), &other)?, "another output: nothing moves");
  ///
  /// assert!(store.set_aside(&artifact.key(), &artifact.manifest.output)?);
  /// assert!(!store.contains(&artifact.key()));
  /// assert_eq!((store.status()?.set_aside, store.status()?.quarantined), (1, 0));
  /// assert!(!store.set_aside(&artifact.key(), &artifact.manifest.output)?, "nothing left to move");
  /// # Ok(())
  /// # }
  /// ```
  pub fn set_aside(&self, key: &Key, output: &Key) -> Result<bool, StoreError> {
    // Renames only, nothing fanned out: the section needs no lent pool.
    let _lock = self.lock_unfanned(key)?;
    let from = self.object_dir(key);

    let manifest = match Manifest::read_for(&from, key) {
      Ok(manifest) => manifest,
      Err(StoreError::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => return Ok(false),
      Err(error) => return Err(error),
    };

    if manifest.output != *output {
      return Ok(false);
    }

    // No directory left to move: a reader quarantined it first (readers take no lock).
    let Some(to) = self.move_to_quarantine(key, &format!("{key}{ASIDE}{}", unique_suffix()), None)? else {
      return Ok(false);
    };

    tracing::info!(%key, %output, moved = %to.display(), "set a local copy aside");

    Ok(true)
  }
}

/// The word that marks a quarantine entry as a copy set aside rather than a corrupt one: `<key>-aside-<suffix>`.
const ASIDE: &str = "-aside-";

/// Whether a quarantine entry named `name` is a local copy [`Store::set_aside`] moved there.
pub(super) fn is_set_aside(name: &str) -> bool {
  entry_key(name).is_some() && name.get(64..).is_some_and(|rest| rest.starts_with(ASIDE))
}
