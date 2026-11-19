//! Copies to the remote tier: the write-through after a commit, `push` for what the tier still lacks, and
//! `push_one`, which says what the tier holds once its upload is over.

use std::path::PathBuf;

use super::verify::unreadable;
use super::{Artifact, Store};
use crate::error::StoreError;
use crate::key::Key;
use crate::manifest::Manifest;

/// What a one-artifact push found on the tier, from [`Store::push_one`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pushed {
  /// The tier lacked the key, we uploaded, and a second read of the tier shows our output hash.
  Uploaded,
  /// The tier already held the key with our output hash.
  Same,
  /// The tier holds the key with another output hash: someone else published first. Either nothing was uploaded,
  /// or our upload lost to one made at the same moment (the second read shows theirs).
  Differs {
    /// The output hash the tier holds.
    theirs: Key,
  },
  /// The store has no tier.
  NoTier,
}

/// What a publication does with the copy the remote tier already holds of the key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TierCopy {
  /// A complete copy stays: [`Tier::publish`](crate::Tier::publish).
  Keep,
  /// The copy failed verification when it was fetched: [`Tier::replace`](crate::Tier::replace).
  Replace,
}

impl Store {
  /// Publishes `artifact`, a complete and installed local artifact, to the remote tier, if there is one, replacing
  /// the tier's copy when `tier` says so; a failure is logged, never returned.
  pub(super) fn publish_remote(&self, artifact: &Artifact, tier: TierCopy) {
    let Some(remote) = &self.remote else { return };

    let published = match tier {
      TierCopy::Keep => remote.publish(&artifact.manifest, &artifact.dir),
      TierCopy::Replace => remote.replace(&artifact.manifest, &artifact.dir),
    };

    if let Err(error) = published {
      // The local copy is complete and verified; a failed upload is retried by `the store push`.
      tracing::warn!(key = %artifact.manifest.key, %error, "publishing to the remote tier failed");
    }
  }

  /// Publishes every local artifact the remote tier lacks. Returns how many were uploaded; 0 without a remote tier.
  ///
  /// Artifacts go one after another, oldest first, and the call stops at the first one that cannot be uploaded: the
  /// ones before it stay uploaded, the ones after it are not tried. Every local manifest is read before anything is
  /// uploaded, so one unreadable manifest fails the whole call with nothing uploaded. Each local copy is verified
  /// before it goes (by its stamp when nothing changed), as [`Store::push_one`] does: a corrupt one is quarantined
  /// and skipped, never uploaded.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] or [`StoreError::Json`] if an artifact cannot be read or published to the remote tier, and
  /// [`StoreError::Corrupt`] if a local manifest is unreadable (see [`Store::list`]).
  pub fn push(&self) -> Result<usize, StoreError> {
    let Some(remote) = &self.remote else { return Ok(0) };

    let mut pushed = 0;

    for manifest in self.list()? {
      if remote.has(&manifest.key)? {
        continue;
      }

      // Gone since it was listed, or just quarantined: there is nothing sound to upload.
      let Some(artifact) = self.local_copy(&manifest.key)? else {
        continue;
      };

      remote.publish(&artifact.manifest, &artifact.dir)?;
      pushed += 1;
    }

    Ok(pushed)
  }

  /// The same store with no remote tier: publishing through it uploads nothing, and a miss is never fetched.
  ///
  /// It shares the root, the locks and the pins with `self`. A caller that must not wait for uploads publishes
  /// through it and pushes with [`Store::push_one`] on a thread of its own.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, DirTier, Producer, Recipe, Store, Tier};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  /// let store = Store::open(root.path())?.with_remote(DirTier::open(drive.path())?);
  /// let recipe = Recipe::new("demo.quiet", Producer::built_in("doc-example", "1"));
  ///
  /// store.without_tier().get_or_create(&recipe, Determinism::Recipe, |dir| Ok(std::fs::write(dir.join("x"), "x")?))?;
  /// assert!(!DirTier::open(drive.path())?.has(&recipe.key())?, "nothing went to the tier");
  /// assert!(store.contains(&recipe.key()), "the same local store");
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn without_tier(&self) -> Store {
    Store {
      root: self.root.clone(),
      remote: None,
    }
  }

  // A check before the upload alone cannot tell two pushers apart: `DirTier::publish` returns `Ok` when its rename
  // loses to a complete copy another publisher installed at the same moment, so both would think they uploaded. The
  // read after the upload is what answers, and it is the only way a worker learns another machine published first.
  /// Uploads one artifact to the tier unless the tier already holds the key, reads the tier again, and says what
  /// the tier holds now.
  ///
  /// The tier's manifest is read first: our output hash there is [`Pushed::Same`], another is [`Pushed::Differs`]
  /// and nothing is uploaded or overwritten. With no copy there (or one whose manifest does not read, which the
  /// upload replaces), the artifact is uploaded and the tier's manifest read again: ours is [`Pushed::Uploaded`],
  /// another's is [`Pushed::Differs`]. Without a tier the answer is [`Pushed::NoTier`]. The local copy is verified
  /// first (by its stamp when nothing changed), so a corrupt copy is never uploaded.
  ///
  /// # Errors
  ///
  /// [`StoreError::NothingToPush`] if the store holds no verified local copy of `key` (a corrupt one is
  /// quarantined): trying again changes nothing. [`StoreError::Io`] if the upload fails, or if the tier does not show
  /// a copy right after an upload that succeeded (a mount that shows a publish late): both are the tier's, and worth
  /// another try. The errors of [`Tier::manifest`](crate::Tier::manifest) for a tier that cannot be read.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, DirTier, Producer, Pushed, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  /// let store = Store::open(root.path())?.with_remote(DirTier::open(drive.path())?);
  /// let recipe = Recipe::new("demo.pushed", Producer::built_in("doc-example", "1"));
  /// let (artifact, _) = store
  ///   .without_tier()
  ///   .get_or_create(&recipe, Determinism::Recipe, |dir| Ok(std::fs::write(dir.join("x"), "x")?))?;
  ///
  /// assert_eq!(store.push_one(&artifact.key())?, Pushed::Uploaded);
  /// assert_eq!(store.push_one(&artifact.key())?, Pushed::Same);
  /// assert_eq!(store.without_tier().push_one(&artifact.key())?, Pushed::NoTier);
  /// # Ok(())
  /// # }
  /// ```
  pub fn push_one(&self, key: &Key) -> Result<Pushed, StoreError> {
    let Some(remote) = &self.remote else {
      return Ok(Pushed::NoTier);
    };

    let Some(artifact) = self.local_copy(key)? else {
      return Err(StoreError::NothingToPush { key: *key });
    };

    let ours = artifact.manifest.output;

    match remote.manifest(key) {
      Ok(Some(theirs)) => return Ok(compare(ours, &theirs, Pushed::Same)),
      Ok(None) => {}
      // A copy whose manifest does not read is not complete: the upload replaces it.
      Err(error) if unreadable(&error) => tracing::warn!(%key, %error, "replacing an unreadable copy on the tier"),
      Err(error) => return Err(error),
    }

    remote.publish(&artifact.manifest, &artifact.dir)?;

    match remote.manifest(key)? {
      Some(theirs) => Ok(compare(ours, &theirs, Pushed::Uploaded)),
      None => Err(StoreError::Io {
        path: PathBuf::from(remote.describe()),
        source: std::io::Error::new(
          std::io::ErrorKind::NotFound,
          format!("the tier shows no copy of {key} right after it was uploaded"),
        ),
      }),
    }
  }

  /// The tier's manifest for `key`, never the local one; `None` when the tier lacks it or there is no tier.
  ///
  /// # Errors
  ///
  /// As [`Tier::manifest`](crate::Tier::manifest).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.local", Producer::built_in("doc-example", "1"));
  /// store.get_or_create(&recipe, Determinism::Recipe, |dir| Ok(std::fs::write(dir.join("x"), "x")?))?;
  ///
  /// assert!(store.manifest(&recipe.key())?.is_some(), "the local copy's");
  /// assert!(store.tier_manifest(&recipe.key())?.is_none(), "no tier, so none");
  /// # Ok(())
  /// # }
  /// ```
  pub fn tier_manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
    match &self.remote {
      Some(remote) => remote.manifest(key),
      None => Ok(None),
    }
  }
}

/// [`Pushed::Differs`] when the tier's manifest holds another output than `ours`, else `same`.
fn compare(ours: Key, theirs: &Manifest, same: Pushed) -> Pushed {
  if theirs.output == ours {
    same
  } else {
    Pushed::Differs { theirs: theirs.output }
  }
}
