//! Copies to the remote tier: the write-through after a commit, and `push` for what the tier still lacks.

use super::{Artifact, Store};
use crate::error::StoreError;

impl Store {
  /// Publishes `artifact`, a complete and installed local artifact, to the remote tier, if there is one; a failure
  /// is logged, never returned.
  pub(super) fn publish_remote(&self, artifact: &Artifact) {
    let Some(remote) = &self.remote else { return };

    if let Err(error) = remote.publish(&artifact.manifest, &artifact.dir) {
      // The local copy is complete and verified; a failed upload is retried by `the store push`.
      tracing::warn!(key = %artifact.manifest.key, %error, "publishing to the remote tier failed");
    }
  }

  /// Publishes every local artifact the remote tier lacks. Returns how many were uploaded; 0 without a remote tier.
  ///
  /// Artifacts go one after another, oldest first, and the call stops at the first one that cannot be uploaded: the
  /// ones before it stay uploaded, the ones after it are not tried. Every local manifest is read before anything is
  /// uploaded, so one unreadable manifest fails the whole call with nothing uploaded.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] or [`StoreError::Json`] if an artifact cannot be read or published to the remote tier, and
  /// [`StoreError::Corrupt`] if a local manifest is unreadable (see [`Store::list`]).
  pub fn push(&self) -> Result<usize, StoreError> {
    let Some(remote) = &self.remote else { return Ok(0) };

    let mut pushed = 0;

    for manifest in self.list()? {
      if !remote.has(&manifest.key)? {
        remote.publish(&manifest, &self.object_dir(&manifest.key))?;
        pushed += 1;
      }
    }

    Ok(pushed)
  }
}
