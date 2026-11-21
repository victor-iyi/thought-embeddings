//! The one door between a directory tier and its mount: every file call under the tier's root goes through
//! [`DirTier::mount`], which runs it directly, or through a probe that counts it when one is attached.

use super::DirTier;

/// A look at one path: is it a file, a directory, there at all.
pub(super) const STAT: &str = "stat";

/// One file opened and read, whole or as it is copied out.
pub(super) const READ: &str = "read";

/// One file created and written, whole or as it is copied in.
pub(super) const WRITE: &str = "write";

/// One directory made, with any parents it needs.
pub(super) const MKDIR: &str = "mkdir";

/// One rename.
pub(super) const RENAME: &str = "rename";

/// One file or directory tree removed.
pub(super) const REMOVE: &str = "remove";

/// One directory listed.
pub(super) const LIST: &str = "list";

impl DirTier {
  /// Runs `work`, one file call on the mount of the kind `kind`, through the attached probe if there is one.
  #[cfg_attr(
    not(any(test, feature = "testing")),
    expect(clippy::unused_self, reason = "the probe it reads exists only in test builds")
  )]
  pub(super) fn mount<T>(&self, kind: &'static str, work: impl FnOnce() -> T) -> T {
    #[cfg(any(test, feature = "testing"))]
    if let Some(probe) = &self.probe {
      return probe.call(kind, work);
    }

    let _ = kind;

    work()
  }
}
