//! The identity of the code that produced an artifact.

use serde::{Deserialize, Serialize};

include!(concat!(env!("OUT_DIR"), "/closures.rs"));

/// BLAKE3 of the whole workspace `Cargo.lock` at build time: the closure [`Producer::built_in`] records.
pub const LOCK_HASH: &str = env!("ZTE_LOCK_HASH");

/// The dependency-closure hash of a workspace package, or `None` if `Cargo.lock` has no such path package.
///
/// The closure covers name, version, source and checksum of every package reachable from `package` in the lock, so
/// it changes only when something that package can link changes.
#[must_use]
pub const fn closure(package: &str) -> Option<&'static str> {
  let mut index = 0;
  while index < CLOSURES.len() {
    let (name, closure) = CLOSURES[index];
    if same_bytes(name, package) {
      return Some(closure);
    }
    index += 1;
  }
  None
}

/// Byte equality in a `const fn`.
const fn same_bytes(a: &str, b: &str) -> bool {
  let (a, b) = (a.as_bytes(), b.as_bytes());
  if a.len() != b.len() {
    return false;
  }
  let mut index = 0;
  while index < a.len() {
    if a[index] != b[index] {
      return false;
    }
    index += 1;
  }
  true
}

/// A producer named in the calling crate, keyed by that crate's own dependency closure.
///
/// `producer!("zte-ingest/l2", 1)` expands to a [`Producer`] whose closure is the closure of the crate the macro is
/// written in (its `CARGO_PKG_NAME`), so a dependency upgrade elsewhere in the workspace leaves its keys alone. A
/// crate that is not a path package of the workspace lock fails to compile.
///
/// ```
/// let producer = zte_store::producer!("doc/example", 1);
/// assert_eq!(producer.version, "1");
/// assert_eq!(Some(producer.closure.as_str()), zte_store::closure("zte-store"));
/// ```
#[macro_export]
macro_rules! producer {
  ($name:expr, $version:expr $(,)?) => {{
    const CLOSURE: &str = match $crate::closure(env!("CARGO_PKG_NAME")) {
      Some(closure) => closure,
      None => panic!("this crate is not a path package in the zte-rs Cargo.lock"),
    };
    $crate::Producer::with_closure($name, $version.to_string(), CLOSURE)
  }};
}

/// Names the code that produced an artifact: a module, its version, and the dependency closure it was built with.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Producer {
  /// The producing module, for example `zte-ingest/mat-v5`.
  pub name: String,
  /// The producer's own version. Bump it when the producer's output changes for the same inputs.
  pub version: String,
  /// Fingerprint of the locked dependency set the producer was compiled against.
  pub closure: String,
}

impl Producer {
  // Any dependency change anywhere in the workspace re-keys it; `producer!` keys by the calling crate's own closure
  // instead and is the one to use inside the workspace.
  /// A producer keyed by the whole workspace lock ([`LOCK_HASH`]); prefer [`producer!`](crate::producer!).
  #[must_use]
  pub fn built_in(name: impl Into<String>, version: impl Into<String>) -> Self {
    Self::with_closure(name, version, LOCK_HASH)
  }

  /// A producer with an explicit closure fingerprint.
  #[must_use]
  pub fn with_closure(name: impl Into<String>, version: impl Into<String>, closure: impl Into<String>) -> Self {
    Self {
      name: name.into(),
      version: version.into(),
      closure: closure.into(),
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn every_workspace_crate_has_its_own_closure() {
    let store = closure("zte-store");
    assert!(store.is_some());
    assert_ne!(store, closure("zte-cli"));
    assert_eq!(closure("zte-stor"), None);
    assert_eq!(closure("no-such-crate"), None);
  }

  #[test]
  fn the_macro_keys_by_the_calling_crate() {
    let producer = crate::producer!("test/macro", 3);
    assert_eq!(producer.name, "test/macro");
    assert_eq!(producer.version, "3");
    assert_eq!(Some(producer.closure.as_str()), closure("zte-store"));
    assert_ne!(producer.closure, LOCK_HASH);
  }
}
