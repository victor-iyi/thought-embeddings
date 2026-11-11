//! The identity of the code that produced an artifact.
//!
//! A [`Producer`] is part of every [`Recipe`](crate::Recipe), so its name, version and dependency closure are part
//! of every key: bumping the version, or upgrading a package the producing crate links, re-keys its artifacts and no
//! others. The closures are computed from `Cargo.lock` at build time (see `build.rs`).
//!
//! ```
//! let producer = the_store::producer!("doc/module", 2);
//! assert_eq!((producer.name.as_str(), producer.version.as_str()), ("doc/module", "2"));
//! assert_ne!(producer.closure, the_store::LOCK_HASH, "keyed by this crate's closure, not the whole lock");
//! ```

use serde::{Deserialize, Serialize};

include!(concat!(env!("OUT_DIR"), "/closures.rs"));

/// BLAKE3 of the whole workspace `Cargo.lock` at build time, as 64 hex characters: the closure
/// [`Producer::built_in`] records.
///
/// `"no-lockfile"` if the crate was built outside a workspace with a lock (the build warns).
pub const LOCK_HASH: &str = env!("THE_LOCK_HASH");

/// The dependency-closure hash of a workspace package, or `None` if `Cargo.lock` has no such path package.
///
/// The closure covers name, version, source and checksum of every package reachable from `package` in the lock, so
/// it changes only when something that package can link changes. A `const fn`, so [`producer!`](crate::producer!)
/// resolves it at compile time.
///
/// # Arguments
///
/// * `package` - a workspace package name, exactly as in its `Cargo.toml` (for example `the-ingest`).
///
/// # Examples
///
/// ```
/// let store = the_store::closure("the-store").expect("the-store is a workspace package");
/// assert_eq!(store.len(), 64);
/// assert_eq!(the_store::closure("serde"), None, "registry packages have no closure here");
/// ```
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

/// Byte equality in a `const fn`, where `==` on `str` is not yet available.
///
/// # Arguments
///
/// * `a`, `b` - the strings to compare.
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
/// `producer!("the-ingest/l2", 1)` expands to a [`Producer`] whose closure is the closure of the crate the macro is
/// written in (its `CARGO_PKG_NAME`), so a dependency upgrade elsewhere in the workspace leaves its keys alone. A
/// crate that is not a path package of the workspace lock fails to compile.
///
/// ```
/// let producer = the_store::producer!("doc/example", 1);
/// assert_eq!(producer.version, "1");
/// assert_eq!(Some(producer.closure.as_str()), the_store::closure("the-store"));
/// ```
#[macro_export]
macro_rules! producer {
  ($name:expr, $version:expr $(,)?) => {{
    const CLOSURE: &str = match $crate::closure(env!("CARGO_PKG_NAME")) {
      Some(closure) => closure,
      None => panic!("this crate is not a path package in the thought-embeddings Cargo.lock"),
    };
    $crate::Producer::with_closure($name, $version.to_string(), CLOSURE)
  }};
}

/// Names the code that produced an artifact: a module, its version, and the dependency closure it was built with.
///
/// Make one with [`producer!`](crate::producer!) inside the workspace; [`Producer::built_in`] and
/// [`Producer::with_closure`] serve tools and tests.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Producer {
  /// The producing module, for example `the-ingest/mat-v5`.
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
  ///
  /// # Arguments
  ///
  /// * `name` - the producing module, for example `the-cli/bench`.
  /// * `version` - the producer's own version; bump it when its output changes for the same inputs.
  ///
  /// # Examples
  ///
  /// ```
  /// let producer = the_store::Producer::built_in("tool/check", "1");
  /// assert_eq!(producer.closure, the_store::LOCK_HASH);
  /// ```
  #[must_use]
  pub fn built_in(name: impl Into<String>, version: impl Into<String>) -> Self {
    Self::with_closure(name, version, LOCK_HASH)
  }

  /// A producer with an explicit closure fingerprint.
  ///
  /// # Arguments
  ///
  /// * `name` - the producing module.
  /// * `version` - the producer's own version.
  /// * `closure` - any stable fingerprint of the code's dependencies; part of the key, like the other two.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Producer, Recipe};
  ///
  /// let a = Recipe::new("k", Producer::with_closure("m", "1", "deps-a"));
  /// let b = Recipe::new("k", Producer::with_closure("m", "1", "deps-b"));
  /// assert_ne!(a.key(), b.key());
  /// ```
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
    let store = closure("the-store");
    assert!(store.is_some());
    assert_ne!(store, closure("the-cli"));
    assert_eq!(closure("the-stor"), None);
    assert_eq!(closure("no-such-crate"), None);
  }

  #[test]
  fn const_byte_equality_matches_string_equality() {
    for (a, b) in [
      ("", ""),
      ("a", "a"),
      ("a", "b"),
      ("ab", "a"),
      ("a", "ab"),
      ("the-store", "the-stork"),
    ] {
      assert_eq!(same_bytes(a, b), a == b, "{a:?} vs {b:?}");
    }
  }

  #[test]
  fn every_closure_in_the_table_is_a_hex_hash_and_the_table_is_sorted() {
    assert_ne!(CLOSURES.len(), 0);

    assert!(
      CLOSURES.windows(2).all(|pair| pair[0].0 < pair[1].0),
      "sorted and unique"
    );

    for (name, closure) in CLOSURES {
      assert_eq!(closure.len(), 64, "{name}");
      assert!(closure.bytes().all(|b| b.is_ascii_hexdigit()), "{name}");
      assert_eq!(super::closure(name), Some(*closure));
    }

    assert_eq!(LOCK_HASH.len(), 64, "built inside the workspace, so the lock was found");
  }

  #[test]
  fn the_macro_keys_by_the_calling_crate() {
    let producer = crate::producer!("test/macro", 3);
    assert_eq!(producer.name, "test/macro");
    assert_eq!(producer.version, "3");
    assert_eq!(Some(producer.closure.as_str()), closure("the-store"));
    assert_ne!(producer.closure, LOCK_HASH);
  }
}
