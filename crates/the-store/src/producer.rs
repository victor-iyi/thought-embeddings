//! The identity of the code that produced an artifact.
//!
//! A [`Producer`] is part of every [`Recipe`](crate::Recipe), so its name, version and dependency closure are part
//! of every key: bumping the version, or upgrading a package the producing crate compiles, re-keys its artifacts and
//! no others. The closures are read from the workspace's `closures.lock` at build time, by the crate's build script,
//! which stops when that file is stale.

use serde::{Deserialize, Serialize};

include!(concat!(env!("OUT_DIR"), "/closures.rs"));

/// BLAKE3 of the whole workspace `Cargo.lock` at build time, as 64 hex characters: the closure
/// [`Producer::built_in`] records.
///
/// `"no-lockfile"` if the crate was built outside a workspace with a lock (the build warns).
pub const LOCK_HASH: &str = env!("THE_LOCK_HASH");

/// The dependency-closure hash of a workspace package, or `None` if `closures.lock` has no such package.
///
/// `package` is a workspace package name, exactly as in its `Cargo.toml` (`the-ingest`, say). The closure covers
/// what that package alone compiles, with its default features, through normal and build dependencies on every
/// target: the name, version, source and checksum of each registry package, and the name of each workspace package
/// but a proc-macro (whose expansion is the consumer's own source).
/// So it changes only when something that package compiles changes; a feature another crate turns on, a test-only
/// dependency or a workspace version bump leaves it alone. A `const fn`, so [`producer!`](crate::producer!) resolves
/// it at compile time.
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
/// crate that has no closure in `closures.lock` fails to compile.
///
/// # Examples
///
/// ```
/// let producer = the_store::producer!("doc/example", 1);
/// assert_eq!((producer.name.as_str(), producer.version.as_str()), ("doc/example", "1"));
///
/// // Keyed by this crate's own closure, not by the whole lock.
/// assert_eq!(Some(producer.closure.as_str()), the_store::closure("the-store"));
/// assert_ne!(producer.closure, the_store::LOCK_HASH);
/// ```
#[macro_export]
macro_rules! producer {
  ($name:expr, $version:expr $(,)?) => {{
    const CLOSURE: &str = match $crate::closure(env!("CARGO_PKG_NAME")) {
      Some(closure) => closure,
      None => panic!("this crate has no closure in the thought-embeddings closures.lock"),
    };
    $crate::Producer::with_closure($name, $version.to_string(), CLOSURE)
  }};
}

/// Names the code that produced an artifact: a module, its version, and the dependency closure it was built with.
///
/// Make one with [`producer!`](crate::producer!) inside the workspace; [`Producer::built_in`] and
/// [`Producer::with_closure`] serve tools and tests.
///
/// A producer's closure hashes package versions, not source code, and not the workspace's own version. So when a
/// producer's own code changes what it writes for the same inputs, bump its version: that is what re-keys its
/// artifacts.
///
/// # Examples
///
/// ```
/// use the_store::{Recipe, producer};
///
/// // Bumped whenever the lowering writes other bytes for the same input.
/// const LOWERING_VERSION: u32 = 2;
///
/// let now = Recipe::new("demo.lowered", producer!("doc/lowering", LOWERING_VERSION));
/// let before = Recipe::new("demo.lowered", producer!("doc/lowering", LOWERING_VERSION - 1));
///
/// assert_ne!(now.key(), before.key(), "a new version never serves the old version's artifact");
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Producer {
  /// The producing module, for example `the-ingest/mat-v5`.
  pub name: String,
  /// The producer's own version. Bump it when the producer's output changes for the same inputs.
  pub version: String,
  /// Fingerprint of what the producer was compiled against: its crate's closure, the whole lock, or a named stand-in
  /// (see [`Producer::with_closure`]).
  pub closure: String,
}

impl Producer {
  // Any dependency change anywhere in the workspace re-keys it; `producer!` keys by the calling crate's own closure
  // instead and is the one to use inside the workspace.
  /// A producer keyed by the whole workspace lock ([`LOCK_HASH`]); prefer [`producer!`](crate::producer!).
  ///
  /// `name` is the producing module (`the-cli/bench`, say) and `version` its own version.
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

  /// A producer with an explicit closure fingerprint: the named way to key by something other than a crate's closure.
  ///
  /// `closure` is part of the key, like the name and the version. Two uses stand beside [`producer!`](crate::producer!):
  /// a numerics epoch, bumped by hand, for expensive outputs that are not bit-reproducible (a patch release among the
  /// many packages a tensor library compiles would otherwise discard them all), and a fixed name such as
  /// `sha256-verified` for bytes checked against a published checksum before they are stored, which no upgrade can
  /// change.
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

    assert!(CLOSURES.is_sorted_by(|a, b| a.0 < b.0), "sorted and unique");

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
