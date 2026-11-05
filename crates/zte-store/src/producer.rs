//! The identity of the code that produced an artifact.

use serde::{Deserialize, Serialize};

/// BLAKE3 of the workspace `Cargo.lock` at build time (see `build.rs`).
pub const LOCK_HASH: &str = env!("ZTE_LOCK_HASH");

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
  /// A producer built into this binary: its closure is this workspace's `Cargo.lock`.
  #[must_use]
  pub fn built_in(name: impl Into<String>, version: impl Into<String>) -> Self {
    Self {
      name: name.into(),
      version: version.into(),
      closure: LOCK_HASH.to_owned(),
    }
  }

  /// A producer outside this binary (for example the Python reference implementation), with an explicit closure.
  #[must_use]
  pub fn external(name: impl Into<String>, version: impl Into<String>, closure: impl Into<String>) -> Self {
    Self {
      name: name.into(),
      version: version.into(),
      closure: closure.into(),
    }
  }
}
