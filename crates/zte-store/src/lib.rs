//! # zte-store
//!
//! The content-addressed artifact store every other zte-rs crate caches through. It implements two of the design's
//! principles directly:
//!
//! - **Compute once, address by content.** An artifact's [`Key`] is a BLAKE3 hash of its [`Recipe`]: its kind, the
//!   output hashes of its inputs, its canonical parameters and its [`Producer`] (including the locked dependency
//!   closure). [`Store::get_or_create`] runs a producer only when neither the local store nor the remote tier holds
//!   the key, and at most one producer per key runs at a time on a machine (an operating-system lock, released even
//!   if the producer's process dies).
//! - **Verified reads.** Every file is hashed and checked against the manifest the first time it is read; a stamp of
//!   sizes, modification and change times and inodes then lets later reads skip re-hashing until something changes.
//!   A file that fails verification sends its artifact to quarantine, so a corrupt result is recomputed, never served.
//!
//! Publication is crash-safe: a producer writes into a staging directory, the manifest is written last, and the
//! directory is renamed into place. A [`Tier`] (for example a mounted Drive folder via [`DirTier`]) keeps a
//! persistent copy that survives ephemeral machines; nothing fetched from it is trusted before it verifies.
//!
//! ```
//! use zte_store::{Determinism, Producer, Recipe, Store};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let root = tempfile::tempdir()?;
//! let store = Store::open(root.path())?;
//! let recipe = Recipe::new("demo.greeting", Producer::built_in("doc-example", "1"))
//!   .params(&serde_json::json!({ "n": 3 }))?;
//! let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
//!   std::fs::write(dir.join("greeting.txt"), "hello")?;
//!   Ok(())
//! })?;
//! assert_eq!(std::fs::read_to_string(artifact.path("greeting.txt")?)?, "hello");
//! # Ok(())
//! # }
//! ```

mod error;
mod key;
mod location;
mod manifest;
mod producer;
mod store;
mod tier;

pub use error::{BoxError, StoreError};
pub use key::{Key, Recipe};
pub use location::{STORE_ENV, WORKSPACE_MARKER, default_root, find_workspace};
pub use manifest::{Determinism, FileEntry, Manifest};
pub use producer::{LOCK_HASH, Producer};
pub use store::{Artifact, GcOptions, GcReport, Outcome, Store, StoreStatus, Verification};
pub use tier::{DirTier, Tier};

/// Where a crate stands against the implementation plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct CrateStatus {
  /// The crate's name.
  pub name: &'static str,
  /// The phase of the plan that builds it.
  pub phase: u8,
  /// Whether its phase's work is done.
  pub built: bool,
  /// What the crate is for, in one line.
  pub summary: &'static str,
}

/// This crate's status.
pub const STATUS: CrateStatus = CrateStatus {
  name: "zte-store",
  phase: 0,
  built: true,
  summary: "Content-addressed artifacts, verified reads, local and remote tiers, pins and GC",
};
