//! # the-store
//!
//! The content-addressed artifact store every other thought-embeddings crate caches through. It implements two of the design's
//! principles directly:
//!
//! - **Compute once, address by content.** An artifact's [`Key`] is a BLAKE3 hash of its [`Recipe`]: its kind, the
//!   output hashes of its inputs, its canonical parameters and its [`Producer`] (including the locked dependency
//!   closure). [`Store::get_or_create`] runs a producer only when neither the local store nor the remote tier holds
//!   the key, and at most one producer per key runs at a time on a machine (an operating-system lock, released even
//!   if the producer's process dies).
//! - **Verified reads.** Every file is hashed at publication (by the store, or by a hashing writer as it wrote the
//!   bytes) and again whenever its stamp of size, modification and change times and inode no longer matches. A file
//!   that fails verification sends its artifact to quarantine, so a corrupt result is recomputed, never served.
//!   Prehashed bytes are trusted as their writer hashed them until `verify` is forced.
//!
//! Publication is atomic: a producer writes into a staging directory, the manifest is written, every file, the
//! manifest and the staging directories are synced together, and only then is the directory renamed into place and
//! its parent synced. That survives a process crash outright, and a power loss as far as the filesystem's `fsync`
//! goes (`F_FULLFSYNC`, a flush of the drive's cache, on macOS). A [`Tier`] (for example a mounted Drive folder via
//! [`DirTier`]) keeps a persistent copy that survives ephemeral machines; nothing fetched from it is trusted before it
//! verifies.
//!
//! Around that core:
//!
//! - [`producer!`] keys a producer by its own crate's dependency closure, so an upgrade elsewhere re-keys nothing.
//! - [`Manifest::group_hash`] gives early cutoff: a recipe that takes a file group's content as input is untouched by
//!   a re-run that leaves those bytes alone.
//! - [`NpyWriter`] and [`BlobWriter`] hash while they write; [`Store::get_or_create_prehashed`] takes their entries
//!   instead of reading the files back. [`Artifact::npy`] maps arrays back without a copy.
//! - [`Cancel`] stops a producer cleanly; [`Store::sweep_staging`] clears what interrupted runs left.
//! - [`Store::fingerprint`] hashes a source file once per version, with a local-only cache.
//!
//! ```
//! use the_store::{Determinism, Producer, Recipe, Store};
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

#![deny(unsafe_code)]

mod apart;
mod blob;
mod cancel;
mod environment;
mod error;
mod finite;
mod hashing;
mod key;
mod location;
#[cfg(test)]
mod lockfile;
mod manifest;
#[expect(
  unsafe_code,
  reason = "the one place this crate maps files; its safety contract is at the top of the module"
)]
mod mmap;
mod npy;
mod producer;
mod sources;
mod store;
mod tier;

pub use apart::apart;
pub use blob::{BLOB_LEVEL, Blob, BlobWriter};
pub use cancel::Cancel;
pub use environment::{env_var, set_env_defaults};
pub use error::{BoxError, StoreError};
pub use key::{Key, Recipe};
pub use location::{STORE_ENV, WORKSPACE_MARKER, anchor, default_root, find_workspace, workspace_res};
pub use manifest::{Determinism, FileEntry, Manifest};
pub use npy::{Bool, Dtype, Npy, NpyDtype, NpyWriter};
pub use producer::{LOCK_HASH, Producer, closure};
pub use sources::SourceReader;
pub use store::{Artifact, GcOptions, GcReport, Outcome, Store, StoreStatus, Verification};
pub use tier::{DirTier, Tier};

/// Where a crate stands against the implementation plan.
///
/// Every crate in the workspace exports one as `STATUS`; the facade lists them all for the CLI and the Python
/// package.
///
/// # Examples
///
/// ```
/// let status = the_store::STATUS;
/// assert_eq!(status.name, "the-store");
/// assert!(status.built, "phase 0 is done");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct CrateStatus {
  /// The crate's name.
  pub name: &'static str,
  /// The phase of the plan that builds it.
  pub phase: u8,
  /// Whether its phase's gate has passed.
  pub built: bool,
  /// What the crate is for, in one line.
  pub summary: &'static str,
}

/// This crate's status: phase 0, built.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-store",
  phase: 0,
  built: true,
  summary: "Content-addressed artifacts, verified reads, tiers, pins, GC, NPY columns, per-crate closures",
};
