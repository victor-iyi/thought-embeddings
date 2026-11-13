//! # the-store
//!
//! The content-addressed artifact store. Every other thought-embeddings crate caches its expensive results here.
//!
//! The store keeps two promises:
//!
//! - **Compute once, address by content.** An artifact's [`Key`] is a BLAKE3 hash of its [`Recipe`]: its kind, the
//!   output hashes of its inputs, its canonical parameters and its [`Producer`] (with the locked dependency closure).
//!   [`Store::get_or_create`] runs a producer only when neither the local store nor the remote tier holds the key.
//!   At most one producer per key runs at a time on a machine. The lock is the operating system's, so it is released
//!   even if the producer's process dies.
//! - **Verified reads.** Every file is hashed when it is published, by the store or by the writer that wrote it. It
//!   is hashed again whenever its stamp (size, modification and change times, inode) no longer matches. A file that
//!   fails sends its artifact to quarantine, so a corrupt result is recomputed, never served. Bytes a writer hashed
//!   are trusted until `verify` is forced.
//!
//! Publication is atomic. A producer writes into a staging directory. The store writes the manifest, syncs every
//! file, the manifest and the staging directories together, renames the directory into place and syncs its parent.
//! That survives a process crash outright, and a power loss as far as the filesystem's `fsync` goes (`F_FULLFSYNC`,
//! a flush of the drive's cache, on macOS). A [`Tier`] (a mounted Drive folder through [`DirTier`], say) keeps a
//! second copy that outlives a short-lived machine. Nothing fetched from a tier is trusted before it verifies.
//!
//! # Where to start
//!
//! | To do this | Use |
//! | --- | --- |
//! | Name a computation | [`Recipe`], [`producer!`], [`Key`] |
//! | Get an artifact, producing it on a miss | [`Store::get_or_create`], [`Store::get_or_create_prehashed`] |
//! | Produce when the key is only known afterwards | [`Store::create_keyed_after`] |
//! | Write files that are hashed as they are written | [`NpyWriter`], [`BlobWriter`], [`FileWriter`], [`write_file`] |
//! | Read an artifact back | [`Store::get`], [`Artifact::npy`], [`Npy::rows`], [`Blob`] |
//! | Key on part of an artifact (early cutoff) | [`Manifest::group_hash`] |
//! | Fingerprint a source file once | [`Store::fingerprint`], [`Store::open_source`], [`Store::source_state`] |
//! | Stop a long producer cleanly | [`Cancel`] |
//! | Keep, check and clean up | [`Store::pin`], [`Store::verify_many`], [`Store::gc`], [`Store::sweep_staging`] |
//!
//! The crate's examples are short programs that assert what they print: `walkthrough` (the life cycle), `resume` (an
//! interrupted build run again) and `early_cutoff` (keying on part of an artifact). Run one with
//! `cargo run -p the-store --example walkthrough`.
//!
//! # Examples
//!
//! Produce once, then hit:
//!
//! ```
//! use the_store::{Determinism, Outcome, Producer, Recipe, Store};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let root = tempfile::tempdir()?;
//! let store = Store::open(root.path())?;
//! let recipe = Recipe::new("demo.greeting", Producer::built_in("doc-example", "1"))
//!   .params(&serde_json::json!({ "n": 3 }))?;
//!
//! let (artifact, outcome) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
//!   std::fs::write(dir.join("greeting.txt"), "hello")?;
//!   Ok(())
//! })?;
//!
//! assert_eq!(outcome, Outcome::Created);
//! assert_eq!(std::fs::read_to_string(artifact.path("greeting.txt")?)?, "hello");
//!
//! // The same recipe again: the producer does not run.
//! let (_, outcome) = store.get_or_create(&recipe, Determinism::Exact, |_| Err("not run on a hit".into()))?;
//! assert_eq!(outcome, Outcome::Hit);
//! # Ok(())
//! # }
//! ```

#![deny(unsafe_code)]

mod apart;
mod blob;
mod cancel;
mod durable;
mod environment;
mod error;
mod file;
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
#[cfg(test)]
mod testing;
mod tier;

pub use apart::{apart, is_apart};
pub use blob::{BLOB_LEVEL, Blob, BlobWriter};
pub use cancel::Cancel;
pub use environment::{env_var, set_env_defaults};
pub use error::{BoxError, StoreError};
pub use file::{FileWriter, write_file};
pub use key::{Key, Recipe};
pub use location::{RES_DIR, STORE_ENV, WORKSPACE_MARKER, anchor, default_root, find_workspace, workspace_res};
pub use manifest::{Determinism, FileEntry, Manifest};
pub use npy::{Bool, Dtype, Npy, NpyDtype, NpyTable, NpyWriter};
pub use producer::{LOCK_HASH, Producer, closure};
pub use sources::{SourceReader, SourceState};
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
