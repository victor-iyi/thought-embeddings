//! The names of the machine-local areas ([`Store::local`](crate::Store::local)) the workspace's crates keep, written
//! once so every crate that reads or prunes an area names the same folder.
//!
//! # Examples
//!
//! ```
//! use the_store::{Store, areas};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let root = tempfile::tempdir()?;
//! let store = Store::open(root.path())?;
//!
//! assert_eq!(store.local(areas::DOWNLOADS)?, root.path().join("local").join("downloads"));
//! # Ok(())
//! # }
//! ```

/// Partial downloads, and the scratch folders a model pin reads in; old ones are pruned.
pub const DOWNLOADS: &str = "downloads";

/// The compute runtime's tuning folders, one per build; old ones are pruned.
pub const COMPUTE: &str = "compute";

/// The live folders of runs in progress: a run's lock, status and unsealed journal.
pub const LIVE: &str = "live";
