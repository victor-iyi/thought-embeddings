//! The machine-local areas ([`Store::local`](crate::Store::local)) the workspace's crates keep, named once so every
//! crate that reads or prunes an area names the same folder.
//!
//! # Examples
//!
//! ```
//! use the_store::{Area, Store};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let root = tempfile::tempdir()?;
//! let store = Store::open(root.path())?;
//!
//! assert_eq!(store.local(Area::Downloads)?, root.path().join("local").join("downloads"));
//! assert_eq!(Area::NAMES, ["downloads", "compute", "live"]);
//! # Ok(())
//! # }
//! ```

// The names are folder names under `local/` in every store on disk: renaming one strands what the area holds.
/// A machine-local area: one folder under the store's `local/`, named by [`Area::name`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, crate::Closed)]
#[closed(rename_all = "lowercase")]
pub enum Area {
  /// Partial downloads, and the scratch folders a model pin reads in; old ones are pruned.
  Downloads,
  /// The compute runtime's tuning folders, one per build; old ones are pruned.
  Compute,
  /// The live folders of runs in progress: a run's lock, status and unsealed journal.
  Live,
}
