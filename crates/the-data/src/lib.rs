//! # the-data
//!
//! Everything dataset-specific lives here, one submodule per dataset. Each submodule holds an adapter: what the
//! `the-ingest` engine runs to fetch, parse and lower that dataset into THE-IR, once.
//!
//! - [`zuco1`] is ZuCo 1.0 and [`zuco2`] is ZuCo 2.0. Each keeps only its identity and its format reader.
//! - [`zuco`] is what the two share: the L2 layout, the digest, the lowering and the adapter itself.
//! - [`registry`] lists every dataset the project knows, implemented or planned.
//! - [`adapter`] finds an implemented dataset by id. [`DEFAULT`] is the one commands use when none is named.
//!
//! Views over THE-IR live in `the-view`, apart from the adapters, so a view's dependencies never re-key an adapter's
//! artifacts.
//!
//! # Examples
//!
//! Find an adapter by its dataset id:
//!
//! ```
//! use the_adapter::{Adapter, IngestError};
//!
//! let zuco = the_data::adapter("zuco1")?;
//! assert_eq!(zuco.card().name, "ZuCo 1.0");
//! assert!(matches!(the_data::adapter("no-such-set"), Err(IngestError::UnknownDataset { .. })));
//! # Ok::<(), IngestError>(())
//! ```

pub mod registry;
#[cfg(test)]
mod support;
pub mod zuco;
pub mod zuco1;
pub mod zuco2;

use the_adapter::{Adapter, IngestError};
use the_store::CrateStatus;

/// Every implemented adapter, by dataset id.
pub static ADAPTERS: [&(dyn Adapter + Send); 2] = [&zuco1::ZUCO1, &zuco2::ZUCO2];

/// The ids of every implemented dataset, in [`ADAPTERS`] order.
pub const IMPLEMENTED: &[&str] = &[zuco1::DATASET, zuco2::DATASET];

/// The dataset a command or binding uses when none is named: ZuCo 1.0, the reference corpus.
pub const DEFAULT: &str = zuco1::DATASET;

/// The adapter of dataset `id`, for the `the-ingest` engine to run.
///
/// The id is compared exactly, as [`IMPLEMENTED`] lists it (`zuco1`, not `ZuCo`).
///
/// # Errors
///
/// [`IngestError::UnknownDataset`] for an id no adapter implements; it names the implemented ones.
///
/// # Examples
///
/// ```
/// let zuco = the_data::adapter("zuco1")?;
/// assert_eq!(zuco.id(), "zuco1");
/// # Ok::<(), the_adapter::IngestError>(())
/// ```
pub fn adapter(id: &str) -> Result<&'static dyn Adapter, IngestError> {
  ADAPTERS
    .iter()
    .find(|adapter| adapter.id() == id)
    .map(|adapter| *adapter as &'static dyn Adapter)
    .ok_or_else(|| IngestError::UnknownDataset {
      dataset: id.to_owned(),
      implemented: IMPLEMENTED,
    })
}

/// This crate's status.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-data",
  phase: 1,
  built: true,
  summary: "Dataset adapters, one submodule per dataset (ZuCo 1.0, ZuCo 2.0), and the dataset registry",
};

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn every_adapter_is_listed_once_under_its_own_id() {
    assert_eq!(ADAPTERS.len(), IMPLEMENTED.len());

    for (adapter, id) in ADAPTERS.iter().zip(IMPLEMENTED) {
      assert_eq!(adapter.id(), *id);
      assert_eq!(adapter.card().id, *id);
    }
  }

  #[test]
  fn the_default_dataset_is_implemented() {
    assert!(IMPLEMENTED.contains(&DEFAULT));
    assert!(adapter(DEFAULT).is_ok());
  }
}
