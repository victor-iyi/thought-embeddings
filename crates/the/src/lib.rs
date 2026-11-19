//! # thought-embeddings
//!
//! The Rust API of thought-embeddings in one dependency. Every library crate of the workspace is re-exported under a
//! short module name, so `the::store::Store` is `the_store::Store`.
//!
//! This crate adds five things of its own:
//!
//! - [`CRATES`] lists every crate once, with the phase that builds it and whether it is built. The `the` binary and
//!   the Python package read the list from here, so a new crate is added in one place.
//! - [`telemetry`] installs the one `tracing` subscriber every host shares.
//! - [`dotenv`] reads the workspace's `.env`.
//! - [`open_store`] opens the store the `the` binary would, in one call.
//! - [`host_info`] describes the host to the dashboard, so the binary and the Python package send the same record.
//!
//! | Module | Crate | What it holds |
//! |---|---|---|
//! | [`store`] | `the-store` | the content-addressed store: artifacts, recipes, pins, tiers, gc |
//! | [`ir`] | `the-ir` | THE-IR, the dataset-agnostic intermediate representation |
//! | [`adapter`] | `the-adapter` | the adapter contract, the shared format readers, parity digests, sample conversion |
//! | [`ingest`] | `the-ingest` | the engine: fetch, build, verify, and the pinned indexes |
//! | [`data`] | `the-data` | the dataset adapters and the dataset registry |
//! | [`view`] | `the-view` | views over THE-IR: epochs, masks, splits, fitted transforms, packed batches |
//! | [`verdict`] | `the-verdict` | metrics with their basis, floors, statistics |
//! | [`compute`] | `the-compute` | devices, backend settings, precision, measurement |
//! | [`kernels`] | `the-kernels` | custom compute kernels |
//! | [`formats`] | `the-formats` | weight containers: safetensors, PyTorch, ONNX, burnpack |
//! | [`hub`] | `the-hub` | the model registry and pinned Hub files |
//! | [`nn`] | `the-nn` | the models |
//! | [`text`] | `the-text` | text encoders, tokenisers and text targets |
//! | [`runs`] | `the-runs` | runs on disk: events, segments, control, listing |
//! | [`train`] | `the-train` | training and the run matrix |
//! | [`dash`] | `the-dash` | the live dashboard |
//! | [`telepath`] | `the-telepath` | the decoder |
//! | [`lens`] | `the-lens` | read-outs for one reading |
//!
//! # Examples
//!
//! Which crates are built, and a store opened through the facade:
//!
//! ```
//! use the::store::Store;
//!
//! let built: Vec<&str> = the::CRATES.iter().filter(|c| c.built).map(|c| c.name).collect();
//! assert!(built.contains(&"the-store"));
//!
//! let dir = tempfile::tempdir()?;
//! let store = Store::open(dir.path())?;
//! assert_eq!(store.status()?.artifacts, 0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod dotenv;
pub mod telemetry;
#[cfg(feature = "testing")]
pub mod testing;

use the_compute::Settings;
use the_dash::HostInfo;
use the_store::{Cancel, Store, StoreError};
use the_train::error::TrainError;

pub use the_store::CrateStatus;
pub use {
  the_adapter as adapter, the_compute as compute, the_dash as dash, the_data as data, the_formats as formats,
  the_hub as hub, the_ingest as ingest, the_ir as ir, the_kernels as kernels, the_lens as lens, the_nn as nn,
  the_runs as runs, the_store as store, the_telepath as telepath, the_text as text, the_train as train,
  the_verdict as verdict, the_view as view,
};

/// Every library crate in the workspace, in phase order, each listed once.
///
/// The `the bench` table and the Python package's `crates()` read this list, so a new crate is added here and nowhere
/// else.
///
/// # Examples
///
/// ```
/// let phases: Vec<u8> = the::CRATES.iter().map(|status| status.phase).collect();
///
/// assert!(phases.is_sorted(), "the crate of an earlier phase comes first");
/// assert_eq!(the::CRATES[0].name, "the-store");
/// ```
pub const CRATES: [CrateStatus; 18] = [
  the_store::STATUS,
  the_ir::STATUS,
  the_adapter::STATUS,
  the_ingest::STATUS,
  the_data::STATUS,
  the_view::STATUS,
  the_verdict::STATUS,
  the_compute::STATUS,
  the_kernels::STATUS,
  the_formats::STATUS,
  the_hub::STATUS,
  the_nn::STATUS,
  the_text::STATUS,
  the_runs::STATUS,
  the_train::STATUS,
  the_dash::STATUS,
  the_telepath::STATUS,
  the_lens::STATUS,
];

/// Why [`open_store`] could not open the workspace's store.
#[derive(Debug, thiserror::Error)]
pub enum OpenError {
  /// The workspace's `.env` could not be found or read.
  #[error(transparent)]
  Dotenv(#[from] dotenv::DotenvError),
  /// No default root could be found, or the store could not be opened or created.
  #[error(transparent)]
  Store(#[from] StoreError),
}

// A caller that opened `Store::open(default_root()?)` without loading the `.env` first would miss a `THE_STORE` set
// there, and so read and build into another store than the binary does. One call does both, in the right order.
/// Opens the local store this workspace uses: the one the `the` binary opens when given no `--store`.
///
/// Two steps, in this order:
///
/// 1. The workspace's `.env` is registered ([`dotenv::load`]), so a `THE_STORE` it sets counts.
/// 2. [`store::default_root`] names the store: an absolute `THE_STORE`, else `res/store` in the enclosing workspace.
///
/// The store is created if it does not exist yet. No remote tier is attached; add one with
/// [`store::Store::with_remote`].
///
/// # Errors
///
/// [`OpenError::Dotenv`] if the `.env` cannot be located or parsed, and [`OpenError::Store`] if `THE_STORE` is
/// relative, no workspace is found, or the store cannot be opened.
///
/// # Examples
///
/// ```no_run
/// let store = the::open_store()?;
/// println!("{} artifacts in {}", store.status()?.artifacts, store.root().display());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn open_store() -> Result<Store, OpenError> {
  dotenv::load()?;

  Ok(Store::open(the_store::default_root()?)?)
}

/// What a host tells the dashboard it cannot compute itself: `version`, the backends built, the devices with the tuning
/// state of the build, the parts by slot and the numerics epoch runs are keyed by.
///
/// # Errors
///
/// [`TrainError::Compute`] when the tuning folder in `settings` cannot be listed or read, or `cancel` fires;
/// [`TrainError::Store`] when that folder's path cannot be written as JSON.
///
/// # Examples
///
/// ```
/// let dir = tempfile::tempdir()?;
/// let settings = the::compute::Settings::in_dir(dir.path().join("compute"));
/// let host = the::host_info("1.0.0", &settings, &the::store::Cancel::default())?;
///
/// assert_eq!(host.version, "1.0.0");
/// assert!(host.parts["slots"].as_array().is_some_and(|slots| !slots.is_empty()));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[expect(
  clippy::result_large_err,
  reason = "the-train's own error, as every call of the-train returns it, so a host maps one type"
)]
pub fn host_info(version: impl Into<String>, settings: &Settings, cancel: &Cancel) -> Result<HostInfo, TrainError> {
  Ok(HostInfo {
    version: version.into(),
    built: the_train::host::built(),
    devices: the_train::host::devices(settings, cancel)?,
    parts: the_train::host::parts_by_slot(),
    numerics: Some(the_compute::NUMERICS_EPOCH.to_owned()),
  })
}

// The Rust blocks of these pages compile and run under `cargo test --doc`, so a page's code cannot drift from the API
// unnoticed. Only doctest builds see them; they add nothing to the crate.
/// The `docs/ingest/README.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/ingest/README.md")]
mod ingest_page {}

/// The `docs/store/README.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/store/README.md")]
mod store_page {}

/// The `docs/store/get-or-create.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/store/get-or-create.md")]
mod store_get_or_create_page {}

/// The `docs/datasets/zuco/README.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/datasets/zuco/README.md")]
mod zuco_page {}

/// The `docs/formats/mat-v5/README.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/formats/mat-v5/README.md")]
mod mat_v5_page {}

/// The `docs/formats/mat-v73-hdf5/README.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/formats/mat-v73-hdf5/README.md")]
mod mat_v73_page {}

/// The `docs/ir/api.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/ir/api.md")]
mod ir_api_page {}

/// The `docs/ir/reader.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/ir/reader.md")]
mod ir_reader_page {}

/// The `docs/datasets/adapter-contract.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/datasets/adapter-contract.md")]
mod adapter_contract_page {}

/// The `docs/datasets/adding-a-dataset.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/datasets/adding-a-dataset.md")]
mod adding_a_dataset_page {}

/// The `docs/ir/README.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/ir/README.md")]
mod ir_page {}

/// The `docs/views/README.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/views/README.md")]
mod views_page {}

/// The `docs/views/determinism.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/views/determinism.md")]
mod views_determinism_page {}

/// The `docs/views/epochs.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/views/epochs.md")]
mod views_epochs_page {}

/// The `docs/views/epoch-artifact.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/views/epoch-artifact.md")]
mod views_epoch_artifact_page {}

/// The `docs/views/masks.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/views/masks.md")]
mod views_masks_page {}

/// The `docs/views/splits.md` page's Rust blocks, as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/views/splits.md")]
mod views_splits_page {}

#[cfg(test)]
mod tests {
  use super::CRATES;

  #[test]
  fn crates_are_listed_once_in_phase_order() {
    let names: std::collections::HashSet<_> = CRATES.iter().map(|c| c.name).collect();

    assert_eq!(names.len(), CRATES.len());
    assert!(CRATES.windows(2).all(|pair| pair[0].phase <= pair[1].phase));
  }
}
