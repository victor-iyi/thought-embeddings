//! # thought-embeddings
//!
//! The Rust API of thought-embeddings in one dependency: each crate is re-exported under a short module name, and [`CRATES`]
//! lists where every crate stands against the implementation plan. The `the` binary and the Python package both
//! read the list from here, so adding a crate means adding it once.
//!
//! [`telemetry`] installs the one `tracing` subscriber every host shares.
//!
//! | Module | Crate | What it holds |
//! |---|---|---|
//! | [`store`] | `the-store` | the content-addressed store: artifacts, recipes, pins, tiers, gc |
//! | [`ir`] | `the-ir` | THE-IR, the dataset-agnostic intermediate representation |
//! | [`adapter`] | `the-adapter` | the adapter contract and the native readers (MAT v5) |
//! | [`ingest`] | `the-ingest` | the engine: fetch, build, verify, and the pinned indexes |
//! | [`data`] | `the-data` | the dataset adapters and the dataset registry |
//! | [`verdict`] | `the-verdict` | metrics with their basis, floors, statistics |
//! | [`kernels`] | `the-kernels` | custom compute kernels |
//! | [`nn`] | `the-nn` | the models |
//! | [`train`] | `the-train` | training and the run matrix |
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

pub mod telemetry;

pub use the_store::CrateStatus;
pub use {
  the_adapter as adapter, the_data as data, the_ingest as ingest, the_ir as ir, the_kernels as kernels,
  the_lens as lens, the_nn as nn, the_store as store, the_telepath as telepath, the_train as train,
  the_verdict as verdict,
};

/// Every library crate in the workspace, in phase order, each listed once.
///
/// The `the bench` table and the Python package's `crates()` read this list, so a new crate is added here and nowhere
/// else.
pub const CRATES: [CrateStatus; 11] = [
  the_store::STATUS,
  the_ir::STATUS,
  the_adapter::STATUS,
  the_ingest::STATUS,
  the_data::STATUS,
  the_verdict::STATUS,
  the_kernels::STATUS,
  the_nn::STATUS,
  the_train::STATUS,
  the_telepath::STATUS,
  the_lens::STATUS,
];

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
