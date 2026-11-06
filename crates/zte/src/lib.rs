//! # zte
//!
//! The Rust API of zte-rs in one dependency: each crate is re-exported under a short module name, and [`CRATES`]
//! lists where every crate stands against the implementation plan. The `zte-rs` binary and the Python package both
//! read the list from here, so adding a crate means adding it once.
//!
//! [`telemetry`] installs the one `tracing` subscriber every host shares.
//!
//! ```
//! assert!(zte::CRATES.iter().any(|c| c.name == "zte-store" && c.built));
//! ```

pub mod telemetry;

pub use zte_store::CrateStatus;
pub use {
  zte_data as data, zte_ingest as ingest, zte_kernels as kernels, zte_lens as lens, zte_nn as nn, zte_scribe as scribe,
  zte_store as store, zte_train as train, zte_verdict as verdict,
};

/// Every library crate in the workspace, in phase order.
pub const CRATES: [CrateStatus; 9] = [
  zte_store::STATUS,
  zte_ingest::STATUS,
  zte_data::STATUS,
  zte_verdict::STATUS,
  zte_kernels::STATUS,
  zte_nn::STATUS,
  zte_train::STATUS,
  zte_scribe::STATUS,
  zte_lens::STATUS,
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
