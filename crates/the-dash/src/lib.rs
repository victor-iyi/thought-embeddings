//! # the-dash
//!
//! The live dashboard that ships with the binary: an HTTP server (axum on the one async runtime of `the-io`, kept-alive
//! connections behind a head gate with one deadline per request head), its JSON API and event stream, run control
//! behind the request checks, embedded assets, a snapshot, and host and GPU readings. Cheap reads run on the store's
//! call lane and heavy ones on the global rayon pool, so no file call runs on a runtime thread. It reaches no tensor
//! library; the host hands it what only Burn's crates know.
//!
//! **Status:** the server ([`http`]), its JSON API ([`api`]), the event stream ([`stream`]), run control
//! ([`control`]), the embedded assets ([`assets`]), the snapshot ([`mod@snapshot`]) and the device readings
//! ([`mod@probe`]) are written and tested. [`STATUS`]`.built` flips to true when phase 4's gate passes.
//! `the::CRATES` lists its [`STATUS`] and `the bench` prints it.
//!
//! # Examples
//!
//! ```
//! let status = the_dash::STATUS;
//!
//! assert_eq!(status.name, env!("CARGO_PKG_NAME"), "the status names its own crate");
//! assert!(!status.summary.is_empty());
//! ```

use std::sync::{Mutex, MutexGuard, PoisonError};

// The integration tests' shared helpers name the crate by its own name; a unit test that compiles them needs it too.
#[cfg(test)]
extern crate self as the_dash;

use the_store::CrateStatus;

pub mod api;
pub mod assets;
pub mod control;
pub mod error;
pub mod http;
pub mod probe;
pub mod snapshot;
pub mod stream;

pub use api::free_bytes;
pub use http::{DashOptions, Dashboard, HostInfo, Limits, serve};
pub use probe::system as probe;
pub use snapshot::{Selection, Snapshot, snapshot};

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-dash",
  phase: 4,
  built: false,
  summary: "The live dashboard: an HTTP server, its API, stream and control, embedded assets and device readings",
};

/// Locks `mutex`, taking the value a panicking holder left: every lock of this crate guards data a reader may still
/// use, never an invariant a half-done update could break.
pub(crate) fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
  mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
