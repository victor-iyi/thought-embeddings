//! # the-dash
//!
//! The live dashboard that ships with the binary: an HTTP server (axum on the one async runtime of `the-io`, kept-alive
//! connections behind a head gate with one deadline per request head), its JSON API and event stream, run control
//! behind the request checks, jobs the page starts as children of the binary (training, checks, sync, models,
//! datasets), embedded assets, a snapshot, and host and GPU readings. Cheap reads run on the store's
//! call lane and heavy ones on the global rayon pool, so no file call runs on a runtime thread. It reaches no tensor
//! library; the host hands it what only Burn's crates know.

use std::sync::{Mutex, MutexGuard, PoisonError};

// The integration tests' shared helpers name the crate by its own name; a unit test that compiles them needs it too.
#[cfg(test)]
extern crate self as the_dash;

pub mod api;
pub mod assets;
pub mod control;
pub mod error;
pub mod http;
pub mod ops;
pub mod probe;
pub mod snapshot;
pub mod stream;
#[cfg(feature = "testing")]
pub mod testing;

pub use api::free_bytes;
pub use http::{DashOptions, Dashboard, HostInfo, Limits, serve};
pub use probe::system as probe;
pub use snapshot::{Selection, Snapshot, snapshot};

/// Locks `mutex`, taking the value a panicking holder left: every lock of this crate guards data a reader may still
/// use, never an invariant a half-done update could break.
pub(crate) fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
  mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
