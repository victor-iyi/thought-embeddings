//! # the-io
//!
//! The one async runtime of the workspace, and the bridges between it and blocking threads. Sockets and timers run
//! on it; nothing else builds a runtime.
//!
//! - [`runtime`]: one tokio runtime per process, built on first use (`THE_IO_WORKERS` workers, 2 by default) and
//!   built again in a forked child. Its threads are marked, so the store's blocking calls panic there in debug builds.
//! - [`block_on`]: a blocking thread waits for a future run on the runtime; a cancel ends the wait. It refuses on a
//!   runtime thread and on any rayon worker, where waiting could deadlock.
//! - [`compute`] hands work to a rayon pool and [`blocking`] to one of the store's file lanes
//!   ([`the_store::io::Lane`]); both are awaited.
//! - [`ordered`] runs a bounded number of futures at once and collects them by index; [`Flight`] runs one key's work
//!   once for every caller that asks while it runs; a [`Class`] names a kind of bounded work and its permits.
//! - [`shutdown`] waits for the work in flight at exit.
//!
//! # Examples
//!
//! ```
//! use the_store::Cancel;
//!
//! let cancel = Cancel::new();
//! let doubled = async {
//!   let value = the_io::compute(None, &Cancel::new(), |_| 21).await?;
//!
//!   Ok::<_, the_io::IoError>(value * 2)
//! };
//!
//! assert_eq!(the_io::block_on(doubled, &cancel)??, 42);
//! assert_eq!(the_io::STATUS.name, env!("CARGO_PKG_NAME"), "the status names its own crate");
//! # Ok::<(), the_io::IoError>(())
//! ```

mod block;
mod bridge;
mod class;
mod error;
mod flight;
mod jobs;
mod lossy;
mod ordered;
mod runtime;
#[cfg(test)]
mod testing;

use the_store::CrateStatus;

pub use block::block_on;
pub use bridge::{blocking, compute};
pub use class::Class;
pub use error::IoError;
pub use flight::Flight;
pub use jobs::{Shutdown, shutdown};
pub use lossy::LossyQueue;
pub use ordered::ordered;
pub use runtime::{runtime, runtimes_built, try_runtime};

/// The most downloads at once, and their default: the bound of `THE_DOWNLOADS`.
pub const MAX_DOWNLOADS: usize = 6;

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-io",
  phase: 0,
  built: false,
  summary: "The one async runtime, for sockets and timers",
};
