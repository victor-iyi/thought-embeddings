//! # the-runs
//!
//! What a run is on disk, with no tensor library: its events, the machine-local journal, the chain of segments, the
//! artifact writers and keys, pause and stop control, listing, retention, the uploader and claims, exports, the
//! device probe trait, the difference of two recipes and the cells of a plan.
//!
//! | To do this | Use |
//! | --- | --- |
//! | Begin an attempt, seal a segment | [`attempt::begin`], [`attempt::seal`] |
//! | Write a run's events | [`journal::EventSink`] |
//! | Take a run's lock, write its heartbeat | [`live::Live`] |
//! | Publish states, segments, the record | [`artifacts`] |
//! | Find where a run stopped, join after its head | [`segment::chain`] |
//! | Read a run's events | [`RunReader`] |
//! | Follow a live run's new events | [`RunFollower`] |
//! | Pause, resume, stop, seal | [`control`] |
//! | List runs, open one, check its lineage | [`list()`], [`open`], [`open_with`], [`verify`], [`verify_many`] |
//! | Move pins, forget and prune runs | [`pins`] |
//! | Push to a tier in the background | [`upload::Uploader`] |
//! | Claim a run on a tier | [`claims::Claimer`] |
//! | Export a run as CSV, `TensorBoard` or JSON | [`export`] |
//! | The paths at which two recipes differ | [`diff::paths`] |
//! | A plan as cells | [`plan::cells`] |
//!
//! **Status:** phase 4 builds it; its gate has not passed. `the::CRATES` lists its [`STATUS`] and `the bench`
//! prints it.
//!
//! # Examples
//!
//! ```
//! let status = the_runs::STATUS;
//!
//! assert_eq!(status.name, env!("CARGO_PKG_NAME"), "the status names its own crate");
//! assert!(!status.summary.is_empty());
//! ```

use the_store::CrateStatus;

pub mod artifacts;
pub mod attempt;
pub mod claims;
pub mod control;
pub mod diff;
pub mod error;
pub mod event;
pub mod export;
pub mod journal;
pub mod list;
pub mod live;
pub mod pins;
pub mod plan;
pub mod probe;
pub mod reader;
pub mod segment;
#[cfg(feature = "testing")]
pub mod testing;
pub mod upload;

pub use control::request;
pub use error::RunsError;
pub use list::{list, open, open_with, verify, verify_many};
pub use reader::{ReadOptions, RunFollower, RunReader};

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-runs",
  phase: 4,
  built: false,
  summary: "Runs on disk: events, journal, segments, control, listing, retention, upload, claims and plans",
};
