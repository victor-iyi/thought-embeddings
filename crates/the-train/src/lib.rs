//! # the-train
//!
//! Trains the thought encoder.
//!
//! - The loss is a symmetric multi-positive InfoNCE. Each anchor's negatives are matched to it in length and task.
//! - Model selection reads named validation subjects, never the held-out one.
//! - A stopped run resumes exactly.
//! - The runs of a run matrix are store artifacts keyed by recipe, so they share work at the stage level.
//!
//! **Status:** not built yet; phase 4 builds it. The crate exists now so that the workspace's dependency graph, the
//! CLI and the Python package are wired end to end from phase 0. `the::CRATES` lists its [`STATUS`] and `the bench`
//! prints it.
//!
//! # Examples
//!
//! ```
//! let status = the_train::STATUS;
//!
//! assert_eq!(status.name, env!("CARGO_PKG_NAME"), "the status names its own crate");
//! assert!(!status.summary.is_empty());
//! ```

use the_store::CrateStatus;

pub mod catalog;
pub mod contrastive;
pub mod error;
pub mod evaluate;
pub mod export;
pub mod feed;
pub mod guard;
pub mod host;
pub mod keys;
pub mod lifecycle;
pub mod matrix;
pub mod objective;
pub mod optim;
pub mod parts;
pub mod plan;
pub mod recipe;
pub mod sampler;
#[cfg(feature = "testing")]
pub mod testing;

pub use catalog::{Catalog, PlanOptions};
pub use contrastive::{ContrastiveFit, WarmReport, run, stopped_spec, warm, warm_runs};
pub use evaluate::{Embedded, Report, StoredEmbeddings, embed, embed_with_readings, evaluate};
pub use export::{ExportOptions, ExportReport, export};
pub use keys::RunSpec;
pub use lifecycle::{FinishedRun, Outcome, find_finished};
pub use matrix::{matrix, summaries, summary, work};
pub use plan::{Plan, PlannedRun, plan};
pub use recipe::{Exec, Recipe};

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-train",
  phase: 4,
  built: false,
  summary: "Training: the stratified sampler, runs keyed by recipe and the fold x seed x arm matrix",
};
