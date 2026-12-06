//! # the-train
//!
//! Trains the thought encoder.
//!
//! - The loss is a symmetric multi-positive InfoNCE. Each anchor's negatives are matched to it in length and task.
//! - Model selection reads named validation subjects, never the held-out one.
//! - A stopped run resumes exactly.
//! - The runs of a run matrix are store artifacts keyed by recipe, so they share work at the stage level.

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
pub mod ridge;
pub mod sampler;
#[cfg(feature = "testing")]
pub mod testing;

pub use catalog::{Catalog, PlanOptions};
pub use contrastive::{ContrastiveFit, WarmReport, run, stopped_spec, warm, warm_runs};
pub use evaluate::{EmbedRole, Embedded, Report, StoredEmbeddings, embed, embed_with_readings, evaluate};
pub use export::{ExportOptions, ExportReport, export};
pub use keys::RunSpec;
pub use lifecycle::{FinishedRun, Outcome, find_finished};
pub use matrix::{matrix, summaries, summary, work};
pub use plan::{Plan, PlannedRun, plan};
pub use recipe::{Exec, Recipe};
