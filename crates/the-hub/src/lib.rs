//! # the-hub
//!
//! Models from the Hugging Face Hub as pinned store artifacts: the types of `models/registry.toml`, Hub URLs, the
//! `pin` that records each file's size and checksum, `hub.file` artifacts verified against that checksum, and the
//! licence each entry carries. Code names no repository; a recipe names a registry entry.
//!
//! - [`Registry`] reads `models/registry.toml`: one [`ModelEntry`] per model, with its commit, files, card and
//!   what a loader builds. An entry with no licence, or whose revision is not a 40-digit commit, is refused.
//! - `pin` asks the Hub which commit a revision is and what the commit holds, and prints the entry with every size
//!   and SHA-256 filled in. The owner runs it; nothing else asks the Hub about a repository.
//! - `fetch()` downloads the files the store lacks, resumably, checked against the registry as bytes arrive, several
//!   at once on the process's network budget; each file becomes a `hub.file` artifact as soon as it is checked.
//!   [`add`] imports the same files from a folder under the same keys, [`verify`] hashes them again, and
//!   [`Snapshot`] opens the artifacts of a model for a loader.
//! - [`licence`] classifies licences and decides whether a model may be used.
//!
//! A file's key ([`file_recipe`]) is made from the registry alone, so [`status`] says what is in the store with no
//! network. Nothing downloads by itself: a run that finds a model's files missing stops, and the owner calls
//! `fetch()`.
//!
//! The token is read from `THE_HF_TOKEN` and the endpoint from `THE_HF_ENDPOINT`, both through
//! [`the_store::env_var`] (see [`HubOptions::from_env`]). The token is sent as one header; it is never logged and
//! never written into an artifact.
//!
//! **Status:** the registry, pin, fetch, add and verify are built. The crate's phase gate has not passed, so
//! [`STATUS`] says `built: false`. `the::CRATES` lists it and `the bench` prints it.
//!
//! # Features
//!
//! `testing` adds the `testing` module: a fixture registry and a local server that replays the Hub's answers.
//!
//! `net` adds what reaches the Hub: `pin`, `fetch()` and its async form, and `obtain` (datasets and models on one
//! network budget), through the-ingest's own `net` feature. Off by default, so a crate that only reads the registry
//! or the store compiles no HTTP client; the `the` facade turns it on.
//!
//! # Examples
//!
//! ```
//! let status = the_hub::STATUS;
//!
//! assert_eq!(status.name, env!("CARGO_PKG_NAME"), "the status names its own crate");
//! assert!(!status.summary.is_empty());
//! ```

use the_store::CrateStatus;

pub mod api;
pub mod error;
pub mod fetch;
pub mod licence;
#[cfg(feature = "net")]
pub mod obtain;
pub mod registry;
mod scratch;
pub mod source;
#[cfg(feature = "net")]
mod spawned;
#[cfg(test)]
mod test_support;
#[cfg(feature = "testing")]
pub mod testing;

pub use api::ShapeCheck;
#[cfg(feature = "net")]
pub use api::pin;
pub use error::HubError;
pub use fetch::{FileState, HubOptions, ModelState, Snapshot, add, status, status_many, verify};
#[cfg(feature = "net")]
pub use fetch::{fetch, fetch_async, fetch_planned};
#[cfg(feature = "net")]
pub use obtain::{DatasetObtained, DatasetPlan, ObtainOptions, ObtainSummary, obtain, obtain_async};
pub use registry::Registry;
pub use source::{HUB_FILE_VERSION, ModelEntry, SourceFile, file_recipe};

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-hub",
  phase: 3,
  built: false,
  summary: "The model registry, pinned Hub files as store artifacts, and the licence of each model",
};
