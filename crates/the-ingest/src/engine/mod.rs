//! The engine: runs any [`Adapter`] over its source once, the same way for every dataset.
//!
//! - [`build`] parses and lowers every unit, then publishes and pins the source index ([`source_pin`]) and the THE-IR
//!   dataset index ([`dataset_pin`]).
//! - [`verify`] digests each native artifact, compares it with an independent reader's reference digest, and
//!   republishes both indexes with the outcome. Only a dataset whose every unit passed is `verified`.
//! - [`pinned_dataset`] opens the pinned THE-IR dataset, and [`pinned_index`] reads its index alone.
//!
//! Each unit runs start to finish in one job (source -> native artifact -> recording), the largest units first, so
//! lowering overlaps parsing instead of waiting for the slowest file.
//!
//! A source file is read once. When the store does not know its fingerprint, the parse hashes it in the same pass
//! and the artifact is keyed afterwards. A source whose fingerprint the store has lost (a folder mounted again, a
//! copy, a restore) but whose bytes the store's record or the last index still describes is hashed, not parsed again.
//!
//! A build may also run while its files download ([`build_as_ready`], and with `net` `fetch_and_build`): each unit
//! starts once its own files are in place ([`Ready`]).
//!
//! Every stage is a store artifact (`get_or_create`). A rerun on an unchanged source opens nothing but the indexes,
//! and a build that was interrupted finds its finished units in the store.
//!
//! # Examples
//!
//! A cancelled build pins nothing, and the next build does the work:
//!
//! ```
//! use the_ingest::testing::Demo;
//! use the_ingest::{Options, build, pinned_dataset};
//! use the_store::Store;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let work = tempfile::tempdir()?;
//! let root = work.path().join("demo");
//! std::fs::create_dir_all(&root)?;
//! std::fs::write(root.join("S1.csv"), "The cat sat.;1 2 3 4\n")?;
//!
//! let store = Store::open(work.path().join("store"))?;
//!
//! // A host cancels through a clone of the flag (from its signal handler, say). Here it fires before the build.
//! let options = Options::default();
//! options.cancel.clone().cancel();
//!
//! let error = build(&store, &Demo::default(), &root, &options).unwrap_err();
//! assert!(error.is_cancelled());
//! assert!(pinned_dataset(&store, Demo::ID)?.is_none());
//!
//! // The same folder and store, a fresh flag: the build runs and pins its indexes.
//! build(&store, &Demo::default(), &root, &Options::default())?;
//! assert!(pinned_dataset(&store, Demo::ID)?.is_some());
//! # Ok(())
//! # }
//! ```
//!
//! [`Adapter`]: crate::Adapter
//! [`build`]: fn@build
//! [`verify`]: fn@verify
//! [`source_pin`]: crate::source_pin
//! [`dataset_pin`]: crate::dataset_pin

mod build;
#[cfg(feature = "net")]
mod pipeline;
mod publish;
mod ready;
mod recipes;
mod records;
mod references;
mod schedule;
mod sources;
mod summary;
#[cfg(test)]
mod test_adapter;
mod verify;

pub use build::build;
#[cfg(feature = "net")]
pub use pipeline::{fetch_and_build, fetch_and_build_blocking};
pub use publish::{pinned_dataset, pinned_index};
pub use ready::Ready;
pub use schedule::build_as_ready;
pub use summary::{BuildSummary, StageTimes, UnitOutcome};
pub use verify::{UnitParity, VerifySummary, verify};

// A log filter and a host's logger name are made from an event's target, so the engine's events keep this one
// whichever of its files their code is in.
/// The `tracing` target of every event and span of the engine.
const TARGET: &str = module_path!();

/// Artifact kind of one lowered recording.
pub(crate) const RECORDING_KIND: &str = "ir.recording";

/// Artifact kind of a dataset index.
pub(crate) const DATASET_KIND: &str = "ir.dataset";

/// Artifact kind of a native artifact's digest.
pub(crate) const DIGEST_KIND: &str = "ingest.digest";

/// Artifact kind of a digest's comparison with a reference digest.
pub(crate) const PARITY_KIND: &str = "ingest.parity";

/// The digest artifact's file.
pub(crate) const DIGEST_FILE: &str = "digest.json";

/// The parity artifact's file.
pub(crate) const PARITY_FILE: &str = "parity.json";
