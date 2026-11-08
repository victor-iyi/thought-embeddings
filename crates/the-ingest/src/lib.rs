//! # the-ingest
//!
//! The ingest engine, the same for every dataset: an [`Adapter`] says what a dataset is (its card, where its files
//! are, how to parse and lower a unit), and the engine does the rest exactly once.
//!
//! - [`fetch()`] downloads the published files in parallel, resumable and checked against their published checksums,
//!   fingerprinting each from the bytes as they stream in; a transient failure is retried, a permanent one is not.
//! - [`build`] runs every unit (one recording's source files) start to finish on every core: source -> native artifact
//!   ([`Native`], optional) -> THE-IR recording, reading each source byte once (hashed in the same pass when the store
//!   does not know it), then indexes the source (pinned `source.<id>`) and the recordings (pinned `dataset.<id>`).
//! - [`verify`] compares each native artifact's digest with an independent reader's ([`Parity`]) and republishes the
//!   indexes with the outcome.
//!
//! Every stage is a `the-store` artifact, so a rerun on an unchanged source does no work. Dataset-specific code lives
//! in the adapters (`the-data`), written against `the-adapter` (the contract and the shared format readers: [`mat`]
//! reads MAT v5, [`probe()`] dumps any MAT file's schema), which this crate re-exports.
//!
//! Where a dataset lives when nobody says comes from [`default_source`], [`source_dir`] and [`default_parity`]. The
//! `csv_dataset` example walks through an adapter from discovery to a rebuild that does nothing
//! (`cargo run -p the-ingest --example csv_dataset`).
//!
//! # Examples
//!
//! ```
//! use the_ingest::{IngestError, probe};
//!
//! // Any MAT v5 file's schema; a path that is not one is a typed error, never a panic.
//! let error = probe("no-such-file.mat").unwrap_err();
//! assert!(matches!(error, IngestError::Mat(_)));
//! ```

pub mod engine;
pub mod fetch;
pub mod index;
pub mod jobs;
mod location;

pub use engine::{BuildSummary, StageTimes, UnitOutcome, UnitParity, VerifySummary, build, pinned_dataset, verify};
pub use fetch::{FetchSummary, Fetched, FetchedFile, fetch};
pub use index::{
  ParityState, ParityStatus, SourceIndex, SourceRecord, UnitRecord, dataset_pin, pinned_source, require_verified,
  source_pin, verified_source,
};
pub use jobs::{DEFAULT_JOBS, Options, default_jobs};
pub use location::{DATA_ENV, PARITY_ENV, default_parity, default_source, source_dir};
pub use the_adapter::{
  Adapter, Compared, IngestError, Job, Lowering, Native, Parity, Probe, Remote, RemoteFile, Source, Unit, adapter,
  error, hdf5, mat, mat73, probe, probe_with, source,
};

use the_store::CrateStatus;

/// This crate's status: its phase, whether that phase's gate has passed, and a one-line summary for the status table.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-ingest",
  phase: 1,
  built: true,
  summary: "Dataset-agnostic engine: fetch (resumable, checksummed), single-read parse, lower, index, parity",
};
