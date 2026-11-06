//! # zte-ingest
//!
//! Reads the ZuCo corpus exactly once: each local `results*.mat` file, keyed by its content hash, streamed losslessly
//! into the canonical store (L2), digested, checked against an independent reference, and indexed.
//!
//! [`mat`] reads MAT v5 files, [`zuco`] writes, reads and digests one file's L2, [`pipeline`] runs the corpus
//! ([`parse`], [`verify`]) and [`probe()`] dumps any MAT file's schema. Fetching the Drive zips by byte range
//! (L1, with their CRC-32s) is not built: the corpus is read from a local extract.
//!
//! # Examples
//!
//! ```
//! use zte_ingest::{IngestError, probe};
//!
//! // Any MAT v5 file's schema; a path that is not one is a typed error, never a panic.
//! let error = probe("no-such-file.mat").unwrap_err();
//! assert!(matches!(error, IngestError::Mat(_)));
//! ```

pub mod error;
mod location;
pub mod mat;
pub mod pipeline;
pub mod probe;
pub mod zuco;

pub use error::IngestError;
pub use location::{CORPUS_ENV, PARITY_ENV, default_corpus, default_parity};
pub use pipeline::{
  CORPUS_PIN, CorpusFile, CorpusIndex, DEFAULT_JOBS, Options, ParityState, ParityStatus, ParseSummary, Task,
  VerifySummary, default_jobs, parse, pinned_index, require_verified, verified_index, verify,
};
pub use probe::{Probe, probe, probe_with};

use zte_store::CrateStatus;

/// This crate's status.
pub const STATUS: CrateStatus = CrateStatus {
  name: "zte-ingest",
  phase: 1,
  // The phase-1 gate includes the ranged, resumable Drive fetch with in-stream CRC checks, which is not built.
  built: false,
  summary: "Parser, lossless L2, digests and corpus pipeline built; the ranged Drive fetch (L1, CRC) is open",
};
