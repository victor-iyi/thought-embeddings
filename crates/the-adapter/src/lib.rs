//! # the-adapter
//!
//! The contract between a dataset and the ingest engine, plus the source-format readers adapters share.
//!
//! An adapter lowers one dataset's source files into THE-IR; the engine (`the-ingest`) runs every adapter the same
//! way. This crate holds only what an adapter needs to implement and read:
//!
//! - [`Adapter`] is what every dataset implements: its card, where its source is ([`Remote`]), how it splits into
//!   [`Unit`]s, and how a unit is lowered into one recording. [`Native`] is an optional lossless parse of a source
//!   format nothing else reads well, and [`Parity`] checks that parse against an independent reader.
//! - [`Job`] is what a running unit polls for cancellation and reports progress to.
//! - [`Source`] is one source file opened for the single pass that both parses and fingerprints it.
//! - [`ahead()`] runs a reader one item ahead of the code that uses its items, on the caller's rayon pool.
//! - [`mat`] streams MAT v5 files (MATLAB `-v5` to `-v7`), and [`probe()`] dumps any MAT v5 file's schema.
//! - [`mat73`] reads MAT v7.3 files (MATLAB `-v7.3`) into the same [`mat::Value`] trees, over [`hdf5`], a reader of
//!   the HDF5 subset MATLAB writes.
//! - [`parity`] holds the per-pattern digests a [`Parity`] check compares, and their comparison.
//! - [`samples`] converts sample columns of either [`samples::Precision`] to the `f32` THE-IR streams hold.
//! - [`IngestError`] is the one error type of adapters and of the engine.
//!
//! `the-ingest` runs adapters and re-exports everything here.
//!
//! # Examples
//!
//! Reading a MAT file one variable at a time (here built in memory with the `testing` writer):
//!
//! ```
//! use std::io::Cursor;
//!
//! use the_adapter::mat::testing::{WriteOptions, write_mat};
//! use the_adapter::mat::{Char, MatFile, Value};
//!
//! let greeting = Value::Char(Char::from_text("hello"));
//! let bytes = write_mat(&[("greeting", &greeting)], WriteOptions::default())?;
//!
//! let mut file = MatFile::from_reader(Cursor::new(bytes))?;
//! let variable = file.find("greeting")?.expect("the file holds it");
//! assert_eq!(variable.read()?.as_char().map(Char::text).as_deref(), Some("hello"));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! A path that is not a MAT file is a typed error, never a panic:
//!
//! ```
//! use the_adapter::{IngestError, probe};
//!
//! let error = probe("no-such-file.mat").unwrap_err();
//! assert!(matches!(error, IngestError::Mat(_)));
//! ```

// The store keys every producer on its crate's dependency closure; an adapter crate that depended on the engine would
// re-parse every source whenever the engine's HTTP or progress stack changed version, so the contract lives apart.

pub mod adapter;
pub mod ahead;
#[cfg(test)]
mod crew;
pub mod error;
pub mod hdf5;
pub mod mat;
pub mod mat73;
pub mod parity;
pub mod probe;
pub mod samples;
pub mod source;
#[cfg(feature = "strategies")]
pub mod testing;

pub use adapter::{Adapter, Compared, Job, Lowering, Native, Parity, Remote, RemoteFile, Unit};
pub use ahead::ahead;
pub use error::IngestError;
pub use probe::{Probe, VariableProbe, probe, probe_with};
pub use source::Source;

use the_store::CrateStatus;

/// This crate's status, as listed in `the::CRATES`.
///
/// # Examples
///
/// ```
/// assert_eq!(the_adapter::STATUS.name, "the-adapter");
/// assert!(the_adapter::STATUS.built);
/// ```
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-adapter",
  phase: 1,
  built: true,
  summary: "The adapter contract (Adapter, Native, Parity, Source) and shared format readers (MAT v5, MAT v7.3)",
};
