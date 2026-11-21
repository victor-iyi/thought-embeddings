//! # the-ingest
//!
//! The ingest engine, the same for every dataset. An [`Adapter`] says what a dataset is: its card, where its files
//! are, how to parse and lower one unit. The engine does the rest, once.
//!
//! - `fetch()` downloads the published files, several at once. A download resumes where it stopped and is checked
//!   against the size and checksum its host publishes. A failure that may pass is retried; one that will not is not.
//! - [`build`] runs every unit (one recording's source files) start to finish, units side by side: source -> native
//!   artifact ([`Native`], optional) -> THE-IR recording. Each source byte is read once. It then indexes the source
//!   (pinned `source.<id>`) and the recordings (pinned `dataset.<id>`).
//! - [`build_as_ready`] is that build while the files arrive: a unit starts once its own files are in place
//!   ([`Ready`]). With `net`, `fetch_and_build` runs a fetch and such a build side by side.
//! - [`verify`] compares each native artifact's digest with an independent reader's ([`Parity`]) and republishes
//!   both indexes with the outcome.
//!
//! Every stage is a `the-store` artifact, so a rerun on an unchanged source does no work. A run that was interrupted
//! picks up where it stopped: a download resumes from its partial file, a build finds its finished units in the
//! store.
//!
//! Dataset-specific code lives in the adapters (`the-data`). They are written against `the-adapter`: the contract,
//! and the format readers adapters share ([`mat`] reads MAT v5, [`probe()`] prints any MAT file's schema). This crate
//! re-exports all of it.
//!
//! [`default_source`], [`source_dir`] and [`default_parity`] say where a dataset lives when nobody names a folder.
//!
//! Two examples run without data. `csv_dataset` writes an adapter step by step and builds it twice
//! (`cargo run -p the-ingest --example csv_dataset`). `resume_build` cancels a build and lets the next one finish it
//! (`cargo run -p the-ingest --example resume_build`).
//!
//! # Features
//!
//! `testing` adds the `testing` module: a demo dataset (`testing::Demo`, `testing::CheckedDemo`) and a local HTTP
//! server (`testing::Server`), for tests, doctests and examples. It also turns on `the-adapter`'s MAT file writers
//! (`mat::testing`, `mat73::testing`). The examples in these docs use it.
//!
//! `net` adds the downloads: `fetch()` and `fetch_files`, their awaited forms `fetch_async` and `fetch_files_async`,
//! and the `net` module with the one HTTP client of the process (`net::Client`) on the async runtime they run on. It
//! is off by default, so no artifact's key depends on the socket stack; the `the` facade turns it on. Without it the
//! fetch module keeps its plain data and digests: `FetchSummary`, `FetchOptions`, `RemoteFile`, `sha256_file`.
//!
//! # Examples
//!
//! A folder of the demo dataset is built, and what the build pinned is read back:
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
//! std::fs::write(root.join("S1.csv"), "The cat sat.;1 2 3 4\nA dog ran.;5 6 7\n")?;
//! std::fs::write(root.join("S2.csv"), "The cat sat.;9 8 7 6\n")?;
//!
//! let store = Store::open(work.path().join("store"))?;
//!
//! // One unit per file: each is read once, lowered to a recording, and indexed.
//! let built = build(&store, &Demo::default(), &root, &Options::default())?;
//! assert_eq!(built.lowered(), 2);
//!
//! // The dataset index is pinned under the dataset's id, where every later reader finds it.
//! let (key, dataset) = pinned_dataset(&store, Demo::ID)?.ok_or("the build pinned it")?;
//! assert_eq!(key, built.key);
//! assert_eq!(dataset.index().subjects, ["S1", "S2"]);
//! # Ok(())
//! # }
//! ```

mod engine;
pub mod fetch;
mod index;
mod jobs;
mod location;
#[cfg(feature = "net")]
pub mod net;
#[cfg(test)]
mod test_support;
#[cfg(feature = "testing")]
pub mod testing;
mod util;

pub use engine::{
  BuildSummary, Ready, StageTimes, UnitOutcome, UnitParity, VerifySummary, build, build_as_ready, pinned_dataset,
  pinned_index, verify,
};
#[cfg(feature = "net")]
pub use engine::{fetch_and_build, fetch_and_build_blocking};
pub use fetch::{FetchOptions, FetchSummary, Fetched, FetchedFile, Obtained};
#[cfg(feature = "net")]
pub use fetch::{fetch, fetch_async, fetch_files, fetch_files_async};
pub use index::{
  ParityState, ParityStatus, SourceIndex, SourceRecord, UnitRecord, dataset_pin, pinned_source, require_verified,
  source_pin, verified_source,
};
pub use jobs::{DEFAULT_JOBS, Options, default_jobs};
pub use location::{DATA_ENV, PARITY_ENV, default_parity, default_source, source_dir};
#[cfg(feature = "net")]
pub use net::{Client, Ranged, from_io};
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
