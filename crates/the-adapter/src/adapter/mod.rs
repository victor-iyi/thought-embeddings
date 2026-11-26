//! What a dataset adapter supplies to the engine.
//!
//! An adapter gives its card, where its source is, how to split the source into [`Unit`]s, how to parse a unit
//! natively ([`Native`], optional) and how to lower a unit into one THE-IR recording ([`Adapter::lower`]).
//!
//! The engine (`the_ingest::engine`) does everything else, the same way for every dataset: it fetches, reads each
//! source byte once (hashing it in the same pass), caches every stage in the store, runs units on every core, checks
//! parity and indexes the recordings. An adapter never touches the store or pins, and starts no threads of its own:
//! each unit runs on a rayon pool the engine lends it, so parallel loops inside a parse or a lowering (and
//! [`ahead`](crate::ahead()), which runs a reader one item ahead of its consumer) land on that pool.
//!
//! # Examples
//!
//! The smallest adapter: one unit per `.txt` file, no native parse, a lowering that writes nothing.
//!
//! ```
//! use std::path::Path;
//!
//! use the_adapter::{Adapter, IngestError, Job, Lowering, Source, Unit};
//! use the_ir::{Access, DatasetCard, DatasetId, Modality, Paradigm};
//! use the_store::{FileEntry, Producer, producer};
//!
//! struct Notes;
//!
//! impl Adapter for Notes {
//!   fn id(&self) -> &'static DatasetId {
//!     const { &DatasetId::from_static("notes") }
//!   }
//!
//!   fn card(&self) -> DatasetCard {
//!     DatasetCard {
//!       id: DatasetId::from_static("notes"),
//!       name: "Notes".into(),
//!       version: "1".into(),
//!       modality: Modality::Eeg,
//!       paradigm: Paradigm::NaturalReading,
//!       languages: vec!["en".into()],
//!       citation: "none".into(),
//!       doi: None,
//!       license: "CC0".into(),
//!       access: Access::Open,
//!       url: "https://example.org".into(),
//!       preprocessing: vec![],
//!       adapter: "doc::Notes".into(),
//!       adapter_version: 1,
//!     }
//!   }
//!
//!   fn expected(&self) -> &'static str {
//!     "*.txt"
//!   }
//!
//!   fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
//!     let mut units = Vec::new();
//!     for entry in std::fs::read_dir(root).map_err(|e| IngestError::io(root, e))? {
//!       let path = entry.map_err(|e| IngestError::io(root, e))?.path();
//!       if path.extension().is_some_and(|ext| ext == "txt") {
//!         let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
//!         units.push(Unit::from_files(root, name.clone(), "S1", vec![name])?);
//!       }
//!     }
//!     Ok(units)
//!   }
//!
//!   fn lowering(&self) -> Producer {
//!     producer!("doc/notes", 1)
//!   }
//!
//!   fn lower(
//!     &self,
//!     _: &Lowering<'_>,
//!     _: &mut [Source],
//!     _: &Path,
//!     job: &Job<'_>,
//!   ) -> Result<Vec<FileEntry>, IngestError> {
//!     job.check()?;
//!     Ok(Vec::new())
//!   }
//! }
//!
//! let dir = tempfile::tempdir()?;
//! std::fs::write(dir.path().join("a.txt"), "hello")?;
//! let units = Notes.discover(dir.path())?;
//! assert_eq!(units.len(), 1);
//! assert_eq!(units[0].bytes, 5);
//! // Everything optional defaults to "not provided".
//! assert!(Notes.native().is_none() && Notes.remote().is_none());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod job;
mod native;
mod unit;
mod verify;

use std::path::Path;

use the_ir::{DatasetCard, DatasetId};
use the_store::{Artifact, FileEntry, Producer};

pub use job::Job;
pub use native::Native;
pub use unit::{Remote, RemoteFile, Unit};
pub use verify::{Compared, Parity};

use crate::error::IngestError;
use crate::source::Source;

/// What a lowering reads: the unit, and its native artifact when the adapter has a native parse.
pub struct Lowering<'a> {
  /// The unit being lowered.
  pub unit: &'a Unit,
  /// The unit's native artifact, if the adapter has a native parse ([`Adapter::native`]); `None` otherwise.
  pub native: Option<&'a Artifact>,
}

/// One dataset's adapter: the only dataset-specific code the engine runs.
pub trait Adapter: Sync {
  /// The dataset's id (`alice-eeg`), as `datasets/registry.toml` lists it.
  fn id(&self) -> &'static DatasetId;

  /// The dataset's card: provenance, licence and what the source already did to the data.
  fn card(&self) -> DatasetCard;

  /// Where the source can be downloaded from, if anywhere (defaults to nowhere: the files are put in place by hand).
  fn remote(&self) -> Option<Remote> {
    None
  }

  /// Where a file of the remote listing goes, relative to the source folder.
  ///
  /// Returns `None` for a file the adapter does not read, which is not downloaded; the default reads none.
  ///
  /// # Arguments
  ///
  /// * `remote_path` - The file's path in the remote listing (`/task1- SR/Matlab files/resultsZAB_SR.mat`).
  fn place(&self, remote_path: &str) -> Option<String> {
    let _ = remote_path;

    None
  }

  /// Whether to list a folder of the remote listing.
  ///
  /// Listing only the folders that hold wanted files keeps a large project's listing to a few requests. The default
  /// lists every folder.
  ///
  /// # Arguments
  ///
  /// * `remote_folder` - The folder's path in the remote listing (`/task1- SR/`).
  fn descend(&self, remote_folder: &str) -> bool {
    let _ = remote_folder;

    true
  }

  /// What [`Adapter::discover`] looks for, quoted by an error that finds nothing (`results<SUBJECT>_<TASK>.mat`).
  fn expected(&self) -> &'static str;

  /// The units under the source folder `root`, in any order (the engine sorts them).
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] if the folder cannot be listed; an empty list is the engine's error
  /// ([`IngestError::NoUnits`]), not the adapter's.
  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError>;

  /// The native parse, if the source needs one (defaults to none).
  fn native(&self) -> Option<&dyn Native> {
    None
  }

  /// The lowering's producer, declared with `the_store::producer!`; bump its version when a lowering changes.
  fn lowering(&self) -> Producer;

  /// Parameters of every lowering beyond its inputs.
  ///
  /// It holds the hash of vendored data the lowering reads (a montage table, say), so a corrected table re-lowers
  /// whatever the version says. Defaults to `null`.
  fn lowering_params(&self) -> serde_json::Value {
    serde_json::Value::Null
  }

  /// Lowers one unit into one recording in `dir` with `the_ir::RecordingWriter`.
  ///
  /// # Arguments
  ///
  /// * `input` - The unit and, with a native parse, its native artifact.
  /// * `sources` - Without a native parse, the unit's files opened for one pass; with one, empty.
  /// * `dir` - The empty staging directory the recording is written into.
  /// * `job` - Polled for cancellation and told of progress.
  ///
  /// # Returns
  ///
  /// The entries of the files it hashed or adopted as it wrote them; the store hashes every other file in `dir`.
  ///
  /// # Errors
  ///
  /// Any error of the reader or of the IR writer; [`IngestError::Cancelled`] when `job` says so.
  fn lower(
    &self,
    input: &Lowering<'_>,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError>;

  /// The files `unit` reads, relative to the source folder as [`Adapter::place`] writes them
  /// (`Matlab files/resultsZAB_SR.mat`).
  ///
  /// A build that runs while its files download starts a unit once every file named here is in place. The default,
  /// an empty list, means "every file of the fetch": such a unit waits for the whole fetch, since its parse or its
  /// lowering may read a file it shares with other units.
  fn unit_sources(&self, unit: &Unit) -> Vec<String> {
    let _ = unit;

    Vec::new()
  }
}
