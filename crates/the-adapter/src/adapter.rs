//! What a dataset adapter supplies to the engine.
//!
//! An adapter gives its card, where its source is, how to split the source into [`Unit`]s, how to parse a unit
//! natively ([`Native`], optional) and how to lower a unit into one THE-IR recording ([`Adapter::lower`]).
//!
//! The engine (`the_ingest::engine`) does everything else, the same way for every dataset: it fetches, reads each
//! source byte once (hashing it in the same pass), caches every stage in the store, runs units on every core, checks
//! parity and indexes the recordings. An adapter never touches the store, threads or pins.
//!
//! # Examples
//!
//! The smallest adapter: one unit per `.txt` file, no native parse, a lowering that writes nothing.
//!
//! ```
//! use std::path::Path;
//!
//! use the_adapter::{Adapter, IngestError, Job, Lowering, Source, Unit};
//! use the_ir::{Access, DatasetCard, Modality, Paradigm};
//! use the_store::{FileEntry, Producer, producer};
//!
//! struct Notes;
//!
//! impl Adapter for Notes {
//!   fn id(&self) -> &'static str {
//!     "notes"
//!   }
//!
//!   fn card(&self) -> DatasetCard {
//!     DatasetCard {
//!       id: "notes".into(),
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
//!         let bytes = path.metadata().map_err(|e| IngestError::io(&path, e))?.len();
//!         let files = vec![name.clone()];
//!         units.push(Unit { name, subject: "S1".into(), session: None, task: None, files, bytes });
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

use std::path::Path;

use the_ir::DatasetCard;
use the_store::{Artifact, Cancel, FileEntry, Producer};

use crate::error::IngestError;
use crate::source::Source;

/// One unit of a dataset's source: the files one recording is lowered from (one session of one subject, typically).
///
/// The engine parses and lowers units independently and in parallel, largest first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unit {
  /// Its name, unique within the dataset and stable across machines (a file name, say): it identifies the
  /// recording, so two units with equal bytes are still two recordings.
  pub name: String,
  /// The subject, as the dataset codes it (`ZAB`, `sub-01`).
  pub subject: String,
  /// The session, if the dataset has more than one per subject.
  pub session: Option<String>,
  /// The task, if the dataset has more than one.
  pub task: Option<String>,
  /// Its source files, relative to the source folder, in the order the adapter reads them; the engine opens them
  /// as [`Source`]s in this order.
  pub files: Vec<String>,
  /// Their total size in bytes: the engine starts the largest units first, so the longest one does not run last.
  pub bytes: u64,
}

/// Where a dataset's source can be downloaded from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Remote {
  /// An OSF project's storage: every file the adapter's [`Adapter::place`] maps to a local path.
  Osf {
    /// The project's id (`q3zws` for `https://osf.io/q3zws/`).
    project: &'static str,
  },
  /// Files at fixed URLs, downloaded as listed.
  Files(Vec<RemoteFile>),
}

/// One file to download, for [`Remote::Files`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteFile {
  /// Where it goes, relative to the source folder.
  pub path: String,
  /// Where it comes from (an `https` URL).
  pub url: String,
  /// Its size in bytes, if published: shown as progress and checked against what arrives.
  pub bytes: Option<u64>,
  /// Its SHA-256 in lowercase hex, if published: a download that does not match it is refused with
  /// [`IngestError::Checksum`].
  pub sha256: Option<String>,
}

/// What a unit's work may report while it runs: the run's cancellation flag and a progress callback.
///
/// The engine hands one to every [`Native::parse`] and [`Adapter::lower`] call.
///
/// # Examples
///
/// ```
/// use std::sync::atomic::{AtomicU64, Ordering};
///
/// use the_adapter::{IngestError, Job};
/// use the_store::Cancel;
///
/// let cancel = Cancel::new();
/// let consumed = AtomicU64::new(0);
/// let progress = |bytes| consumed.store(bytes, Ordering::Relaxed);
/// let job = Job::new(&cancel, &progress);
///
/// job.progress(4096);
/// assert_eq!(consumed.load(Ordering::Relaxed), 4096);
/// assert!(job.check().is_ok());
///
/// cancel.cancel();
/// assert!(matches!(job.check(), Err(IngestError::Cancelled)));
/// ```
pub struct Job<'a> {
  /// The run's cancellation flag, shared by every unit of the run.
  cancel: &'a Cancel,
  /// Receives the bytes of the unit's source consumed so far (a running total, not an increment); shared, since the
  /// store runs a producer on a thread of its own.
  progress: &'a (dyn Fn(u64) + Sync),
}

impl<'a> Job<'a> {
  /// A job polling `cancel` and reporting to `progress`: what the engine hands each unit.
  ///
  /// # Arguments
  ///
  /// * `cancel` - The run's cancellation flag; [`Job::check`] fails once any clone of it is cancelled.
  /// * `progress` - Called by [`Job::progress`] with the running total of source bytes consumed.
  #[must_use]
  pub fn new(cancel: &'a Cancel, progress: &'a (dyn Fn(u64) + Sync)) -> Self {
    Self { cancel, progress }
  }

  /// Fails with [`IngestError::Cancelled`] once the run is cancelled; call it at least once per second of work.
  ///
  /// # Errors
  ///
  /// [`IngestError::Cancelled`] if the run was cancelled.
  pub fn check(&self) -> Result<(), IngestError> {
    if self.cancel.is_cancelled() {
      return Err(IngestError::Cancelled);
    }

    Ok(())
  }

  /// The run's cancellation flag, for code that polls it itself (a reader taking a [`Cancel`], say).
  #[must_use]
  pub fn cancel(&self) -> &Cancel {
    self.cancel
  }

  /// Reports that `bytes` of the unit's source have been consumed so far.
  ///
  /// # Arguments
  ///
  /// * `bytes` - The running total of source bytes consumed, from 0 to the unit's [`Unit::bytes`].
  pub fn progress(&self, bytes: u64) {
    (self.progress)(bytes);
  }
}

/// A lossless parse of a source format nothing else reads well (MAT v5, say), cached per unit by its source's bytes.
///
/// Optional: a dataset whose source is already easy to read lowers straight from it.
pub trait Native: Sync {
  /// The artifact kind, `<dataset>.<name>` (`alice-eeg.bdf`).
  fn kind(&self) -> &'static str;

  /// The producer, declared with `the_store::producer!` in the adapter's crate; bump its version when the same source
  /// would parse differently.
  fn producer(&self) -> Producer;

  /// Parameters of the parse beyond the source's bytes (a layout version, say); part of the artifact's recipe.
  ///
  /// Defaults to `null`: the source's bytes and the producer are the whole recipe.
  fn params(&self) -> serde_json::Value {
    serde_json::Value::Null
  }

  /// The artifact's column groups (directory prefixes such as `fields/`).
  ///
  /// The lowering takes their group hashes as inputs, so a change that leaves the groups it reads unchanged does not
  /// re-lower. Defaults to empty: the whole artifact is the input.
  fn groups(&self) -> &'static [&'static str] {
    &[]
  }

  /// Parses one unit's sources into `dir`, reading each source front to back once.
  ///
  /// # Arguments
  ///
  /// * `unit` - The unit being parsed.
  /// * `sources` - The unit's [`Unit::files`], opened in that order; reading them is what fingerprints them.
  /// * `dir` - The empty staging directory the artifact's files are written into.
  /// * `job` - Polled for cancellation and told of progress.
  ///
  /// # Returns
  ///
  /// The entries of the files it hashed as it wrote them; the store hashes every other file in `dir`.
  ///
  /// # Errors
  ///
  /// Any error of the source format or the writer; [`IngestError::Cancelled`] when `job` says so.
  fn parse(
    &self,
    unit: &Unit,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError>;

  /// What the index records of a parsed unit (counts a reader wants without opening the artifact).
  ///
  /// Defaults to `null`.
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] or [`IngestError::Json`] if the artifact's summary cannot be read.
  fn summary(&self, artifact: &Artifact) -> Result<serde_json::Value, IngestError> {
    let _ = artifact;

    Ok(serde_json::Value::Null)
  }

  /// The check of this parse against an independent reader of the same source, if one exists (defaults to none).
  fn parity(&self) -> Option<&dyn Parity> {
    None
  }
}

/// The comparison of a native parse with an independent reader's digest of the same source file.
pub trait Parity: Sync {
  /// The producer of the digest, declared with `the_store::producer!`; bump its version when the digest changes.
  fn producer(&self) -> Producer;

  /// The digest of a native artifact, as JSON in the independent reader's format.
  ///
  /// # Arguments
  ///
  /// * `native` - The unit's native artifact.
  /// * `cancel` - Polled while the digest is computed.
  ///
  /// # Errors
  ///
  /// Any error reading the artifact; [`IngestError::Cancelled`] if `cancel` fires.
  fn digest(&self, native: &Artifact, cancel: &Cancel) -> Result<Vec<u8>, IngestError>;

  /// Compares our digest with the reference's, both JSON.
  ///
  /// # Arguments
  ///
  /// * `ours` - The output of [`Parity::digest`].
  /// * `theirs` - The independent reader's digest of the same source file.
  ///
  /// # Errors
  ///
  /// [`IngestError::Json`] if either does not parse.
  fn compare(&self, ours: &[u8], theirs: &[u8]) -> Result<Compared, IngestError>;
}

/// The outcome of [`Parity::compare`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Compared {
  /// Whether every pattern matched.
  pub pass: bool,
  /// Patterns that matched.
  pub matched: u64,
  /// Patterns that did not.
  pub mismatched: u64,
  /// The full comparison, as JSON, kept as the parity artifact.
  pub report: Vec<u8>,
}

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
  fn id(&self) -> &'static str;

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

  /// Whether to list a folder of the remote listing; listing only the folders that hold wanted files keeps a large
  /// project's listing to a few requests. The default lists every folder.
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

  /// Parameters of every lowering beyond its inputs: the hash of vendored data it reads (a montage table, say), so a
  /// corrected table re-lowers whatever the version says. Defaults to `null`.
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
}
