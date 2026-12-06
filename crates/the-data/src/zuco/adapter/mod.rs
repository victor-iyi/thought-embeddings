//! The engine's view of a ZuCo corpus: one implementation of [`Adapter`], [`Native`] and [`Parity`] for every corpus of
//! the results-file family, each a [`Corpus`] value.
//!
//! A unit is one `results<SUBJECT>_<TASK>.mat` file of one of the corpus's tasks ([`Corpus::parse_name`]). The engine
//! takes a unit through three steps:
//!
//! 1. the corpus's own format reader ([`Corpus::read`]) parses it into an L2 artifact;
//! 2. the artifact is digested, for the parity check against `tools/parity`;
//! 3. the artifact is lowered into one THE-IR recording ([`lower_file`]).
//!
//! Only the identity, the tasks and the reader differ between corpora. Outside the engine, [`Corpus::parse_file`]
//! parses one file by path.
//!
//! # Examples
//!
//! ```
//! use the_adapter::Adapter;
//! use the_data::zuco::Task;
//! use the_data::zuco1::ZUCO1;
//!
//! assert_eq!(ZUCO1.id(), "zuco1");
//! assert_eq!(ZUCO1.parse_name("resultsZAB_SR.mat"), Some(("ZAB".to_owned(), Task::Sr)));
//! // Only the results files of the OSF project are downloaded, under `Matlab files/`.
//! assert_eq!(
//!   ZUCO1.place("/task1- SR/Matlab files/resultsZAB_SR.mat").as_deref(),
//!   Some("Matlab files/resultsZAB_SR.mat")
//! );
//! ```

#[cfg(test)]
mod tests;

use std::fs;
use std::io::{Read, Seek};
use std::path::Path;

use serde::{Deserialize, Serialize};
use the_adapter::samples::Precision;
use the_adapter::{Adapter, IngestError, Job, Lowering, Native, Parity, Remote, Source, Unit, parity};
use the_ir::{DatasetCard, DatasetId, Montage};
use the_store::{Artifact, Cancel, FileEntry, Producer, producer};

use super::l2::read_report;
use super::layout::{GROUPS, LAYOUT_VERSION};
use super::{
  DIGEST_SPEC, FileReport, L2File, MATLAB_FILES, SampleCounts, SegmentCounts, Task, Written, digest, lower_file,
  montage, parse_name,
};

/// A results file's bytes, as a format reader takes them: readable and seekable.
///
/// They are also `Send`, because the next sentence is decoded on another thread while the current one is written.
/// Every type with these three traits is `Bytes`.
///
/// # Examples
///
/// ```
/// use the_data::zuco::Bytes;
///
/// fn takes(_: &mut dyn Bytes) {}
///
/// takes(&mut std::io::Cursor::new(vec![0_u8; 4]));
/// ```
pub trait Bytes: Read + Seek + Send {}

impl<T: Read + Seek + Send + ?Sized> Bytes for T {}

/// The order in which a format reader that can choose reads a results file.
///
/// A MAT v7.3 file is HDF5, read by address, so its reader can choose. A MAT v5 file is always read front to back.
/// The artifact written is the same in either order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadOrder {
  /// Front to back. A source that is fingerprinted while it is read needs this, so no byte is read twice.
  FileOrder,
  /// Wherever each value lies. This reads fewer bytes, for a source whose fingerprint is already known.
  ByAddress,
}

/// A corpus's format reader: parses one results file into an L2 artifact.
///
/// The arguments are the file's bytes, the order to read them in, the file's path (which only errors name), the
/// directory to write the artifact into, and the [`Job`]. Once per sentence the reader polls the job and tells it the
/// input consumed.
pub type ReadL2 = fn(&mut dyn Bytes, ReadOrder, &Path, &Path, &Job<'_>) -> Result<Written, IngestError>;

/// The store producer names of a corpus's three stages; each is part of every key it makes, so they never change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Producers {
  /// The native parse into L2 (`the-data/zuco1-l2`), versioned by [`LAYOUT_VERSION`].
  pub l2: &'static str,
  /// The lowering into THE-IR (`the-data/zuco1-lower`), versioned by [`Corpus::adapter_version`].
  pub lower: &'static str,
  /// The digest for the parity check (`the-data/zuco1-digest`), versioned by [`DIGEST_SPEC`].
  pub digest: &'static str,
}

/// One corpus of the ZuCo results-file family: everything that sets it apart, and the adapter the engine runs for it.
///
/// Every field is the corpus's own; the parse, digest, parity check and lowering they drive are shared.
///
/// # Examples
///
/// ```
/// use the_adapter::Adapter;
/// use the_data::{zuco1, zuco2};
///
/// assert_eq!(zuco1::ZUCO1.card().name, "ZuCo 1.0");
/// assert!(zuco2::ZUCO2.native().is_some_and(|native| native.parity().is_some()), "L2 with a parity check");
/// assert_eq!(zuco2::ZUCO2.eeg_rate_hz, zuco1::ZUCO1.eeg_rate_hz);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Corpus {
  /// The dataset id every recording carries (`zuco1`).
  pub dataset: &'static DatasetId,
  /// The adapter's name, as the card and every recording's provenance record it (`the_data::zuco1`).
  pub adapter: &'static str,
  /// The adapter's version: part of every lowering recipe, and recorded in each recording's provenance.
  pub adapter_version: u32,
  /// The corpus's card.
  pub card: fn() -> DatasetCard,
  /// The montage of every EEG matrix.
  pub montage: fn() -> Result<Montage, IngestError>,
  /// The EEG sampling rate, in Hz.
  pub eeg_rate_hz: f64,
  /// Where [`eeg_rate_hz`](Self::eeg_rate_hz) comes from.
  pub eeg_rate_source: &'static str,
  /// The OSF project the results files are published in.
  pub osf_project: &'static str,
  /// The tasks the corpus recorded; results files of any other task are not its units.
  pub tasks: &'static [Task],
  /// What a source folder must hold, as [`Adapter::expected`] says it.
  pub expected: &'static str,
  /// The class of the results files' sample matrices, and so of L2's sample columns.
  pub precision: Precision,
  /// The kind of the corpus's L2 artifacts (`zuco1.l2`).
  pub kind: &'static str,
  /// The store producer names of the parse, the lowering and the digest.
  pub producers: Producers,
  /// The format reader: MAT v5 for ZuCo 1.0, MAT v7.3 for ZuCo 2.0.
  pub read: ReadL2,
}

impl Corpus {
  /// Whether the corpus recorded `task`.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco::Task;
  /// use the_data::{zuco1, zuco2};
  ///
  /// assert!(zuco1::ZUCO1.has(Task::Sr));
  /// assert!(!zuco2::ZUCO2.has(Task::Sr), "ZuCo 2.0 has no sentiment task");
  /// ```
  #[must_use]
  pub fn has(&self, task: Task) -> bool {
    self.tasks.contains(&task)
  }

  /// Parses the results file at `source` into an L2 artifact in `dir`, with the corpus's own format reader. Returns
  /// the file's report.
  ///
  /// This is the short way to parse one file outside the engine: in an example, a test, or a look at a file. `source`
  /// must be in the corpus's format (MAT v5 for ZuCo 1.0, MAT v7.3 for ZuCo 2.0). `dir` is created if missing; open
  /// the artifact with [`L2File::open`].
  ///
  /// The engine itself calls [`read`](Self::read), with a source it fingerprints, a job it can cancel and a store
  /// that keeps the artifact.
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] if `source` cannot be opened, and any error of the corpus's reader: a file that is not in
  /// its format, holds no `sentenceData` or holds another variable besides it.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco::L2File;
  /// use the_data::zuco::testing::{one_sentence, results_file};
  /// use the_data::zuco1::ZUCO1;
  ///
  /// let work = tempfile::tempdir()?;
  /// let source = work.path().join("resultsZAB_NR.mat");
  /// std::fs::write(&source, results_file(&ZUCO1, &one_sentence("Hello there", 2))?)?;
  ///
  /// let report = ZUCO1.parse_file(&source, &work.path().join("l2"))?;
  /// assert_eq!((report.sentences, report.samples.eeg_rows), (1, 2));
  /// assert_eq!(L2File::open(work.path().join("l2"))?.sentences().len(), 1);
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn parse_file(&self, source: &Path, dir: &Path) -> Result<FileReport, IngestError> {
    let mut file = fs::File::open(source).map_err(|error| IngestError::io(source, error))?;
    let cancel = Cancel::new();
    let job = Job::new(&cancel, &|_| {});

    // No fingerprint is taken here, so the reader is free to read by address.
    Ok((self.read)(&mut file, ReadOrder::ByAddress, source, dir, &job)?.report)
  }

  /// The subject and task a results file name stands for when the task is one of the corpus's, else `None`.
  ///
  /// `name` is a bare file name, without its folder, as [`parse_name`] takes it.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco::Task;
  /// use the_data::zuco2::ZUCO2;
  ///
  /// assert_eq!(ZUCO2.parse_name("resultsYTL_NR.mat"), Some(("YTL".to_owned(), Task::Nr)));
  /// assert_eq!(ZUCO2.parse_name("resultsYAC_SR.mat"), None, "ZuCo 2.0 has no sentiment task");
  /// assert_eq!(ZUCO2.parse_name("wordbounds_NR1.mat"), None);
  /// ```
  #[must_use]
  pub fn parse_name(&self, name: &str) -> Option<(String, Task)> {
    parse_name(name).filter(|&(_, task)| self.has(task))
  }
}

impl Adapter for Corpus {
  fn id(&self) -> &'static DatasetId {
    self.dataset
  }

  fn card(&self) -> DatasetCard {
    (self.card)()
  }

  fn remote(&self) -> Option<Remote> {
    Some(Remote::Osf {
      project: self.osf_project,
    })
  }

  // The projects hold each task's `Matlab files`, `Raw data` and `Preprocessed` folders (hundreds of GB); only the
  // results files are read.
  /// Lists only a task folder (not the materials) and its `Matlab files`.
  fn descend(&self, remote_folder: &str) -> bool {
    descend_tasks(remote_folder)
  }

  /// Places a results file of one of the corpus's tasks in a `Matlab files` folder at `Matlab files/<name>`; every
  /// other file is skipped.
  fn place(&self, remote_path: &str) -> Option<String> {
    let mut parts = remote_path.trim_matches('/').rsplit('/');
    let (name, folder) = (parts.next()?, parts.next()?);
    let wanted = folder == MATLAB_FILES && self.parse_name(name).is_some();

    wanted.then(|| format!("{MATLAB_FILES}/{name}"))
  }

  fn expected(&self) -> &'static str {
    self.expected
  }

  /// One unit per results file of one of the corpus's tasks in `root`'s `Matlab files` folder when it has one, else
  /// in `root` itself; any other file or folder is ignored.
  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    let nested = root.join(MATLAB_FILES);

    let (dir, prefix) = if nested.is_dir() {
      (nested, format!("{MATLAB_FILES}/"))
    } else {
      (root.to_path_buf(), String::new())
    };

    let entries = fs::read_dir(&dir).map_err(|source| IngestError::io(&dir, source))?;

    let mut units = Vec::new();

    for entry in entries {
      let entry = entry.map_err(|source| IngestError::io(&dir, source))?;
      let name = entry.file_name().to_string_lossy().into_owned();

      let Some((subject, task)) = self.parse_name(&name) else {
        continue;
      };

      let path = entry.path();
      let meta = fs::metadata(&path).map_err(|source| IngestError::io(&path, source))?;

      if meta.is_file() {
        units.push(Unit {
          files: vec![format!("{prefix}{name}")],
          name,
          subject,
          session: None,
          task: Some(task.name().to_owned()),
          bytes: meta.len(),
        });
      }
    }

    Ok(units)
  }

  fn native(&self) -> Option<&dyn Native> {
    Some(self)
  }

  fn lowering(&self) -> Producer {
    producer!(self.producers.lower, self.adapter_version)
  }

  // The vendored channel table is data, not code: a corrected table must re-lower, whatever the version says.
  fn lowering_params(&self) -> serde_json::Value {
    serde_json::json!({ "montage": montage::table_hash() })
  }

  /// Lowers the unit from its L2 artifact; refuses to lower without one.
  fn lower(
    &self,
    input: &Lowering<'_>,
    _sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let native = input.native.ok_or_else(|| IngestError::Unrecognised {
      path: dir.to_path_buf(),
      reason: format!(
        "{} lowers from its L2 artifact, which the engine did not supply",
        self.dataset
      ),
    })?;

    // Opened with its manifest, so an adopted sample column reuses the hash L2 was published with.
    let l2 = L2File::from_artifact(native)?;
    let (meta, entries) = lower_file(self, &l2, input.unit, dir, job.cancel())?;

    let omissions = meta.provenance.omissions.len();
    tracing::debug!(unit = %input.unit.name, events = ?meta.counts.events, omissions, "lowered");

    Ok(entries)
  }

  /// The unit's one results file: its parse reads nothing else, so it starts once that file is in place.
  fn unit_sources(&self, unit: &Unit) -> Vec<String> {
    unit.files.clone()
  }
}

impl Native for Corpus {
  fn kind(&self) -> &'static str {
    self.kind
  }

  fn producer(&self) -> Producer {
    producer!(self.producers.l2, LAYOUT_VERSION)
  }

  // ZuCo 1.0's recipe predates the precision field: naming `single` there would re-key (and re-parse) all of its L2.
  /// `{"layout": 2}`, and the precision when it is not single (`{"layout": 2, "precision": "double"}`).
  fn params(&self) -> serde_json::Value {
    match self.precision {
      Precision::Single => serde_json::json!({ "layout": LAYOUT_VERSION }),
      Precision::Double => serde_json::json!({ "layout": LAYOUT_VERSION, "precision": self.precision }),
    }
  }

  fn groups(&self) -> &'static [&'static str] {
    &GROUPS
  }

  /// Parses the unit's single results file into L2 with the corpus's reader; refuses a unit of any other number of
  /// files.
  fn parse(
    &self,
    unit: &Unit,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let source = Source::single(sources, unit)?;
    let path = source.path().to_path_buf();

    // In file order only while the source is being fingerprinted: a reader that can choose then reads no byte twice.
    let order = if source.is_hashing() {
      ReadOrder::FileOrder
    } else {
      ReadOrder::ByAddress
    };

    let written = (self.read)(source, order, &path, dir, job)?;
    let report = &written.report;
    tracing::debug!(unit = %unit.name, sentences = report.sentences, words = report.words, "parsed");

    Ok(written.entries)
  }

  /// The artifact's [`Summary`], read from its `report.json`.
  fn summary(&self, artifact: &Artifact) -> Result<serde_json::Value, IngestError> {
    let summary: Summary = read_report(&artifact.dir)?;

    serde_json::to_value(summary).map_err(|source| IngestError::Json {
      path: artifact.dir.clone(),
      source,
    })
  }

  fn parity(&self) -> Option<&dyn Parity> {
    Some(self)
  }

  // A MAT v7.3 file is HDF5, which the reader follows by address; a MAT v5 file is read front to back and hashed in
  // the same pass. The header says which, whatever the corpus: a file of the other format still parses as the
  // reader decides.
  /// Whether the unit's results file is MAT v7.3 (it starts with [`MAGIC`](the_adapter::mat73::MAGIC)); reads that
  /// many bytes of it.
  fn reads_by_address(&self, unit: &Unit, root: &Path) -> Result<bool, IngestError> {
    let Some(file) = unit.files.first() else {
      return Ok(false);
    };

    let path = root.join(file);
    let magic = the_adapter::mat73::MAGIC.as_bytes();
    tracing::trace!(target: the_store::READS, path = %path.display(), "reading a results file's header");

    let mut header = Vec::with_capacity(magic.len());

    fs::File::open(&path)
      .and_then(|opened| opened.take(magic.len() as u64).read_to_end(&mut header))
      .map_err(|error| IngestError::io(&path, error))?;

    Ok(header == magic)
  }
}

impl Parity for Corpus {
  fn producer(&self) -> Producer {
    producer!(self.producers.digest, DIGEST_SPEC)
  }

  /// The digest of the L2 artifact ([`digest`](super::digest())), as `tools/parity` writes it (JSON).
  fn digest(&self, native: &Artifact, cancel: &Cancel) -> Result<Vec<u8>, IngestError> {
    let computed = digest(&L2File::open(&native.dir)?, cancel)?;

    parity::to_json(&computed).map_err(|source| IngestError::Json {
      path: native.dir.clone(),
      source,
    })
  }
}

// The fields carry the names `report.json` gives them, so the summary is read straight from that file: the per-field
// census beside them is skipped, not parsed and dropped.
/// What the source index records of one file's L2: the counts of its [`FileReport`], without the per-field census of
/// `report.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Summary {
  /// Sentences (elements of `sentenceData`).
  pub sentences: u64,
  /// Sentences whose `rawData` is a `105 x T` matrix of the file's precision.
  pub sentences_with_raw: u64,
  /// Words: elements of every `word` struct array.
  pub words: u64,
  /// Values of the whole tree, containers included.
  pub values: u64,
  /// Sample rows.
  pub samples: SampleCounts,
  /// Fixation slots by kind and alignment.
  pub segments: SegmentCounts,
}

/// Whether a ZuCo OSF project's folder `remote_folder` is listed: a task folder (not its materials) and its
/// `Matlab files`, the only folders holding results files.
fn descend_tasks(remote_folder: &str) -> bool {
  let mut parts = remote_folder.trim_matches('/').split('/');

  match (parts.next(), parts.next(), parts.next()) {
    (Some(task), None, None) => task.starts_with("task") && !task.contains("material"),
    (Some(task), Some(MATLAB_FILES), None) => task.starts_with("task"),
    _ => false,
  }
}
