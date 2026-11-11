//! The engine's view of a ZuCo corpus: one implementation of [`Adapter`], [`Native`] and [`Parity`] for every corpus of
//! the results-file family, each a [`Corpus`] value.
//!
//! A unit is one `results<SUBJECT>_<TASK>.mat` file of one of the corpus's tasks ([`Corpus::parse_name`]), parsed by
//! the corpus's own format reader ([`Corpus::read`]) into an L2 artifact, digested for the parity check against
//! `tools/parity`, and lowered into one THE-IR recording ([`lower_file`]). Only the identity, the
//! tasks and the reader differ between corpora.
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

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use the_adapter::samples::Precision;
use the_adapter::{Adapter, Compared, IngestError, Job, Lowering, Native, Parity, Remote, Source, Unit, parity};
use the_ir::{DatasetCard, Montage};
use the_store::{Artifact, Cancel, FileEntry, Producer, producer};

use super::layout::{GROUPS, LAYOUT_VERSION};
use super::{
  DIGEST_SPEC, FileReport, L2File, MATLAB_FILES, SampleCounts, SegmentCounts, Task, digest, lower_file, montage,
  parse_name,
};

/// A corpus's format reader: parses the unit's one results file `source` into an L2 artifact in `dir` (a store
/// producer's staging directory), polling `cancel` and telling `progress` the input consumed once per sentence;
/// returns the streamed files' entries and the [`FileReport`].
pub type ReadL2 =
  fn(&mut Source, &Path, &Cancel, &mut dyn FnMut(u64)) -> Result<(Vec<FileEntry>, FileReport), IngestError>;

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
  pub dataset: &'static str,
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
  #[must_use]
  pub fn has(&self, task: Task) -> bool {
    self.tasks.contains(&task)
  }

  /// The subject and task a results file name stands for when the task is one of the corpus's, else `None`.
  ///
  /// # Arguments
  ///
  /// * `name` - a file name, without its folder.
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
  fn id(&self) -> &'static str {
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

    let (meta, entries) = lower_file(
      self,
      &L2File::open(&native.dir)?,
      input.unit,
      &native.manifest.files,
      dir,
      job.cancel(),
    )?;

    let omissions = meta.provenance.omissions.len();
    tracing::debug!(unit = %input.unit.name, events = ?meta.counts.events, omissions, "lowered");

    Ok(entries)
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
    let [source] = sources else {
      return Err(IngestError::Unrecognised {
        path: dir.to_path_buf(),
        reason: format!(
          "{} has {} files; a {} unit is one results file",
          unit.name,
          sources.len(),
          self.dataset
        ),
      });
    };

    let (entries, report) = (self.read)(source, dir, job.cancel(), &mut |bytes| job.progress(bytes))?;
    tracing::debug!(unit = %unit.name, sentences = report.sentences, words = report.words, "parsed");

    Ok(entries)
  }

  /// The artifact's [`Summary`], read from its `report.json`.
  fn summary(&self, artifact: &Artifact) -> Result<serde_json::Value, IngestError> {
    let report = L2File::report(&artifact.dir)?;

    let summary = Summary {
      sentences: report.sentences,
      sentences_with_raw: report.sentences_with_raw,
      words: report.words,
      values: report.values,
      samples: report.samples,
      segments: report.segments,
    };

    serde_json::to_value(summary).map_err(|source| IngestError::Json {
      path: artifact.dir.clone(),
      source,
    })
  }

  fn parity(&self) -> Option<&dyn Parity> {
    Some(self)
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

  /// Compares two digest JSON documents pattern by pattern; the report is the [`parity::ParityReport`] as JSON.
  fn compare(&self, ours: &[u8], theirs: &[u8]) -> Result<Compared, IngestError> {
    parity::compare_json(ours, theirs)
  }
}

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

#[cfg(test)]
mod tests {
  use super::*;
  use crate::{zuco1::ZUCO1, zuco2::ZUCO2};

  #[test]
  fn only_the_results_files_of_the_osf_project_are_listed_and_placed() {
    let adapter = ZUCO1;
    assert!(adapter.descend("/task1- SR/"));
    assert!(adapter.descend("/task2 - NR/Matlab files/"));
    assert!(!adapter.descend("/task1- SR/Raw data/"));
    assert!(!adapter.descend("/task_materials/"));
    assert!(!adapter.descend("/scripts/"));

    assert_eq!(
      adapter.place("/task1- SR/Matlab files/resultsZDN_SR.mat").as_deref(),
      Some("Matlab files/resultsZDN_SR.mat")
    );

    assert_eq!(adapter.place("/task1- SR/Matlab files/notes.txt"), None);
    assert_eq!(adapter.place("/task1- SR/Preprocessed/resultsZDN_SR.mat"), None);
    assert_eq!(adapter.place("resultsZDN_SR.mat"), None, "a file outside any folder");
    assert_eq!(adapter.remote(), Some(Remote::Osf { project: "q3zws" }));
    assert!(adapter.expected().contains("Matlab files"));
  }

  #[test]
  fn only_nr_and_tsr_results_files_of_the_zuco2_project_are_listed_and_placed() {
    let adapter = ZUCO2;
    assert!(adapter.descend("/task1 - NR/"));
    assert!(adapter.descend("/task2 - TSR/Matlab files/"));
    assert!(!adapter.descend("/task1 - NR/Preprocessed/"));
    assert!(!adapter.descend("/task_materials/"));
    assert!(!adapter.descend("/answers/"));

    assert_eq!(
      adapter.place("/task1 - NR/Matlab files/resultsYHS_NR.mat").as_deref(),
      Some("Matlab files/resultsYHS_NR.mat")
    );

    assert_eq!(adapter.place("/task1 - NR/Matlab files/resultsYHS_SR.mat"), None);
    assert_eq!(adapter.place("/task1 - NR/Preprocessed/wordbounds_NR1.mat"), None);
    assert_eq!(adapter.remote(), Some(Remote::Osf { project: "2urht" }));
  }

  // Every string below is part of a store key or written into a recording: changing one re-keys or re-lowers every
  // artifact of that corpus, so it must be a deliberate edit of this test, never a side effect of a refactor.
  #[test]
  fn the_producer_names_versions_and_params_of_both_corpora_are_the_ones_their_artifacts_are_keyed_by() {
    let keyed = |corpus: &Corpus| {
      let native = corpus
        .native()
        .map(|native| (native.kind(), native.producer(), native.params().to_string()));

      let digest = corpus.native().and_then(Native::parity).map(Parity::producer);

      (corpus.lowering(), native, digest, corpus.lowering_params().to_string())
    };

    let name_version = |producer: &Producer| (producer.name.clone(), producer.version.clone());
    let montage = r#"{"montage":"997096790fb67bae1a37f8f65e6d8100513b45cb072e007d83e2da787c740850"}"#;

    for (corpus, id, adapter, version, params) in [
      (&ZUCO1, "zuco1", "the_data::zuco1", "5", r#"{"layout":2}"#),
      (
        &ZUCO2,
        "zuco2",
        "the_data::zuco2",
        "5",
        r#"{"layout":2,"precision":"double"}"#,
      ),
    ] {
      let (lowering, native, digest, lowering_params) = keyed(corpus);
      let (kind, l2, native_params) = native.unwrap_or_else(|| panic!("{id} has a native parse"));
      let digest = digest.unwrap_or_else(|| panic!("{id} has a parity check"));

      assert_eq!(
        name_version(&lowering),
        (format!("the-data/{id}-lower"), version.to_owned())
      );

      assert_eq!(name_version(&l2), (format!("the-data/{id}-l2"), "2".to_owned()));
      assert_eq!(name_version(&digest), (format!("the-data/{id}-digest"), "2".to_owned()));
      assert_eq!((kind, native_params.as_str()), (format!("{id}.l2").as_str(), params));
      assert_eq!(lowering_params, montage, "the vendored table's hash");
      assert_eq!((corpus.adapter, corpus.card().adapter.as_str()), (adapter, adapter));
      assert_eq!(corpus.card().adapter_version.to_string(), version);
    }
  }
}
