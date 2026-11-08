//! ZuCo 1.0 as the engine sees it: its files, its OSF project, its native L2 parse, its parity against `tools/parity`
//! and its lowering into THE-IR.
//!
//! [`Zuco1`] implements the engine's [`Adapter`], [`Native`] and [`Parity`] traits: a unit is one
//! `results<SUBJECT>_<TASK>.mat` file ([`parse_name`]), parsed by [`write_l2`] into an L2 artifact, digested for the
//! parity check, and lowered into one THE-IR recording.
//!
//! # Examples
//!
//! ```
//! use the_adapter::Adapter;
//! use the_data::zuco1::{Task, Zuco1, parse_name};
//!
//! assert_eq!(Zuco1.id(), "zuco1");
//! assert_eq!(parse_name("resultsZAB_SR.mat"), Some(("ZAB".to_owned(), Task::Sr)));
//! // Only the results files of the OSF project are downloaded, under `Matlab files/`.
//! assert_eq!(
//!   Zuco1.place("/task1- SR/Matlab files/resultsZAB_SR.mat").as_deref(),
//!   Some("Matlab files/resultsZAB_SR.mat")
//! );
//! ```

use std::fs;
use std::io::{Read, Seek};
use std::path::Path;

use serde::{Deserialize, Serialize};
use the_adapter::mat::MatFile;
use the_adapter::{Adapter, Compared, IngestError, Job, Lowering, Native, Parity, Remote, Source, Unit};
use the_ir::DatasetCard;
use the_store::{Artifact, Cancel, FileEntry, Producer, producer};

use super::digest::{self, Digest};
use super::layout::{GROUPS, LAYOUT_VERSION, Precision, VARIABLE};
use super::lower::{self, ADAPTER_VERSION, DATASET};
use super::{L2File, L2Writer, SampleCounts, SegmentCounts, montage};

/// The id of the OSF project ZuCo 1.0 is published in (<https://osf.io/q3zws/>).
pub const OSF_PROJECT: &str = "q3zws";

/// The folder of a source folder that holds the results files (as the OSF project and its zips lay them out).
pub const MATLAB_FILES: &str = "Matlab files";

// Bump whenever the digest of the same L2 changes (2: a zero-byte `[]` digests as `1 x 0`, as scipy loads it).
/// Version of the digest specification ([`digest`](super::digest())); part of every parity recipe.
pub const DIGEST_SPEC: u32 = 2;

/// A reading task of ZuCo 1.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Task {
  /// Normal reading of movie reviews, rated for sentiment.
  #[serde(rename = "SR")]
  Sr,
  /// Normal reading of Wikipedia sentences.
  #[serde(rename = "NR")]
  Nr,
  /// Task-specific reading: searching Wikipedia sentences for a relation.
  #[serde(rename = "TSR")]
  Tsr,
}

impl Task {
  /// Every task, in ZuCo's own order (task 1, 2, 3).
  pub const ALL: [Self; 3] = [Self::Sr, Self::Nr, Self::Tsr];

  /// The task's name as it appears in file names (`SR`, `NR`, `TSR`), and as recordings carry it.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco1::Task;
  ///
  /// assert_eq!(Task::Tsr.name(), "TSR");
  /// ```
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Sr => "SR",
      Self::Nr => "NR",
      Self::Tsr => "TSR",
    }
  }
}

/// The subject and task a results file name stands for, or `None` for any other name.
///
/// A results file is named `results<SUBJECT>_<TASK>.mat`, where the subject is one or more ASCII letters or digits
/// and the task one of [`Task::name`]'s, matched exactly (case included).
///
/// # Arguments
///
/// * `name` - a file name, without its folder.
///
/// # Examples
///
/// ```
/// use the_data::zuco1::{Task, parse_name};
///
/// assert_eq!(parse_name("resultsZJS_TSR.mat"), Some(("ZJS".to_owned(), Task::Tsr)));
/// assert_eq!(parse_name("resultsZJS_tsr.mat"), None);
/// assert_eq!(parse_name("Matlab files/resultsZJS_NR.mat"), None, "a bare name, not a path");
/// ```
#[must_use]
pub fn parse_name(name: &str) -> Option<(String, Task)> {
  let stem = name.strip_prefix("results")?.strip_suffix(".mat")?;
  let (subject, task) = stem.split_once('_')?;
  let task = Task::ALL.into_iter().find(|t| t.name() == task)?;
  let valid = !subject.is_empty() && subject.chars().all(|c| c.is_ascii_alphanumeric());

  valid.then(|| (subject.to_owned(), task))
}

/// What the source index records of one file's L2: the counts of its [`FileReport`](super::FileReport), without the
/// per-field census of `report.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Summary {
  /// Sentences (elements of `sentenceData`).
  pub sentences: u64,
  /// Sentences with a `105 x T` single `rawData`.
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

/// The ZuCo 1.0 adapter: what the engine runs to fetch, parse, check and lower ZuCo 1.0.
///
/// A unit is one results file. Its native form is L2 (kind `zuco1.l2`, [`write_l2`]); its parity check digests L2
/// ([`digest`](super::digest())) and compares the digest with `tools/parity`'s; its lowering is
/// [`lower_file`](super::lower_file).
///
/// # Examples
///
/// ```
/// use the_adapter::Adapter;
/// use the_data::zuco1::Zuco1;
///
/// assert_eq!(Zuco1.card().name, "ZuCo 1.0");
/// assert!(Zuco1.native().is_some_and(|native| native.parity().is_some()), "L2 with a parity check");
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct Zuco1;

impl Adapter for Zuco1 {
  fn id(&self) -> &'static str {
    DATASET
  }

  fn card(&self) -> DatasetCard {
    lower::card()
  }

  fn remote(&self) -> Option<Remote> {
    Some(Remote::Osf { project: OSF_PROJECT })
  }

  // The project holds the three tasks' `Matlab files`, `Raw data` and `Preprocessed` folders (hundreds of GB); only
  // the results files are read.
  /// Lists only a task folder (not its materials) and its `Matlab files`.
  fn descend(&self, remote_folder: &str) -> bool {
    descend_tasks(remote_folder)
  }

  /// Places a results file of a `Matlab files` folder at `Matlab files/<name>`; every other file is skipped.
  fn place(&self, remote_path: &str) -> Option<String> {
    place_results(remote_path, |_| true)
  }

  fn expected(&self) -> &'static str {
    "results<SUBJECT>_<TASK>.mat, in the folder or its `Matlab files`"
  }

  /// One unit per results file in `root`'s `Matlab files` folder when it has one, else in `root` itself; any other
  /// file or folder is ignored.
  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    discover_results(root, |_| true)
  }

  fn native(&self) -> Option<&dyn Native> {
    Some(self)
  }

  fn lowering(&self) -> Producer {
    producer!("the-data/zuco1-lower", ADAPTER_VERSION)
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
      reason: "ZuCo lowers from its L2 artifact, which the engine did not supply".to_owned(),
    })?;
    let (meta, entries) = lower::lower_file(
      &L2File::open(&native.dir)?,
      input.unit,
      &native.manifest.files,
      dir,
      job.cancel(),
    )?;
    tracing::debug!(unit = %input.unit.name, events = ?meta.counts.events, omissions = meta.provenance.omissions.len(), "lowered");

    Ok(entries)
  }
}

impl Native for Zuco1 {
  fn kind(&self) -> &'static str {
    "zuco1.l2"
  }

  fn producer(&self) -> Producer {
    producer!("the-data/zuco1-l2", LAYOUT_VERSION)
  }

  fn params(&self) -> serde_json::Value {
    serde_json::json!({ "layout": LAYOUT_VERSION })
  }

  fn groups(&self) -> &'static [&'static str] {
    &GROUPS
  }

  /// Parses the unit's single results file into L2; refuses a unit of any other number of files.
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
          "{} has {} files; a ZuCo unit is one results file",
          unit.name,
          sources.len()
        ),
      });
    };
    let path = source.path().to_path_buf();
    let (entries, report) = write_l2(source, &path, dir, job.cancel(), &mut |bytes| job.progress(bytes))?;
    tracing::debug!(unit = %unit.name, sentences = report.sentences, words = report.words, "parsed");

    Ok(entries)
  }

  /// The artifact's [`Summary`], read from its `report.json`.
  fn summary(&self, artifact: &Artifact) -> Result<serde_json::Value, IngestError> {
    summary(artifact)
  }

  fn parity(&self) -> Option<&dyn Parity> {
    Some(self)
  }
}

impl Parity for Zuco1 {
  fn producer(&self) -> Producer {
    producer!("the-data/zuco1-digest", DIGEST_SPEC)
  }

  fn digest(&self, native: &Artifact, cancel: &Cancel) -> Result<Vec<u8>, IngestError> {
    digest_json(native, cancel)
  }

  /// Compares two digest JSON documents pattern by pattern; the report is the [`Parity`](super::Parity) as JSON.
  fn compare(&self, ours: &[u8], theirs: &[u8]) -> Result<Compared, IngestError> {
    compare_json(ours, theirs)
  }
}

/// Whether a ZuCo OSF project's folder `remote_folder` is listed: a task folder (not its materials) and its
/// `Matlab files`, the only folders holding results files.
pub(crate) fn descend_tasks(remote_folder: &str) -> bool {
  let mut parts = remote_folder.trim_matches('/').split('/');
  match (parts.next(), parts.next(), parts.next()) {
    (Some(task), None, None) => task.starts_with("task") && !task.contains("material"),
    (Some(task), Some(MATLAB_FILES), None) => task.starts_with("task"),
    _ => false,
  }
}

/// Where a ZuCo OSF project's file `remote_path` goes: a results file of a `Matlab files` folder whose task `accept`
/// takes, at `Matlab files/<name>`; `None` for every other file.
pub(crate) fn place_results(remote_path: &str, accept: fn(Task) -> bool) -> Option<String> {
  let mut parts = remote_path.trim_matches('/').rsplit('/');
  let (name, folder) = (parts.next()?, parts.next()?);
  let wanted = folder == MATLAB_FILES && parse_name(name).is_some_and(|(_, task)| accept(task));

  wanted.then(|| format!("{MATLAB_FILES}/{name}"))
}

/// One unit per results file (of a task `accept` takes) in `root`'s `Matlab files` folder when it has one, else in
/// `root` itself; any other file or folder is ignored.
pub(crate) fn discover_results(root: &Path, accept: fn(Task) -> bool) -> Result<Vec<Unit>, IngestError> {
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
    let Some((subject, task)) = parse_name(&name).filter(|&(_, task)| accept(task)) else {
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

/// A ZuCo L2 artifact's [`Summary`], read from its `report.json`, as JSON.
pub(crate) fn summary(artifact: &Artifact) -> Result<serde_json::Value, IngestError> {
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

/// The digest of a ZuCo L2 artifact, as `tools/parity` writes it (JSON).
pub(crate) fn digest_json(native: &Artifact, cancel: &Cancel) -> Result<Vec<u8>, IngestError> {
  let computed = digest::digest(&L2File::open(&native.dir)?, cancel)?;

  digest::to_json(&computed).map_err(|source| IngestError::Json {
    path: native.dir.clone(),
    source,
  })
}

/// Compares our digest JSON with the reference's, pattern by pattern; the report is the [`Parity`](super::Parity)
/// as JSON.
pub(crate) fn compare_json(ours: &[u8], theirs: &[u8]) -> Result<Compared, IngestError> {
  let parse = |bytes: &[u8], what: &str| {
    serde_json::from_slice::<Digest>(bytes).map_err(|source| IngestError::Json {
      path: what.into(),
      source,
    })
  };
  let parity = digest::compare(&parse(ours, "our digest")?, &parse(theirs, "the reference digest")?);
  let mut report = serde_json::to_vec_pretty(&parity).map_err(|source| IngestError::Json {
    path: "parity".into(),
    source,
  })?;
  report.push(b'\n');

  Ok(Compared {
    pass: parity.pass,
    matched: parity.matched,
    mismatched: parity.mismatched,
    report,
  })
}

/// Parses one results file `source` (at `path`, for errors), read once front to back, into an L2 artifact in `dir`;
/// returns the streamed files' entries and the report.
///
/// `cancel` is polled and `progress` told the input consumed once per sentence. A file holding any variable besides
/// `sentenceData` is refused, since L2 would not keep it.
///
/// # Arguments
///
/// * `source` - the results file's bytes, read front to back once (seeking only within the MAT container).
/// * `path` - where `source` came from, named by errors only; nothing is read from it.
/// * `dir` - the directory to write the artifact into (a store producer's staging directory); created if missing.
/// * `cancel` - polled once per sentence; the parse stops with [`IngestError::Cancelled`] once it fires.
/// * `progress` - called once per sentence with the input bytes consumed so far.
///
/// # Returns
///
/// The manifest entries of the files written while streaming (hashed as they were written; the store hashes the
/// rest) and the file's [`FileReport`](super::FileReport), as `report.json` holds it.
///
/// # Errors
///
/// [`IngestError::Mat`] if the file cannot be read, [`IngestError::Unrecognised`] if it holds no `sentenceData` or
/// another variable besides it, [`IngestError::Cancelled`] if `cancel` fires, and any error of [`L2Writer`].
pub fn write_l2(
  source: impl Read + Seek,
  path: &Path,
  dir: &Path,
  cancel: &Cancel,
  progress: &mut dyn FnMut(u64),
) -> Result<(Vec<FileEntry>, super::FileReport), IngestError> {
  let path = path.to_path_buf();
  let mut file = MatFile::buffered(source)?;
  let others: Vec<String> = file
    .list()?
    .into_iter()
    .map(|header| header.name)
    .filter(|name| name != VARIABLE)
    .collect();
  if !others.is_empty() {
    return Err(IngestError::Unrecognised {
      path,
      reason: format!("holds variables besides {VARIABLE:?} that L2 would not keep: {others:?}"),
    });
  }

  let Some(variable) = file.find(VARIABLE)? else {
    return Err(IngestError::Unrecognised {
      path,
      reason: format!("no variable {VARIABLE:?}"),
    });
  };
  let dims = variable.header().dims.clone();
  let mut reader = variable.into_struct_array()?;
  let mut writer = L2Writer::create(dir, VARIABLE, &dims, reader.fields(), Precision::Single)?;
  while let Some(element) = reader.next_element()? {
    if cancel.is_cancelled() {
      return Err(IngestError::Cancelled);
    }
    writer.push(element)?;
    progress(reader.position().input);
  }
  tracing::debug!(path = %path.display(), inflate_s = reader.inflate_time().as_secs_f64(), "inflated");

  writer.finish()
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn only_results_files_name_a_subject_and_task() {
    assert_eq!(parse_name("resultsZAB_SR.mat"), Some(("ZAB".to_owned(), Task::Sr)));
    assert_eq!(parse_name("resultsZJS_TSR.mat"), Some(("ZJS".to_owned(), Task::Tsr)));
    assert_eq!(parse_name("resultsZAB_XX.mat"), None);
    assert_eq!(parse_name("results_NR.mat"), None);
    assert_eq!(parse_name("resultsZAB_NR.mat.tmp"), None);
    assert_eq!(parse_name(".DS_Store"), None);
  }

  #[test]
  fn only_the_results_files_of_the_osf_project_are_listed_and_placed() {
    let adapter = Zuco1;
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
  fn every_task_name_parses_back_to_its_task() {
    for task in Task::ALL {
      let name = format!("resultsZAB_{}.mat", task.name());
      assert_eq!(parse_name(&name), Some(("ZAB".to_owned(), task)));
      let json = serde_json::to_string(&task).unwrap_or_default();
      assert_eq!(json, format!("\"{}\"", task.name()), "serde uses the file-name form");
    }
    assert_eq!(
      parse_name("resultsZ-B_NR.mat"),
      None,
      "the subject is ASCII letters and digits only"
    );
    assert_eq!(parse_name("resultsZAB_.mat"), None);
  }
}
