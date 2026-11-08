//! ZuCo 2.0 as the engine sees it: its files, its OSF project, its native L2 parse, its parity against `tools/parity`
//! and its lowering into THE-IR.
//!
//! A unit is one `results<SUBJECT>_<TASK>.mat` file of task NR or TSR ([`parse_name`]); everything after the MAT v7.3
//! read is ZuCo 1.0's code.
//!
//! # Examples
//!
//! ```
//! use the_adapter::Adapter;
//! use the_data::zuco1::Task;
//! use the_data::zuco2::{Zuco2, parse_name};
//!
//! assert_eq!(Zuco2.id(), "zuco2");
//! assert_eq!(parse_name("resultsYAC_TSR.mat"), Some(("YAC".to_owned(), Task::Tsr)));
//! assert_eq!(parse_name("resultsYAC_SR.mat"), None, "ZuCo 2.0 has no sentiment task");
//! assert_eq!(
//!   Zuco2.place("/task2 - TSR/Matlab files/resultsYAC_TSR.mat").as_deref(),
//!   Some("Matlab files/resultsYAC_TSR.mat")
//! );
//! ```

use std::io::{Read, Seek};
use std::path::Path;

use the_adapter::mat73::Mat73File;
use the_adapter::{Adapter, Compared, IngestError, Job, Lowering, Native, Parity, Remote, Source, Unit};
use the_ir::DatasetCard;
use the_store::{Artifact, Cancel, FileEntry, Producer, producer};

use super::{ADAPTER_VERSION, DATASET, ZUCO2};
use crate::zuco1::adapter::{DIGEST_SPEC, compare_json, descend_tasks, digest_json, discover_results, place_results};
use crate::zuco1::layout::{GROUPS, LAYOUT_VERSION, Precision, VARIABLE};
use crate::zuco1::{FileReport, L2File, L2Writer, Task, lower, montage};

/// The id of the OSF project ZuCo 2.0 is published in (<https://osf.io/2urht/>).
pub const OSF_PROJECT: &str = "2urht";

/// Whether `task` is one of ZuCo 2.0's (NR, TSR).
fn zuco2_task(task: Task) -> bool {
  matches!(task, Task::Nr | Task::Tsr)
}

/// The subject and task a ZuCo 2.0 results file name stands for, or `None` for any other name: ZuCo 1.0's
/// [`parse_name`](crate::zuco1::parse_name) limited to tasks NR and TSR.
///
/// # Examples
///
/// ```
/// use the_data::zuco1::Task;
/// use the_data::zuco2::parse_name;
///
/// assert_eq!(parse_name("resultsYTL_NR.mat"), Some(("YTL".to_owned(), Task::Nr)));
/// assert_eq!(parse_name("wordbounds_NR1.mat"), None);
/// ```
#[must_use]
pub fn parse_name(name: &str) -> Option<(String, Task)> {
  crate::zuco1::parse_name(name).filter(|&(_, task)| zuco2_task(task))
}

/// The ZuCo 2.0 adapter: what the engine runs to fetch, parse, check and lower ZuCo 2.0.
///
/// A unit is one results file. Its native form is ZuCo 1.0's L2 with double sample columns (kind `zuco2.l2`,
/// [`write_l2`]); its parity check and lowering are ZuCo 1.0's.
///
/// # Examples
///
/// ```
/// use the_adapter::Adapter;
/// use the_data::zuco2::Zuco2;
///
/// assert_eq!(Zuco2.card().name, "ZuCo 2.0");
/// assert!(Zuco2.native().is_some_and(|native| native.parity().is_some()), "L2 with a parity check");
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct Zuco2;

impl Adapter for Zuco2 {
  fn id(&self) -> &'static str {
    DATASET
  }

  fn card(&self) -> DatasetCard {
    super::card()
  }

  fn remote(&self) -> Option<Remote> {
    Some(Remote::Osf { project: OSF_PROJECT })
  }

  // The project holds each task's `Matlab files` (67 GB of results files), `Preprocessed` and `Raw data` folders
  // (hundreds of GB more); only the results files are read.
  /// Lists only a task folder (not the materials) and its `Matlab files`.
  fn descend(&self, remote_folder: &str) -> bool {
    descend_tasks(remote_folder)
  }

  /// Places an NR or TSR results file of a `Matlab files` folder at `Matlab files/<name>`; every other file is
  /// skipped.
  fn place(&self, remote_path: &str) -> Option<String> {
    place_results(remote_path, zuco2_task)
  }

  fn expected(&self) -> &'static str {
    "results<SUBJECT>_<NR|TSR>.mat, in the folder or its `Matlab files`"
  }

  /// One unit per NR or TSR results file in `root`'s `Matlab files` folder when it has one, else in `root` itself.
  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    discover_results(root, zuco2_task)
  }

  fn native(&self) -> Option<&dyn Native> {
    Some(self)
  }

  fn lowering(&self) -> Producer {
    producer!("the-data/zuco2-lower", ADAPTER_VERSION)
  }

  // The vendored channel table is data, not code: a corrected table must re-lower, whatever the version says.
  fn lowering_params(&self) -> serde_json::Value {
    serde_json::json!({ "montage": montage::table_hash() })
  }

  /// Lowers the unit from its L2 artifact with ZuCo 1.0's lowering; refuses to lower without one.
  fn lower(
    &self,
    input: &Lowering<'_>,
    _sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let native = input.native.ok_or_else(|| IngestError::Unrecognised {
      path: dir.to_path_buf(),
      reason: "ZuCo 2.0 lowers from its L2 artifact, which the engine did not supply".to_owned(),
    })?;
    let (meta, entries) = lower::lower_corpus(
      &ZUCO2,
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

impl Native for Zuco2 {
  fn kind(&self) -> &'static str {
    "zuco2.l2"
  }

  fn producer(&self) -> Producer {
    producer!("the-data/zuco2-l2", LAYOUT_VERSION)
  }

  fn params(&self) -> serde_json::Value {
    serde_json::json!({ "layout": LAYOUT_VERSION, "precision": Precision::Double })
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
          "{} has {} files; a ZuCo 2.0 unit is one results file",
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

  /// The artifact's [`Summary`](crate::zuco1::Summary), read from its `report.json`.
  fn summary(&self, artifact: &Artifact) -> Result<serde_json::Value, IngestError> {
    crate::zuco1::adapter::summary(artifact)
  }

  fn parity(&self) -> Option<&dyn Parity> {
    Some(self)
  }
}

impl Parity for Zuco2 {
  fn producer(&self) -> Producer {
    producer!("the-data/zuco2-digest", DIGEST_SPEC)
  }

  fn digest(&self, native: &Artifact, cancel: &Cancel) -> Result<Vec<u8>, IngestError> {
    digest_json(native, cancel)
  }

  fn compare(&self, ours: &[u8], theirs: &[u8]) -> Result<Compared, IngestError> {
    compare_json(ours, theirs)
  }
}

/// Parses one MAT v7.3 results file `source` (at `path`, for errors) into an L2 artifact in `dir`, its sample
/// columns double; returns the streamed files' entries and the report.
///
/// `cancel` is polled and `progress` told an estimate of the input consumed (the file's share of sentences read) once
/// per sentence. A file holding any variable besides `sentenceData` is refused, since L2 would not keep it.
///
/// # Arguments
///
/// * `source` - the results file's bytes; HDF5 is read by address, so it is read out of order.
/// * `path` - where `source` came from, named by errors only; nothing is read from it.
/// * `dir` - the directory to write the artifact into (a store producer's staging directory); created if missing.
/// * `cancel` - polled once per sentence; the parse stops with [`IngestError::Cancelled`] once it fires.
/// * `progress` - called once per sentence with the estimated input bytes consumed so far.
///
/// # Returns
///
/// The manifest entries of the files written while streaming and the file's [`FileReport`].
///
/// # Errors
///
/// [`IngestError::Mat73`] if the file cannot be read, [`IngestError::Unrecognised`] if it holds no `sentenceData` or
/// another variable besides it, [`IngestError::Cancelled`] if `cancel` fires, and any error of [`L2Writer`].
pub fn write_l2(
  source: impl Read + Seek,
  path: &Path,
  dir: &Path,
  cancel: &Cancel,
  progress: &mut dyn FnMut(u64),
) -> Result<(Vec<FileEntry>, FileReport), IngestError> {
  let unrecognised = |reason: String| IngestError::Unrecognised {
    path: path.to_path_buf(),
    reason,
  };
  let mut file = Mat73File::open(source)?;
  let bytes = file.len();
  let others: Vec<String> = file.list()?.into_iter().filter(|name| name != VARIABLE).collect();
  if !others.is_empty() {
    return Err(unrecognised(format!(
      "holds variables besides {VARIABLE:?} that L2 would not keep: {others:?}"
    )));
  }

  let Some(mut array) = file.struct_array(VARIABLE)? else {
    return Err(unrecognised(format!("no variable {VARIABLE:?}")));
  };
  let dims = array.dims().clone();
  let sentences = dims.numel().max(1) as u64;
  let mut writer = L2Writer::create(dir, VARIABLE, &dims, array.fields(), Precision::Double)?;
  while let Some(element) = array.next_element()? {
    if cancel.is_cancelled() {
      return Err(IngestError::Cancelled);
    }
    writer.push(element)?;
    progress(bytes / sentences * writer.sentences() as u64);
  }

  writer.finish()
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn only_nr_and_tsr_results_files_of_the_osf_project_are_listed_and_placed() {
    let adapter = Zuco2;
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

  #[test]
  fn a_v5_results_file_is_refused_as_not_v73() {
    use the_adapter::mat::testing::{WriteOptions, write_mat};

    let bytes = write_mat(&[(VARIABLE, &the_adapter::mat::Value::Empty)], WriteOptions::default()).unwrap_or_default();
    let work = tempfile::tempdir().ok();
    let dir = work.as_ref().map(|w| w.path().join("l2")).unwrap_or_default();
    let error = write_l2(
      std::io::Cursor::new(bytes),
      Path::new("x.mat"),
      &dir,
      &Cancel::new(),
      &mut |_| {},
    );
    assert!(matches!(error, Err(IngestError::Mat73(_))), "{error:?}");
  }
}
