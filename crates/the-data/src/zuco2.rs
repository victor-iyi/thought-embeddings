//! ZuCo 2.0 (Hollenstein et al. 2020): 18 subjects reading English Wikipedia sentences with simultaneous 105-channel
//! EEG and eye tracking, in two tasks (normal reading, NR, and task-specific relation annotation, TSR), recorded with
//! the same rig and lab as ZuCo 1.0. [`ZUCO2`] is its adapter.
//!
//! Its `results<SUBJECT>_<TASK>.mat` files hold the same `sentenceData` schema as ZuCo 1.0's, but as MAT v7.3 (HDF5)
//! files and in double precision. [`write_l2`] reads them with [`the_adapter::mat73`] into the L2 layout of the ZuCo
//! results-file family ([`crate::zuco`]), with `f64` sample columns. That family's digest, parity check against
//! `tools/parity` and lowering into THE-IR are shared with ZuCo 1.0.
//!
//! The [`card`] says what ZuCo 2.0's own pipeline did, and [`montage()`] places its 105 channels.
//!
//! # Examples
//!
//! A one-sentence results file written with the MAT v7.3 test writer, parsed into L2 and read back:
//!
//! ```
//! use the_adapter::samples::Precision;
//! use the_data::zuco::L2File;
//! use the_data::zuco::testing::{one_sentence, results_file};
//! use the_data::zuco2::ZUCO2;
//!
//! let work = tempfile::tempdir()?;
//! let source = work.path().join("resultsYAB_NR.mat");
//! std::fs::write(&source, results_file(&ZUCO2, &one_sentence("Hello there", 2))?)?;
//!
//! let report = ZUCO2.parse_file(&source, &work.path().join("l2"))?;
//! assert_eq!((report.sentences, report.sentences_with_raw, report.samples.eeg_rows), (1, 1, 2));
//! assert_eq!(L2File::open(work.path().join("l2"))?.precision(), Precision::Double);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::io::{Read, Seek};
use std::path::Path;

use the_adapter::mat73::Mat73File;
use the_adapter::samples::Precision;
use the_adapter::{IngestError, Job};
use the_ir::{DatasetCard, DatasetId, Modality, Montage, Paradigm};
use the_store::{Cancel, FileEntry};

use crate::zuco::layout::VARIABLE;
use crate::zuco::writer::{no_sentence_data, only_sentence_data, with_job, write_sentences};
use crate::zuco::{Bytes, Corpus, FileReport, Producers, ReadOrder, Task, Written, montage as table};

/// The dataset id every ZuCo 2.0 recording carries.
pub const DATASET: &str = "zuco2";

/// The adapter's name, as recorded in the card and every recording's provenance.
pub const ADAPTER: &str = "the_data::zuco2";

// 2: the rounding omission says what it counts, and the gaze time column's rounding error is an omission of its own.
// 3: that error is named by its power-of-two bound. 4: its text no longer says every time is tens of millions of ms.
// 5: a prefix slice is two EEG extents, its head in its buffer sentence's span and its tail in its own, so the
// extents say where its samples were recorded; every other event, extent, text, feature and sample is unchanged.
/// The adapter's version; part of every lowering recipe, so a change re-lowers instead of misreading.
pub const ADAPTER_VERSION: u32 = 5;

/// The EEG sampling rate ZuCo 2.0's preprocessed files record.
pub const EEG_RATE_HZ: f64 = 500.0;

/// Where [`EEG_RATE_HZ`] comes from.
pub const EEG_RATE_SOURCE: &str = "declared: 500 Hz, EEG.srate and automagic.SamplingFrequency of ZuCo 2.0's \
  preprocessed EEGLAB files (read in gip_YDR_TSR1_EEG.mat and gip_YAC_NR2_EEG.mat)";

/// The id of the OSF project ZuCo 2.0 is published in (<https://osf.io/2urht/>).
pub const OSF_PROJECT: &str = "2urht";

/// ZuCo 2.0, as the engine runs it and its recordings carry it: tasks NR and TSR, MAT v7.3, double precision.
///
/// # Examples
///
/// ```
/// use the_adapter::Adapter;
/// use the_data::zuco::Task;
/// use the_data::zuco2::ZUCO2;
///
/// assert_eq!((ZUCO2.id().as_str(), ZUCO2.card().name.as_str()), ("zuco2", "ZuCo 2.0"));
/// assert!(!ZUCO2.has(Task::Sr), "ZuCo 2.0 has no sentiment task");
/// assert_eq!(
///   ZUCO2.place("/task2 - TSR/Matlab files/resultsYAC_TSR.mat").as_deref(),
///   Some("Matlab files/resultsYAC_TSR.mat")
/// );
/// ```
pub static ZUCO2: Corpus = Corpus {
  dataset: &DatasetId::from_static(DATASET),
  adapter: ADAPTER,
  adapter_version: ADAPTER_VERSION,
  card,
  montage,
  eeg_rate_hz: EEG_RATE_HZ,
  eeg_rate_source: EEG_RATE_SOURCE,
  osf_project: OSF_PROJECT,
  tasks: &[Task::Nr, Task::Tsr],
  expected: "results<SUBJECT>_<NR|TSR>.mat, in the folder or its `Matlab files`",
  precision: Precision::Double,
  kind: "zuco2.l2",
  producers: Producers {
    l2: "the-data/zuco2-l2",
    lower: "the-data/zuco2-lower",
    digest: "the-data/zuco2-digest",
  },
  read,
};

/// The montage's name, as every ZuCo 2.0 recording's `eeg` stream carries it.
pub const MONTAGE_NAME: &str = "EGI HydroCel Geodesic Sensor Net 128 (ZuCo 2.0's 105 retained channels)";

// ZuCo 2.0's own `EEG.chanlocs` (in `gip_YDR_TSR1_EEG.mat` and `gip_YAC_NR2_EEG.mat`, `Preprocessed/<subject>/` of
// OSF 2urht) has ZuCo 1.0's 105 labels in ZuCo 1.0's order, at positions within 5e-7 m of the vendored table (its
// 6-decimal rounding), so the table is shared rather than vendored twice. The column order is proven by sentence 0
// of resultsYDR_TSR.mat, whose 105 x 3003 double rawData equals rows 2026 onward of gip_YDR_TSR1_EEG.mat bit for bit.
/// Where the positions come from, as a reader of a result needs to judge them.
pub const POSITIONS_SOURCE: &str = "the EGI HydroCel template positions ZuCo 2.0 itself records: EEG.chanlocs of its \
  preprocessed EEGLAB files (read in gip_YDR_TSR1_EEG.mat and gip_YAC_NR2_EEG.mat; ZuCo 1.0's labels, order and \
  positions), in the column order of the results files (proven on resultsYDR_TSR.mat against gip_YDR_TSR1_EEG.mat); \
  not digitised per subject";

/// The reference of the released samples, as EEGLAB records it.
pub const REFERENCE: &str = "common average (EEGLAB EEG.ref = 'common' in ZuCo 2.0's preprocessed files; recorded \
  against Cz, automagic.EEGReference)";

/// The montage of every ZuCo 2.0 EEG matrix: the vendored table's 105 channels ([`crate::zuco::montage`], ZuCo 1.0's
/// too), E2 to E124 and Cz, in microvolts.
///
/// Every channel's status is unknown: ZuCo 2.0's pipeline interpolated bad channels, and the results files do not
/// say which.
///
/// # Errors
///
/// [`IngestError::Vendored`] if the vendored table does not parse, which is a defect of the code.
///
/// # Examples
///
/// ```
/// let montage = the_data::zuco2::montage()?;
/// assert_eq!(montage.channels.len(), 105);
/// assert_eq!(montage.channels, the_data::zuco::montage::channels()?, "ZuCo 1.0's cap and table");
/// assert!(montage.name.contains("ZuCo 2.0"));
/// # Ok::<(), the_adapter::IngestError>(())
/// ```
pub fn montage() -> Result<Montage, IngestError> {
  table::template(MONTAGE_NAME, POSITIONS_SOURCE, REFERENCE)
}

// Every step below is read from the `automagic` record, `EEG.ref` and `EEG.etc` of ZuCo 2.0's preprocessed EEGLAB files
// (gip_YDR_TSR1_EEG.mat and gip_YAC_NR2_EEG.mat agree on each), not from the paper: they differ from ZuCo 1.0's
// (Automagic 2.3.8 rather than 1.4.6, a 50 Hz low-pass and no notch). The record names 8 EOG and 8 excluded channels
// of the 128 and keeps 105 (`EEGChannelCount`); it does not list the rest, so the card does not either.
/// ZuCo 2.0's card: its citation, licence, access and everything its own pipeline did to the samples before release.
///
/// # Examples
///
/// ```
/// let card = the_data::zuco2::card();
/// assert_eq!((card.id.as_str(), card.name.as_str()), ("zuco2", "ZuCo 2.0"));
/// assert!(card.preprocessing.iter().any(|step| step.contains("2.3.8")));
/// ```
#[must_use]
pub fn card() -> DatasetCard {
  DatasetCard {
    id: const { DatasetId::from_static(DATASET) },
    name: "ZuCo 2.0".to_owned(),
    version: "2019 release".to_owned(),
    modality: Modality::Eeg,
    paradigm: Paradigm::NaturalReading,
    languages: vec!["en".to_owned()],
    citation: "Hollenstein N, Troendle M, Zhang C, Langer N (2020). ZuCo 2.0: A Dataset of Physiological Recordings \
      During Natural Reading and Annotation. Proceedings of LREC 2020, 138-146. arXiv:1912.00903."
      .to_owned(),
    doi: None,
    license: "CC BY 4.0".to_owned(),
    access: the_ir::Access::Open,
    url: "https://osf.io/2urht/".to_owned(),
    preprocessing: [
      "Automagic 2.3.8 pipeline on EEGLAB 14.1.2 (automagic.version, EEG.etc.eeglabvers)",
      "bad channels detected by clean_rawdata (channel criterion 0.85, line-noise criterion 4) and a 25 SD \
       high-variance criterion, then interpolated by spherical splines; which ones, per subject, the results files \
       do not say",
      "high-pass filtered at 0.5 Hz",
      "low-pass filtered at 50 Hz",
      "no notch filter (automagic.filtering.notch.performed = 'no')",
      "EOG regressed out",
      "artefacts removed with MARA, its ICA fitted on a 1 Hz high-passed copy",
      "105 of 128 channels retained (automagic.EEGChannelCount): 8 EOG channels (indices 1, 8, 14, 17, 21, 25, 32, \
       125) used for EOG regression and 8 more (48, 49, 56, 63, 68, 73, 81, 88) excluded, as automagic records them",
      "re-referenced to the common average (EEGLAB EEG.ref = 'common')",
      "samples stored as double (the results files' rawData, rawEEG and rawET are MATLAB double)",
    ]
    .map(str::to_owned)
    .into(),
    adapter: ADAPTER.to_owned(),
    adapter_version: ADAPTER_VERSION,
  }
}

/// Parses one MAT v7.3 results file `source` into an L2 artifact in `dir`, with double sample columns. Returns the
/// manifest entry of every file written, and the file's report.
///
/// This is the form for a source that is not a file on disk, or a caller that wants to cancel the parse or follow
/// it. To parse a file by its path, [`Corpus::parse_file`] is shorter. The engine calls the corpus's
/// [`read`](Corpus::read) with its own [`Job`]. A file holding any variable besides `sentenceData` is refused, since
/// L2 would not keep it.
///
/// # Arguments
///
/// * `source` - the results file's bytes. HDF5 is read by address, so they are read out of order.
/// * `order` - [`ReadOrder::FileOrder`] for a source being fingerprinted while it is read
///   ([`Source::is_hashing`](the_adapter::Source::is_hashing)), else [`ReadOrder::ByAddress`], which reads less.
///   The artifact is the same either way.
/// * `path` - where `source` came from. Only errors name it; nothing is read from it.
/// * `dir` - the directory to write the artifact into; created if missing.
/// * `cancel` - polled once per sentence. The parse stops with [`IngestError::Cancelled`] once it fires.
/// * `progress` - called once per sentence written, in order, with an estimate of the input bytes consumed when that
///   sentence was read: the file's share of the sentences read. It may be called from another thread than the
///   caller's, never from two at once.
///
/// # Errors
///
/// [`IngestError::Mat73`] if the file cannot be read, [`IngestError::Unrecognised`] if it holds no `sentenceData` or
/// another variable besides it, [`IngestError::Cancelled`] if `cancel` fires, and any error of
/// [`L2Writer`](crate::zuco::L2Writer).
///
/// # Examples
///
/// ```
/// use the_data::zuco::ReadOrder;
/// use the_data::zuco::testing::{one_sentence, results_file};
/// use the_data::zuco2::{ZUCO2, write_l2};
///
/// let work = tempfile::tempdir()?;
/// let source = std::io::Cursor::new(results_file(&ZUCO2, &one_sentence("Hello there", 2))?);
/// let (cancel, path) = (the_store::Cancel::new(), "resultsYAB_NR.mat".as_ref());
///
/// let (_entries, report) = write_l2(source, ReadOrder::ByAddress, path, work.path(), &cancel, &mut |_| {})?;
/// assert_eq!((report.sentences, report.samples.eeg_rows), (1, 2));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn write_l2(
  mut source: impl Read + Seek + Send,
  order: ReadOrder,
  path: &Path,
  dir: &Path,
  cancel: &Cancel,
  progress: &mut (dyn FnMut(u64) + Send),
) -> Result<(Vec<FileEntry>, FileReport), IngestError> {
  let written = with_job(cancel, progress, |job| read(&mut source, order, path, dir, job))?;

  Ok((written.entries, written.report))
}

// HDF5 is read by address, so no position in the file says how far a parse has come: progress is the file's share
// of the sentences read so far.
/// [`ZUCO2`]'s format reader: parses the MAT v7.3 file `source` (from `path`) into an L2 artifact in `dir`, in file
/// order or by address as `order` says, polling `job` and telling it the estimated input consumed once per sentence.
fn read(
  source: &mut dyn Bytes,
  order: ReadOrder,
  path: &Path,
  dir: &Path,
  job: &Job<'_>,
) -> Result<Written, IngestError> {
  let mut file = Mat73File::open_with(source, order == ReadOrder::FileOrder)?;
  let bytes = file.len();
  only_sentence_data(path, file.variables())?;

  let Some(array) = file.struct_array(VARIABLE)? else {
    return Err(no_sentence_data(path));
  };

  let dims = array.dims().clone();
  let fields = array.fields().to_vec();
  let per_sentence = bytes / (array.len().max(1) as u64);

  let sentences = array.zip(1_u64..).map(|(element, read)| {
    element
      .map(|element| (element, per_sentence * read))
      .map_err(IngestError::from)
  });

  write_sentences(&fields, sentences, &dims, Precision::Double, dir, job)
}

#[cfg(test)]
mod tests {
  use the_adapter::mat::Value;
  use the_adapter::mat::testing::{WriteOptions, write_mat};

  use super::*;
  use crate::support::TestResult;

  #[test]
  fn a_v5_results_file_is_refused_as_not_v73() -> TestResult {
    let bytes = write_mat(&[(VARIABLE, &Value::Empty)], WriteOptions::default())?;
    let work = tempfile::tempdir()?;
    let dir = work.path().join("l2");
    let (path, cancel) = (Path::new("x.mat"), Cancel::new());

    for order in [ReadOrder::FileOrder, ReadOrder::ByAddress] {
      let error = write_l2(std::io::Cursor::new(&bytes), order, path, &dir, &cancel, &mut |_| {});

      assert!(matches!(error, Err(IngestError::Mat73(_))), "{error:?}");
    }

    Ok(())
  }
}
