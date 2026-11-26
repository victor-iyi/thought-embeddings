//! ZuCo 1.0 (Hollenstein et al. 2018): 12 subjects reading English sentences with simultaneous 105-channel EEG and
//! eye tracking, in three tasks. [`ZUCO1`] is its adapter.
//!
//! Its `results<SUBJECT>_<TASK>.mat` files are MAT v5 with `single` samples. [`write_l2`] reads them with
//! [`the_adapter::mat`] into the L2 layout of the ZuCo results-file family ([`crate::zuco`]). That family's digest,
//! parity check against `tools/parity` and lowering into THE-IR serve ZuCo 2.0 too.
//!
//! What is ZuCo 1.0's own is here: its identity, its [`card`], where its 105 channels sit ([`montage()`]), its OSF
//! project and its tasks.
//!
//! # Examples
//!
//! A one-sentence results file written with the MAT test writer, parsed into L2 and read back:
//!
//! ```
//! use the_adapter::samples::Precision;
//! use the_data::zuco::L2File;
//! use the_data::zuco::testing::{one_sentence, results_file};
//! use the_data::zuco1::ZUCO1;
//!
//! let work = tempfile::tempdir()?;
//! let source = work.path().join("resultsZAB_NR.mat");
//! std::fs::write(&source, results_file(&ZUCO1, &one_sentence("Hello there", 2))?)?;
//!
//! let report = ZUCO1.parse_file(&source, &work.path().join("l2"))?;
//! assert_eq!((report.sentences, report.sentences_with_raw, report.samples.eeg_rows), (1, 1, 2));
//! assert_eq!(L2File::open(work.path().join("l2"))?.precision(), Precision::Single);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::io::{Read, Seek};
use std::path::Path;

use the_adapter::mat::{MatFile, VariableHeader};
use the_adapter::samples::Precision;
use the_adapter::{IngestError, Job};
use the_ir::{DatasetCard, DatasetId, Modality, Montage, Paradigm};
use the_store::{Cancel, FileEntry};

use crate::zuco::layout::VARIABLE;
use crate::zuco::writer::{no_sentence_data, only_sentence_data, with_job, write_sentences};
use crate::zuco::{Bytes, Corpus, FileReport, Producers, ReadOrder, Task, Written, montage as table};

/// The dataset id every ZuCo 1.0 recording carries.
pub const DATASET: &str = "zuco1";

/// The adapter's name, as recorded in the card and every recording's provenance.
pub const ADAPTER: &str = "the_data::zuco1";

// 4: prefix slices are adopted from L2's `eeg_prefix` column instead of being reassembled and written, and the own
// part no longer carries their tails: the same events, extents, texts, features and span samples, other part files.
// 5: a prefix slice is two EEG extents, its head in its buffer sentence's span and its tail in its own, so the
// extents say where its samples were recorded; every other event, extent, text, feature and sample is unchanged.
/// The adapter's version; part of every lowering recipe, so a change re-lowers instead of misreading.
pub const ADAPTER_VERSION: u32 = 5;

/// The EEG sampling rate the ZuCo 1.0 descriptor states.
pub const EEG_RATE_HZ: f64 = 500.0;

/// Where [`EEG_RATE_HZ`] comes from.
pub const EEG_RATE_SOURCE: &str = "declared: 500 Hz, the EEG sampling rate stated by the ZuCo 1.0 descriptor \
  (Hollenstein et al. 2018, Scientific Data 5:180291)";

/// The id of the OSF project ZuCo 1.0 is published in (<https://osf.io/q3zws/>).
pub const OSF_PROJECT: &str = "q3zws";

/// ZuCo 1.0, as the engine runs it and its recordings carry it: every task, MAT v5, single precision.
///
/// # Examples
///
/// ```
/// use the_adapter::Adapter;
/// use the_data::zuco1::ZUCO1;
///
/// assert_eq!((ZUCO1.id().as_str(), ZUCO1.card().name.as_str()), ("zuco1", "ZuCo 1.0"));
/// assert_eq!(ZUCO1.tasks.len(), 3);
/// ```
pub static ZUCO1: Corpus = Corpus {
  dataset: &DatasetId::from_static(DATASET),
  adapter: ADAPTER,
  adapter_version: ADAPTER_VERSION,
  card,
  montage,
  eeg_rate_hz: EEG_RATE_HZ,
  eeg_rate_source: EEG_RATE_SOURCE,
  osf_project: OSF_PROJECT,
  tasks: &Task::ALL,
  expected: "results<SUBJECT>_<TASK>.mat, in the folder or its `Matlab files`",
  precision: Precision::Single,
  kind: "zuco1.l2",
  producers: Producers {
    l2: "the-data/zuco1-l2",
    lower: "the-data/zuco1-lower",
    digest: "the-data/zuco1-digest",
  },
  read,
};

/// The montage's name, as every ZuCo 1.0 recording's `eeg` stream carries it.
pub const MONTAGE_NAME: &str = "EGI HydroCel Geodesic Sensor Net 128 (ZuCo 1.0's 105 retained channels)";

/// Where the positions come from, as a reader of a result needs to judge them.
pub const POSITIONS_SOURCE: &str = "the EGI HydroCel template positions ZuCo itself records: EEG.chanlocs of its \
  preprocessed EEGLAB files (identical in all 185), in the column order of the results files (proven on \
  resultsZAB_SR.mat against gip_ZAB_SR1_EEG.mat); not digitised per subject";

/// The reference of the released samples: EEGLAB's `EEG.ref` in every preprocessed file is `common`.
pub const REFERENCE: &str = "common average (EEGLAB EEG.ref = 'common' in ZuCo's preprocessed files)";

/// The montage of every ZuCo 1.0 EEG matrix: the vendored table's 105 channels ([`crate::zuco::montage`]), E2 to E124
/// and Cz, in microvolts.
///
/// Every channel's status is [`the_ir::ChannelStatus::Unknown`]: ZuCo's pipeline interpolated bad channels, and the
/// results files do not say which.
///
/// # Errors
///
/// [`IngestError::Vendored`] if the vendored table does not parse, which is a defect of the code.
///
/// # Examples
///
/// ```
/// use the_ir::{ChannelStatus, Frame};
///
/// let montage = the_data::zuco1::montage()?;
/// assert_eq!(montage.frame, Some(Frame::HeadMetres));
/// assert_eq!(montage.channels.len(), 105);
/// assert!(montage.positions_complete());
/// assert!(montage.channels.iter().all(|c| c.status == ChannelStatus::Unknown));
/// # Ok::<(), the_adapter::IngestError>(())
/// ```
pub fn montage() -> Result<Montage, IngestError> {
  table::template(MONTAGE_NAME, POSITIONS_SOURCE, REFERENCE)
}

/// ZuCo 1.0's card: its citation, licence, access and everything its own pipeline did to the samples before release.
///
/// # Examples
///
/// ```
/// use the_data::zuco1::{ADAPTER_VERSION, DATASET, card};
///
/// let card = card();
/// assert_eq!((card.id.as_str(), card.adapter_version), (DATASET, ADAPTER_VERSION));
/// assert_eq!(card.doi.as_deref(), Some("10.1038/sdata.2018.291"));
/// ```
#[must_use]
pub fn card() -> DatasetCard {
  DatasetCard {
    id: const { DatasetId::from_static(DATASET) },
    name: "ZuCo 1.0".to_owned(),
    version: "2018 release".to_owned(),
    modality: Modality::Eeg,
    paradigm: Paradigm::NaturalReading,
    languages: vec!["en".to_owned()],
    citation: "Hollenstein N, Rotsztejn J, Troendle M, Pedroni A, Zhang C, Langer N (2018). ZuCo, a simultaneous \
      EEG and eye-tracking resource for natural sentence reading. Scientific Data 5:180291."
      .to_owned(),
    doi: Some("10.1038/sdata.2018.291".to_owned()),
    license: "CC BY 4.0".to_owned(),
    access: the_ir::Access::Open,
    url: "https://osf.io/q3zws/".to_owned(),
    preprocessing: [
      "Automagic 1.4.6 pipeline (Pedroni et al. 2019)",
      "bad channels detected and interpolated by spherical splines; which ones, per subject, the results files do \
       not say",
      "high-pass filtered at 0.5 Hz",
      "notch filtered at 49-51 Hz",
      "EOG regressed out",
      "artefacts removed with MARA (threshold 0.52)",
      "105 of 128 channels retained: eye, face and neck channels removed",
      "re-referenced to the common average (EEGLAB EEG.ref = 'common')",
    ]
    .map(str::to_owned)
    .into(),
    adapter: ADAPTER.to_owned(),
    adapter_version: ADAPTER_VERSION,
  }
}

/// Parses one MAT v5 results file `source` into an L2 artifact in `dir`, reading it once, front to back. Returns the
/// manifest entry of every file written, and the file's report.
///
/// This is the form for a source that is not a file on disk, or a caller that wants to cancel the parse or follow
/// it. To parse a file by its path, [`Corpus::parse_file`] is shorter. The engine calls the corpus's
/// [`read`](Corpus::read) with its own [`Job`]. A file holding any variable besides `sentenceData` is refused, since
/// L2 would not keep it.
///
/// # Arguments
///
/// * `source` - the results file's bytes, read front to back once (seeking only within the MAT container).
/// * `path` - where `source` came from. Only errors name it; nothing is read from it.
/// * `dir` - the directory to write the artifact into; created if missing.
/// * `cancel` - polled once per sentence. The parse stops with [`IngestError::Cancelled`] once it fires.
/// * `progress` - called once per sentence written, in order, with the input bytes consumed when that sentence was
///   read. It may be called from another thread than the caller's, never from two at once.
///
/// # Errors
///
/// [`IngestError::Mat`] if the file cannot be read, [`IngestError::Unrecognised`] if it holds no `sentenceData` or
/// another variable besides it, [`IngestError::Cancelled`] if `cancel` fires, and any error of
/// [`L2Writer`](crate::zuco::L2Writer).
///
/// # Examples
///
/// Parsing from memory, with a flag that could cancel the parse and a callback that sees its progress:
///
/// ```
/// use the_data::zuco::testing::{one_sentence, results_file};
/// use the_data::zuco1::{ZUCO1, write_l2};
///
/// let work = tempfile::tempdir()?;
/// let bytes = results_file(&ZUCO1, &one_sentence("Hello there", 2))?;
/// let size = bytes.len() as u64;
///
/// let (cancel, mut consumed) = (the_store::Cancel::new(), Vec::new());
/// let source = std::io::Cursor::new(bytes);
/// let path = "resultsZAB_NR.mat".as_ref();
/// let (entries, report) = write_l2(source, path, work.path(), &cancel, &mut |bytes| consumed.push(bytes))?;
///
/// assert_eq!(report.sentences, 1);
/// assert!(entries.iter().any(|entry| entry.path == "report.json"));
/// assert!(matches!(consumed.as_slice(), [bytes] if (1..=size).contains(bytes)), "told once, for the one sentence");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn write_l2(
  mut source: impl Read + Seek + Send,
  path: &Path,
  dir: &Path,
  cancel: &Cancel,
  progress: &mut (dyn FnMut(u64) + Send),
) -> Result<(Vec<FileEntry>, FileReport), IngestError> {
  let written = with_job(cancel, progress, |job| {
    read(&mut source, ReadOrder::FileOrder, path, dir, job)
  })?;

  Ok((written.entries, written.report))
}

// The common case, a file holding `sentenceData` and nothing else, opens that variable once and streams it. Only a
// refusal lists the file, which reads every variable's header again.
/// [`ZUCO1`]'s format reader: parses the MAT v5 file `source` (from `path`) into an L2 artifact in `dir`, polling
/// `job` and telling it the input consumed once per sentence. A MAT v5 file is read front to back whatever `_order`
/// says.
fn read(
  source: &mut dyn Bytes,
  _order: ReadOrder,
  path: &Path,
  dir: &Path,
  job: &Job<'_>,
) -> Result<Written, IngestError> {
  let mut file = MatFile::buffered(source)?;
  let first = file.next_variable()?;

  let alone = first
    .as_ref()
    .is_some_and(|variable| variable.name() == VARIABLE && variable.is_last());

  let Some(variable) = first.filter(|_| alone) else {
    return Err(refusal(path, file.list()?));
  };

  let dims = variable.header().dims.clone();
  let mut reader = variable.into_struct_array()?;
  let fields = reader.fields().to_vec();

  // The reader moves to another thread while a sentence is written, so each element brings its position with it.
  let sentences = reader.positioned().map(|item| {
    item
      .map(|(element, position)| (element, position.input))
      .map_err(IngestError::from)
  });

  let written = write_sentences(&fields, sentences, &dims, Precision::Single, dir, job)?;
  tracing::debug!(path = %path.display(), inflate_s = reader.inflate_time().as_secs_f64(), "inflated");

  Ok(written)
}

/// Why a results file (at `path`) whose variables are `headers` is not parsed: it does not hold [`VARIABLE`] alone.
fn refusal(path: &Path, headers: Vec<VariableHeader>) -> IngestError {
  let count = headers.len();

  if let Err(others) = only_sentence_data(path, headers.into_iter().map(|header| header.name)) {
    return others;
  }

  if count == 0 {
    return no_sentence_data(path);
  }

  IngestError::Unrecognised {
    path: path.to_path_buf(),
    reason: format!("holds {count} variables named {VARIABLE:?} where L2 keeps one"),
  }
}
