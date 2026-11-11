//! ZuCo 1.0 (Hollenstein et al. 2018): 12 subjects reading English sentences with simultaneous 105-channel EEG and
//! eye tracking, in three tasks. [`ZUCO1`] is its adapter.
//!
//! Its `results<SUBJECT>_<TASK>.mat` files are MAT v5 with `single` samples: [`write_l2`] reads them with
//! [`the_adapter::mat`] into the L2 layout of the ZuCo results-file family ([`crate::zuco`]), whose digest, parity
//! check against `tools/parity` and lowering into THE-IR serve ZuCo 2.0 too. What is ZuCo 1.0's own is here: its
//! identity, its [`card`], where its 105 channels sit ([`montage()`]), its OSF project and its tasks.
//!
//! # Examples
//!
//! A one-sentence results file written with the MAT test writer, parsed into L2 and read back:
//!
//! ```
//! use the_adapter::mat::testing::{WriteOptions, write_mat};
//! use the_adapter::mat::{Char, Data, Numeric, Struct, Value};
//! use the_data::{zuco, zuco1};
//! use the_store::Cancel;
//!
//! let sentences = Value::Struct(Struct {
//!   dims: [1, 1].into(),
//!   fields: vec!["content".to_owned(), "rawData".to_owned()],
//!   values: vec![
//!     Value::Char(Char::from_text("Hello there")),
//!     Value::Numeric(Numeric::new([105, 2], Data::F32(vec![0.5; 210]))),
//!   ],
//! });
//! let bytes = write_mat(&[("sentenceData", &sentences)], WriteOptions::default())?;
//! let work = tempfile::tempdir()?;
//! let source = work.path().join("resultsZAB_NR.mat");
//! let l2_dir = work.path().join("l2");
//!
//! let (_entries, report) =
//!   zuco1::write_l2(std::io::Cursor::new(bytes), &source, &l2_dir, &Cancel::new(), &mut |_| {})?;
//! assert_eq!((report.sentences, report.sentences_with_raw, report.samples.eeg_rows), (1, 1, 2));
//! assert_eq!(zuco::L2File::open(&l2_dir)?.precision()?, the_adapter::samples::Precision::Single);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::io::{BufRead, Read, Seek};
use std::path::Path;

use the_adapter::mat::{MatFile, StructArrayReader, StructElement};
use the_adapter::samples::Precision;
use the_adapter::{IngestError, Source};
use the_ir::{DatasetCard, Modality, Montage, Paradigm};
use the_store::{Cancel, FileEntry};

use crate::zuco::layout::VARIABLE;
use crate::zuco::writer::{Sentences, no_sentence_data, only_sentence_data, write_sentences};
use crate::zuco::{Corpus, FileReport, Producers, Task, montage as table};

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
/// assert_eq!((ZUCO1.id(), ZUCO1.card().name.as_str()), ("zuco1", "ZuCo 1.0"));
/// assert_eq!(ZUCO1.tasks.len(), 3);
/// ```
pub static ZUCO1: Corpus = Corpus {
  dataset: DATASET,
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
    id: DATASET.to_owned(),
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

/// Parses one MAT v5 results file `source` (at `path`, for errors), read once front to back, into an L2 artifact in
/// `dir`; returns the streamed files' entries and the report.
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
/// rest) and the file's [`FileReport`], as `report.json` holds it.
///
/// # Errors
///
/// [`IngestError::Mat`] if the file cannot be read, [`IngestError::Unrecognised`] if it holds no `sentenceData` or
/// another variable besides it, [`IngestError::Cancelled`] if `cancel` fires, and any error of
/// [`L2Writer`](crate::zuco::L2Writer).
pub fn write_l2(
  source: impl Read + Seek,
  path: &Path,
  dir: &Path,
  cancel: &Cancel,
  progress: &mut dyn FnMut(u64),
) -> Result<(Vec<FileEntry>, FileReport), IngestError> {
  let mut file = MatFile::buffered(source)?;
  only_sentence_data(path, file.list()?.into_iter().map(|header| header.name))?;

  let Some(variable) = file.find(VARIABLE)? else {
    return Err(no_sentence_data(path));
  };

  let dims = variable.header().dims.clone();
  let mut reader = variable.into_struct_array()?;
  let written = write_sentences(&mut reader, &dims, Precision::Single, dir, cancel, progress)?;
  tracing::debug!(path = %path.display(), inflate_s = reader.inflate_time().as_secs_f64(), "inflated");

  Ok(written)
}

/// [`ZUCO1`]'s format reader: [`write_l2`] over the unit's source.
fn read(
  source: &mut Source,
  dir: &Path,
  cancel: &Cancel,
  progress: &mut dyn FnMut(u64),
) -> Result<(Vec<FileEntry>, FileReport), IngestError> {
  let path = source.path().to_path_buf();

  write_l2(source, &path, dir, cancel, progress)
}

impl<R: BufRead> Sentences for StructArrayReader<'_, R> {
  fn fields(&self) -> &[String] {
    StructArrayReader::fields(self)
  }

  fn next_sentence(&mut self) -> Result<Option<StructElement>, IngestError> {
    Ok(self.next_element()?)
  }

  /// The input bytes the MAT reader has consumed, whatever the count of sentences read.
  fn consumed(&self, _read: usize) -> u64 {
    self.position().input
  }
}
