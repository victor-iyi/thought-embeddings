//! ZuCo 2.0 (Hollenstein et al. 2020): 18 subjects reading English Wikipedia sentences with simultaneous 105-channel
//! EEG and eye tracking, in two tasks (normal reading, NR, and task-specific relation annotation, TSR), recorded with
//! the same rig and lab as ZuCo 1.0. [`Zuco2`] is its adapter.
//!
//! Its `results<SUBJECT>_<TASK>.mat` files hold the same `sentenceData` schema as ZuCo 1.0's, but as MAT v7.3 (HDF5)
//! files and in double precision: [`write_l2`] reads them with [`the_adapter::mat73`] into ZuCo 1.0's L2 layout
//! (with `f64` sample columns), so the digest, the parity check against `tools/parity` and the lowering into THE-IR
//! ([`ZUCO2`]) are ZuCo 1.0's, shared rather than copied. The [`card`] says what ZuCo 2.0's own pipeline did, and
//! [`montage()`] places its 105 channels.
//!
//! # Examples
//!
//! A one-sentence results file written with the MAT v7.3 test writer, parsed into L2 and read back:
//!
//! ```
//! use the_data::zuco1::{L2File, Precision};
//! use the_data::zuco2;
//! use the_ingest::mat::{Char, Data, Numeric, Struct, Value};
//! use the_ingest::mat73::testing::{WriteOptions, write_mat73};
//! use the_store::Cancel;
//!
//! let sentences = Value::Struct(Struct {
//!   dims: [1, 1].into(),
//!   fields: vec!["content".to_owned(), "rawData".to_owned()],
//!   values: vec![
//!     Value::Char(Char::from_text("Hello there")),
//!     Value::Numeric(Numeric::new([105, 2], Data::F64(vec![0.1; 210]))),
//!   ],
//! });
//! let bytes = write_mat73(&[("sentenceData", &sentences)], WriteOptions::default())?;
//! let work = tempfile::tempdir()?;
//! let source = work.path().join("resultsYAB_NR.mat");
//! let l2_dir = work.path().join("l2");
//!
//! let (_entries, report) =
//!   zuco2::write_l2(std::io::Cursor::new(bytes), &source, &l2_dir, &Cancel::new(), &mut |_| {})?;
//! assert_eq!((report.sentences, report.sentences_with_raw, report.samples.eeg_rows), (1, 1, 2));
//! assert_eq!(L2File::open(&l2_dir)?.precision()?, Precision::Double);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod adapter;

use the_adapter::IngestError;
use the_ir::{DatasetCard, Modality, Montage, Paradigm, PositionsProvenance};

pub use adapter::{OSF_PROJECT, Zuco2, parse_name, write_l2};

use crate::zuco1::lower::Corpus;
use crate::zuco1::montage::table_channels;

/// The dataset id every ZuCo 2.0 recording carries.
pub const DATASET: &str = "zuco2";

/// The adapter's name, as recorded in the card and every recording's provenance.
pub const ADAPTER: &str = "the_data::zuco2";

// 2: the rounding omission says what it counts, and the gaze time column's rounding error is an omission of its own.
// 3: that error is named by its power-of-two bound. 4: its text no longer says every time is tens of millions of ms.
/// The adapter's version; part of every lowering recipe, so a change re-lowers instead of misreading.
pub const ADAPTER_VERSION: u32 = 4;

/// Where the EEG sampling rate (500 Hz, ZuCo 1.0's [`EEG_RATE_HZ`](crate::zuco1::lower::EEG_RATE_HZ)) comes from.
pub const EEG_RATE_SOURCE: &str = "declared: 500 Hz, EEG.srate and automagic.SamplingFrequency of ZuCo 2.0's \
  preprocessed EEGLAB files (read in gip_YDR_TSR1_EEG.mat and gip_YAC_NR2_EEG.mat)";

/// ZuCo 2.0, as its recordings carry it: the lowering is ZuCo 1.0's.
pub const ZUCO2: Corpus = Corpus {
  dataset: DATASET,
  adapter: ADAPTER,
  adapter_version: ADAPTER_VERSION,
  eeg_rate_source: EEG_RATE_SOURCE,
  montage,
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

/// The montage of every ZuCo 2.0 EEG matrix: ZuCo 1.0's 105 channels, E2 to E124 and Cz, in microvolts.
///
/// Every channel's status is unknown: ZuCo 2.0's pipeline interpolated bad channels, and the results files do not
/// say which.
///
/// # Errors
///
/// [`IngestError::Vendored`] if the vendored table does not parse, which is a defect of the checkout.
///
/// # Examples
///
/// ```
/// let montage = the_data::zuco2::montage()?;
/// assert_eq!(montage.channels.len(), 105);
/// assert_eq!(montage.channels, the_data::zuco1::montage()?.channels, "the same cap and table");
/// assert_ne!(montage.name, the_data::zuco1::montage()?.name);
/// # Ok::<(), the_adapter::IngestError>(())
/// ```
pub fn montage() -> Result<Montage, IngestError> {
  Ok(Montage {
    name: MONTAGE_NAME.to_owned(),
    frame: Some(the_ir::Frame::HeadMetres),
    provenance: Some(PositionsProvenance::Template),
    positions_source: POSITIONS_SOURCE.to_owned(),
    reference: Some(REFERENCE.to_owned()),
    channels: table_channels()?,
  })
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
    id: DATASET.to_owned(),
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
