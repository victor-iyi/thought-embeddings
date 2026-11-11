//! The ZuCo results-file family: what ZuCo 1.0 ([`crate::zuco1`]) and ZuCo 2.0 ([`crate::zuco2`]) share.
//!
//! Both corpora publish one `results<SUBJECT>_<TASK>.mat` file per subject and task on OSF, each holding the same
//! `sentenceData` schema: ZuCo 1.0 as MAT v5 with `single` samples, ZuCo 2.0 as MAT v7.3 (HDF5) with `double` ones.
//! Once a format reader has decoded a file into MAT values, everything here serves both: the L2 layout ([`layout`]),
//! its writer ([`L2Writer`]) and reader ([`L2File`]), the placement of fixation segments in sentence buffers
//! ([`place`]), the digest the parity check compares ([`digest()`]), the lowering into THE-IR ([`lower_file`]) and
//! one implementation of the engine's adapter traits for any corpus of the family ([`Corpus`]).
//!
//! L2 is the canonical form of one results file: lossless, generic, schema-driven, and digested.
//!
//! Every value of every field is kept in its MATLAB class, storage type and dims, with its presence (`missing`,
//! a zero-byte `[]`, or a value); NaNs are kept bit for bit. The files fall in three groups, each with its own
//! group hash for early cutoff: `samples/` (sentence EEG, own segments no sentence buffer holds, prefix slices
//! stored whole, eye tracking), `index/` (one row per sentence and per fixation slot; a slot's EEG is a verified
//! view into its own, the next or the previous sentence's buffer, and `alignment` says which), and `fields/` (the
//! whole value tree, one row per value, every non-sample value as a deduplicated block in one of two zstd frames,
//! a small one for text and one-element values and a bulk one for the rest, and `schema.json`).
//!
//! # Examples
//!
//! A one-sentence results file written with the MAT test writer, parsed into L2 as ZuCo 1.0 does, read back and
//! digested:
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
//!
//! let l2 = zuco::L2File::open(&l2_dir)?;
//! let nodes = l2.nodes()?;
//! let kinds = l2.kinds()?;
//! let texts: Vec<String> =
//!   nodes.iter().zip(kinds).filter_map(|(row, &kind)| l2.text(row, kind).transpose()).collect::<Result<_, _>>()?;
//! assert_eq!(texts, ["Hello there"]);
//!
//! let digest = zuco::digest(&l2, &Cancel::new())?;
//! assert_eq!(digest["sentenceData.content"].count, 1);
//! assert_eq!(digest["sentenceData.rawData"].count, 1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod adapter;
pub mod digest;
pub mod l2;
pub mod layout;
pub mod lower;
pub mod montage;
pub mod placement;
pub mod report;
pub mod writer;

use serde::{Deserialize, Serialize};

pub use adapter::{Corpus, Producers, ReadL2, Summary};
pub use digest::{DIGEST_SPEC, EMPTY_DIMS, digest};
pub use l2::L2File;
pub use layout::{EtKind, LAYOUT_VERSION, SegmentKind, Source};
pub use lower::lower_file;
pub use placement::{Bits, Placement, place};
pub use report::{BlockCounts, FieldCounts, FileReport, SampleCounts, SegmentCounts};
pub use writer::L2Writer;

/// The folder of a source folder that holds the results files (as the OSF projects and their zips lay them out).
pub const MATLAB_FILES: &str = "Matlab files";

/// A reading task of the ZuCo corpora; each corpus records a subset of them ([`Corpus::tasks`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Task {
  /// Normal reading of movie reviews, rated for sentiment (ZuCo 1.0 only).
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
  /// Every task, in ZuCo 1.0's own order (task 1, 2, 3).
  pub const ALL: [Self; 3] = [Self::Sr, Self::Nr, Self::Tsr];

  /// The task's name as it appears in file names (`SR`, `NR`, `TSR`), and as recordings carry it.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco::Task;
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
/// and the task one of [`Task::name`]'s, matched exactly (case included). Whether a corpus has that task is its own
/// question ([`Corpus::parse_name`]).
///
/// # Arguments
///
/// * `name` - a file name, without its folder.
///
/// # Examples
///
/// ```
/// use the_data::zuco::{Task, parse_name};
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
