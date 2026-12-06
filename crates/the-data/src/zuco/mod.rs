//! The ZuCo results-file family: what ZuCo 1.0 ([`crate::zuco1`]) and ZuCo 2.0 ([`crate::zuco2`]) share.
//!
//! Both corpora publish one `results<SUBJECT>_<TASK>.mat` file per subject and task on OSF. Every file holds the same
//! `sentenceData` schema: ZuCo 1.0 as MAT v5 with `single` samples, ZuCo 2.0 as MAT v7.3 (HDF5) with `double` ones.
//! Once a format reader has decoded a file into MAT values, everything here serves both corpora:
//!
//! - [`layout`]: the L2 layout, with its writer [`L2Writer`] and its reader [`L2File`];
//! - [`place`]: where a fixation's EEG segment already lies in a sentence buffer;
//! - [`digest()`]: the digest the parity check compares;
//! - [`lower_file`]: the lowering into THE-IR;
//! - [`check_recording`]: the check of a lowered recording against its L2;
//! - [`Corpus`]: one implementation of the engine's adapter traits for any corpus of the family.
//!
//! # L2
//!
//! L2 is the canonical form of one results file: lossless, generic, schema-driven, and digested. Every value of every
//! field keeps its MATLAB class, storage type and dims, and its presence (`missing`, a zero-byte `[]`, or a value).
//! NaNs are kept bit for bit.
//!
//! The files fall in three groups. Each group has its own group hash, for early cutoff:
//!
//! - `samples/`: sentence EEG, own segments (which no sentence buffer holds), prefix slices stored whole, and eye
//!   tracking.
//! - `index/`: one row per sentence and one per fixation slot. A slot's EEG is a verified view into its own, the next
//!   or the previous sentence's buffer; `alignment` says which.
//! - `fields/`: the whole value tree, one row per value, and `schema.json`. Every non-sample value is a deduplicated
//!   block in one of two zstd frames: a small one for text and one-element values, a bulk one for the rest.
//!
//! # Examples
//!
//! A one-sentence results file written with the MAT test writer, parsed into L2 as ZuCo 1.0 does, read back and
//! digested:
//!
//! ```
//! use the_data::zuco;
//! use the_data::zuco::testing::{one_sentence, results_file};
//! use the_data::zuco1::ZUCO1;
//!
//! let work = tempfile::tempdir()?;
//! let source = work.path().join("resultsZAB_NR.mat");
//! std::fs::write(&source, results_file(&ZUCO1, &one_sentence("Hello there", 2))?)?;
//!
//! let report = ZUCO1.parse_file(&source, &work.path().join("l2"))?;
//! assert_eq!((report.sentences, report.sentences_with_raw, report.samples.eeg_rows), (1, 1, 2));
//!
//! let l2 = zuco::L2File::open(work.path().join("l2"))?;
//!
//! let texts: Vec<String> = l2
//!   .nodes()
//!   .iter()
//!   .zip(l2.kinds())
//!   .filter_map(|(row, &kind)| l2.text(row, kind).transpose())
//!   .collect::<Result<_, _>>()?;
//!
//! assert_eq!(texts, ["Hello there"]);
//!
//! let digest = zuco::digest(&l2, &the_store::Cancel::new())?;
//! assert_eq!(digest["sentenceData.content"].count, 1);
//! assert_eq!(digest["sentenceData.rawData"].count, 1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod adapter;
pub mod check;
pub mod digest;
pub mod l2;
pub mod layout;
pub mod lower;
pub mod montage;
pub mod placement;
pub mod report;
#[cfg(feature = "testing")]
pub mod testing;
pub mod writer;

use serde::{Deserialize, Serialize};
use the_store::Closed;

pub use adapter::{Bytes, Corpus, Producers, ReadL2, ReadOrder, Summary};
pub use check::{CHECK_FILE, CHECK_KIND, CHECK_VERSION, Tally, check_recipe, check_recording, checked};
pub use digest::{DIGEST_SPEC, EMPTY_DIMS, digest};
pub use l2::L2File;
pub use layout::{EtKind, LAYOUT_VERSION, SegmentKind, Source};
pub use lower::lower_file;
pub use placement::{Bits, Placement, RowIndex, place, place_indexed};
pub use report::{BlockCounts, FieldCounts, FileReport, SampleCounts, SegmentCounts};
pub use writer::{L2Writer, Written};

/// The folder of a source folder that holds the results files (as the OSF projects and their zips lay them out).
pub const MATLAB_FILES: &str = "Matlab files";

/// A reading task of the ZuCo corpora; each corpus records a subset of them ([`Corpus::tasks`]).
///
/// [`ALL`](Self::ALL) is ZuCo 1.0's own order (task 1, 2, 3); a task's name is how file names spell it, and how
/// recordings carry it.
///
/// # Examples
///
/// ```
/// use the_data::zuco::Task;
///
/// assert_eq!(Task::Tsr.name(), "TSR");
/// assert_eq!("NR".parse::<Task>()?, Task::Nr);
/// # Ok::<(), the_store::UnknownName>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Closed)]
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

/// The subject and task a results file name stands for, or `None` for any other name.
///
/// A results file is named `results<SUBJECT>_<TASK>.mat`. The subject is one or more ASCII letters or digits. The task
/// is one of [`Task::name`]'s, matched exactly (case included). `name` is a bare file name, without its folder.
/// Whether a corpus has that task is its own question ([`Corpus::parse_name`]).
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
  let task = Task::from_name(task)?;
  let valid = !subject.is_empty() && subject.chars().all(|c| c.is_ascii_alphanumeric());

  valid.then(|| (subject.to_owned(), task))
}

// Rows, offsets, ids and ordinals of one file stay far below 2^31; saturating keeps a broken file from wrapping
// silently.
/// A row, id, count or ordinal of one file as a `u32`, saturating.
pub(crate) fn dense(value: usize) -> u32 {
  u32::try_from(value).unwrap_or(u32::MAX)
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
  fn the_stored_names_of_every_closed_set_are_unchanged() -> Result<(), serde_json::Error> {
    use super::layout::{EtKind, Frame, SegmentKind, Source};

    assert_eq!(serde_json::to_string(&Task::ALL)?, r#"["SR","NR","TSR"]"#);
    assert_eq!(
      serde_json::to_string(&Source::ALL)?,
      r#"["none","block","sentence","segment","et"]"#
    );
    assert_eq!(serde_json::to_string(&Frame::ALL)?, r#"["bulk","small"]"#);
    assert_eq!(serde_json::to_string(&EtKind::ALL)?, r#"["absent","samples","other"]"#);
    assert_eq!(
      serde_json::to_string(&SegmentKind::ALL)?,
      r#"["absent","slice","prefix_slice","own","other"]"#
    );

    assert_eq!(
      Source::ALL.map(|source| source as u8),
      [0, 1, 2, 3, 4],
      "the stored column codes"
    );
    assert_eq!(Frame::ALL.map(|frame| frame as u8), [0, 1]);
    assert_eq!(SegmentKind::ALL.map(|kind| kind as u8), [0, 1, 2, 3, 4]);
    assert_eq!(EtKind::ALL.map(|kind| kind as u8), [0, 1, 2]);

    Ok(())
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
