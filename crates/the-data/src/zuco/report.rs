//! `report.json`: deterministic counts for one file (sorted maps, no timings).
//!
//! The [`L2Writer`](super::L2Writer) gathers a [`FileReport`] while it writes and stores it as `report.json`;
//! [`L2File::report`](super::L2File::report) reads it back, and the adapter's source index keeps its counts. Two
//! parses of the same file give byte-identical reports.
//!
//! # Examples
//!
//! ```
//! use the_data::zuco::{FileReport, SampleCounts};
//!
//! let report = FileReport {
//!   sentences: 2,
//!   samples: SampleCounts { eeg_rows: 40, segment_rows: 10, eeg_own_rows: 2, ..SampleCounts::default() },
//!   ..FileReport::default()
//! };
//! let json = serde_json::to_string(&report)?;
//! let back: FileReport = serde_json::from_str(&json)?;
//! assert_eq!(back, report);
//! assert_eq!(back.samples.dedup_fraction(), 0.8);
//! # Ok::<(), serde_json::Error>(())
//! ```

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Counts for one file's L2 artifact.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileReport {
  /// The layout version the artifact was written with.
  pub layout: u32,
  /// The root variable.
  pub variable: String,
  /// Sentences (root struct elements).
  pub sentences: u64,
  /// Sentences whose `rawData` is a `105 x T` matrix of the file's precision, held in `samples/eeg.npy`.
  pub sentences_with_raw: u64,
  /// Elements of every `word` struct array.
  pub words: u64,
  /// Values in the fields index (every value of the tree, containers included).
  pub values: u64,
  /// Sample rows.
  pub samples: SampleCounts,
  /// Fixation slots by storage kind and alignment.
  pub segments: SegmentCounts,
  /// Generic value blocks before and after deduplication.
  pub blocks: BlockCounts,
  /// Presence, NaN and text counts per path pattern.
  pub fields: BTreeMap<String, FieldCounts>,
}

/// Rows of the sample files and of the segments they hold.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampleCounts {
  /// Rows of `samples/eeg.npy` (sentence buffers).
  pub eeg_rows: u64,
  /// Rows of `samples/eeg_own.npy`: every own segment's (rows no sentence buffer holds).
  pub eeg_own_rows: u64,
  /// Rows of `samples/eeg_prefix.npy`: every prefix slice's, whole (its head repeats the end of a sentence buffer).
  #[serde(default)]
  pub eeg_prefix_rows: u64,
  /// Rows of `samples/et.npy`.
  pub et_rows: u64,
  /// Rows of every `105 x T` EEG segment of the file's precision, before deduplication against sentence buffers.
  pub segment_rows: u64,
}

impl SampleCounts {
  /// The fraction of segment rows served from sentence buffers instead of being stored again: own segments and
  /// whole prefix slices count as stored.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco::SampleCounts;
  ///
  /// let counts = SampleCounts { eeg_own_rows: 3, eeg_prefix_rows: 5, segment_rows: 16, ..SampleCounts::default() };
  /// assert_eq!(counts.dedup_fraction(), 0.5);
  /// assert_eq!(SampleCounts::default().dedup_fraction(), 0.0);
  /// ```
  #[must_use]
  pub fn dedup_fraction(&self) -> f64 {
    if self.segment_rows == 0 {
      return 0.0;
    }

    #[expect(clippy::cast_precision_loss, reason = "a ratio for display")]
    let fraction = 1.0 - (self.eeg_own_rows + self.eeg_prefix_rows) as f64 / self.segment_rows as f64;

    fraction
  }
}

/// Fixation slots (sentence, word, cell index) by how their samples are stored.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentCounts {
  /// Slots: rows of `index/segments.npy`.
  pub slots: u64,
  /// Slots per EEG kind, by [`SegmentKind::name`](super::SegmentKind::name) (`absent`, `slice`, `prefix_slice`,
  /// `own`, `other`); a kind no slot has is left out.
  pub eeg: BTreeMap<String, u64>,
  /// Slots per eye-tracking kind, by [`EtKind::name`](super::EtKind::name) (`absent`, `samples`, `other`); a kind no
  /// slot has is left out.
  pub et: BTreeMap<String, u64>,
  /// EEG sample segments per alignment: `0`, `+1`, `-1` (the buffer's sentence minus the segment's), or `none`.
  pub alignment: BTreeMap<String, u64>,
  /// Sentences with at least one segment of each non-zero alignment (`+1`, `-1`), by alignment, ascending.
  pub shifted_sentences: BTreeMap<String, Vec<u64>>,
}

/// Generic value blocks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockCounts {
  /// Values stored as blocks (a complex value's imaginary part counts as a second).
  pub values: u64,
  /// Their bytes before deduplication.
  pub bytes: u64,
  /// Unique blocks.
  pub unique: u64,
  /// Unique bytes, before zstd.
  pub unique_bytes: u64,
  /// The part of `unique_bytes` in the small frame (`fields/small.zst`): what a reader of text and scalars inflates.
  #[serde(default)]
  pub small_unique_bytes: u64,
}

/// Counts for one path pattern.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldCounts {
  /// Values with at least one element.
  pub present: u64,
  /// Values of a class with zero elements.
  pub zero: u64,
  /// Zero-byte `[]` values.
  pub empty: u64,
  /// Struct elements of the parent pattern lacking this field.
  pub missing: u64,
  /// NaN values.
  pub nan: u64,
  /// Values holding at least one NaN.
  pub with_nan: u64,
  /// Char values with a code unit above 0x7F.
  pub non_ascii: u64,
  /// Char values holding U+FFFD.
  pub replacement: u64,
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn own_rows_and_whole_prefix_slices_count_as_stored_and_no_segments_dedup_nothing() {
    let counts = SampleCounts {
      eeg_rows: 100,
      eeg_own_rows: 3,
      eeg_prefix_rows: 4,
      et_rows: 0,
      segment_rows: 12,
    };

    assert!((counts.dedup_fraction() - 5.0 / 12.0).abs() < 1e-12);
    assert_eq!(SampleCounts::default().dedup_fraction(), 0.0);

    let all_stored = SampleCounts {
      eeg_own_rows: 12,
      segment_rows: 12,
      ..SampleCounts::default()
    };

    assert_eq!(all_stored.dedup_fraction(), 0.0);
  }

  #[test]
  fn counts_without_the_layout_2_fields_read_them_as_zero() -> Result<(), serde_json::Error> {
    let samples: SampleCounts =
      serde_json::from_str(r#"{"eeg_rows": 1, "eeg_own_rows": 2, "et_rows": 3, "segment_rows": 4}"#)?;

    assert_eq!(samples.eeg_prefix_rows, 0);

    let blocks: BlockCounts = serde_json::from_str(r#"{"values": 1, "bytes": 2, "unique": 1, "unique_bytes": 2}"#)?;
    assert_eq!(blocks.small_unique_bytes, 0);

    Ok(())
  }
}
