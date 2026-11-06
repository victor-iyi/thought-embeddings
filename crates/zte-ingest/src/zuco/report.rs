//! `report.json`: deterministic counts for one file (sorted maps, no timings).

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
  /// Sentences whose `rawData` is a `105 x T` single matrix held in `samples/eeg.npy`.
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
  /// Rows of `samples/eeg_own.npy` (segment rows no sentence buffer holds).
  pub eeg_own_rows: u64,
  /// Rows of `samples/et.npy`.
  pub et_rows: u64,
  /// Rows of every `105 x T` single EEG segment, before deduplication against sentence buffers.
  pub segment_rows: u64,
}

impl SampleCounts {
  /// The fraction of segment rows served from sentence buffers instead of being stored again.
  #[must_use]
  pub fn dedup_fraction(&self) -> f64 {
    if self.segment_rows == 0 {
      return 0.0;
    }

    #[expect(clippy::cast_precision_loss, reason = "a ratio for display")]
    let fraction = 1.0 - self.eeg_own_rows as f64 / self.segment_rows as f64;
    fraction
  }
}

/// Fixation slots (sentence, word, cell index) by how their samples are stored.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentCounts {
  /// Slots: rows of `index/segments.npy`.
  pub slots: u64,
  /// Slots per EEG kind (`absent`, `slice`, `prefix_slice`, `own`, `other`).
  pub eeg: BTreeMap<String, u64>,
  /// Slots per eye-tracking kind (`absent`, `samples`, `other`).
  pub et: BTreeMap<String, u64>,
  /// EEG sample segments per alignment: `0`, `+1`, `-1` (the buffer's sentence minus the segment's), or `none`.
  pub alignment: BTreeMap<String, u64>,
  /// Sentences with at least one segment of each non-zero alignment, ascending.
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
