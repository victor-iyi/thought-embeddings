//! The `zuco` submodule: the layout constants of the L2 artifacts the ZuCo results-file family (ZuCo 1.0 and ZuCo 2.0)
//! shares, which `thought_embeddings.data.zuco` indexes its NumPy maps by.

use pyo3::prelude::*;

/// The ZuCo corpora's native parse: the layout of their L2 artifacts, which the NumPy readers map without copying.
///
/// ZuCo 1.0 and ZuCo 2.0 share one layout; a file's sample columns hold its own precision, float32 for ZuCo 1.0 and
/// float64 for ZuCo 2.0.
#[pymodule(submodule, module = "_native", gil_used = false)]
pub(crate) mod zuco {
  use the::data::zuco::layout::{self, EtKind, SegmentKind, segment, sentence};

  /// A reading task: `'SR'` sentiment (ZuCo 1.0 only), `'NR'` natural reading, `'TSR'` task-specific (relation)
  /// reading.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Task: crate::choice::Alias<the::data::zuco::Task> = crate::choice::Alias::NEW;
  /// How a fixation's EEG is stored; see `L2File.segment_eeg`.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const SegmentKind: crate::choice::Alias<SegmentKind> = crate::choice::Alias::NEW;
  /// How a fixation's eye tracking is stored; see `L2File.segment_et`.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const EtKind: crate::choice::Alias<EtKind> = crate::choice::Alias::NEW;

  /// The ids of the datasets whose native parse is this layout, in the order they were added.
  #[pymodule_export]
  const DATASETS: [&str; 2] = [the::data::zuco1::DATASET, the::data::zuco2::DATASET];

  /// Sentence EEG, `(rows, EEG_CHANNELS)` in the file's precision, time-major, every sentence's `rawData` in order.
  #[pymodule_export]
  const EEG_PATH: &str = layout::EEG;
  /// Own segments' EEG, which no sentence buffer holds, `(rows, EEG_CHANNELS)` in the file's precision.
  #[pymodule_export]
  const EEG_OWN_PATH: &str = layout::EEG_OWN;
  /// Prefix slices, each stored whole (head and tail), `(rows, EEG_CHANNELS)` in the file's precision.
  #[pymodule_export]
  const EEG_PREFIX_PATH: &str = layout::EEG_PREFIX;
  /// Eye tracking, `(rows, ET_CHANNELS)` in the file's precision: time (ms), gaze x, gaze y, pupil.
  #[pymodule_export]
  const ET_PATH: &str = layout::ET;
  /// One row per sentence, `(sentences, len(SENTENCE_COLUMNS))` uint64, columns `SENTENCE_COLUMNS`.
  #[pymodule_export]
  const SENTENCES_PATH: &str = layout::SENTENCES;
  /// One row per fixation slot, `(segments, len(SEGMENT_COLUMNS))` int64, columns `SEGMENT_COLUMNS`.
  #[pymodule_export]
  const SEGMENTS_PATH: &str = layout::SEGMENTS;
  /// EEG channels: the second dimension of every EEG array.
  #[pymodule_export]
  const EEG_CHANNELS: usize = layout::EEG_CHANNELS;
  /// Eye-tracking channels: the second dimension of the eye-tracking array.
  #[pymodule_export]
  const ET_CHANNELS: usize = layout::ET_CHANNELS;
  /// The L2 layout version these constants describe.
  #[pymodule_export]
  const LAYOUT_VERSION: u32 = layout::LAYOUT_VERSION;
  /// Column names of the sentence table.
  #[pymodule_export]
  const SENTENCE_COLUMNS: [&str; sentence::WIDTH] = sentence::NAMES;
  /// Column names of the segment table.
  #[pymodule_export]
  const SEGMENT_COLUMNS: [&str; segment::WIDTH] = segment::NAMES;
  /// EEG segment kinds by code: `absent`, `slice`, `prefix_slice`, `own`, `other`.
  #[pymodule_export]
  const SEGMENT_KINDS: crate::choice::Names<SegmentKind> = crate::choice::Names::ALL;
  /// Eye-tracking segment kinds by code: `absent`, `samples`, `other`.
  #[pymodule_export]
  const ET_KINDS: crate::choice::Names<EtKind> = crate::choice::Names::ALL;
}
