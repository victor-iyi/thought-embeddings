//! The Python-equivalent arm: the architecture of the Python system's raw-conformer flagship, ported module by
//! module so one of its checkpoints loads and runs here.
//!
//! ```text
//! per word slot:  fit -> [C, T] -> SpatialMixer -> RawConformer (mean over time) -> Linear        [B * L, H]
//! per reading:    [B, L, H] -> rotary WordStack (key mask) -> AttentivePool -> Head                [B, d_e]
//! ```
//!
//! It carries the Python model's confounds on purpose: one fixed window of `T` samples per word slot, zero for a word
//! that was not fixated and past a window's end, no mask on the time or the electrode axis, and every slot of the
//! sentence as a word position. Only the word axis is masked, as Python masked it: a slot counts when it holds a word
//! of the sentence that was fixated, or, for a sentence with no fixated word, when it holds a word at all.

mod attention;
mod batch;
mod conformer;
mod cost;
mod encoder;
mod import;
mod mixer;
mod words;

pub use attention::Attention;
pub use batch::LegacyBatch;
pub use conformer::{ConformerLayer, ConformerStack, RawConformer};
pub use cost::{LegacyParams, LegacyWithText};
pub use encoder::LegacyEncoder;
pub use import::{UNUSED_BUFFERS, import_zte};
pub use mixer::{HarmonicEncoding, SpatialMixer};
pub use words::{Mlp, WordLayer, WordStack};

/// The errors of the `legacy` module.
#[derive(Debug, thiserror::Error)]
pub enum LegacyError {
  /// A channel count other than the one the arm, or the checkpoint, is tied to.
  #[error("the Python-equivalent arm is tied to {expected} channels; {what} has {found}")]
  Channels {
    /// What brought the other count: the montage, the batch or the checkpoint.
    what: &'static str,
    /// The arm's channel count.
    expected: usize,
    /// The other count.
    found: usize,
  },

  /// A batch whose shape is not the fixed layout the arm reads.
  #[error("a legacy batch's `{field}` is {found:?}, not {expected:?}")]
  Batch {
    /// The field.
    field: &'static str,
    /// The shape the arm reads.
    expected: Vec<usize>,
    /// The batch's shape.
    found: Vec<usize>,
  },

  /// The arm cannot be moved to another montage or rate: it is tied to one cap and one window.
  #[error("the Python-equivalent arm is tied to the cap and the window it was built for and cannot be rebased")]
  Rebase,

  /// A checkpoint of another architecture than the arm's.
  #[error("{path}: the checkpoint's `{field}` is {found}, but the arm takes {expected}")]
  Architecture {
    /// The checkpoint.
    path: std::path::PathBuf,
    /// The field of its configuration.
    field: &'static str,
    /// Its value there.
    found: String,
    /// The value the arm takes.
    expected: String,
  },

  /// A checkpoint that cannot be read, or whose tensors do not fit the arm.
  #[error("{path}: {reason}")]
  Checkpoint {
    /// The checkpoint.
    path: std::path::PathBuf,
    /// What went wrong.
    reason: String,
  },
}

// The Python model asks every attention for the same number of heads and shrinks it to a divisor of each width, so
// the mixer over 350 samples runs 7 heads where 8 were asked.
/// The largest divisor of `value` that is at most `target`, and at least 1.
///
/// # Examples
///
/// ```
/// use the_nn::legacy::largest_divisor;
///
/// assert_eq!(largest_divisor(350, 8), 7);
/// assert_eq!(largest_divisor(40, 8), 8);
/// assert_eq!(largest_divisor(7, 4), 1);
/// ```
#[must_use]
pub fn largest_divisor(value: usize, target: usize) -> usize {
  (1..=target.min(value))
    .rev()
    .find(|heads| value.is_multiple_of(*heads))
    .unwrap_or(1)
}
