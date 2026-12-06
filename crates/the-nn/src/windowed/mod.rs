//! The windowed model: one fixed window of `T` samples per word slot, attention across the electrodes, a conformer
//! over time, then the encoder's word stack, pool and head.
//!
//! ```text
//! per word slot:  fit -> [C, T] -> SpatialMixer -> RawConformer (mean over time) -> Linear        [B * L, H]
//! per reading:    [B, L, H] -> rotary WordStack (key mask) -> AttentivePool -> Head                [B, d_e]
//! ```
//!
//! - Every word slot of a reading holds a tensor of `T` samples. A word's window is the first `T` samples of its
//!   first epoch in the reading: a longer epoch is cut, a shorter one is padded with zeros. A slot whose word was not
//!   fixated is a zero window, and so is every slot past the sentence's end.
//! - Nothing masks the time or the electrode axis: the zeros are inputs like any other, and the fit keeps them zero.
//!   So only the tensor's width is fixed, not its content: the length of each word's epoch is an input, carried by
//!   the number of trailing zeros. Under a view whose epochs have each fixation's own length the model can read gaze
//!   duration; a view of one onset window per word (the catalogue's `fixed` arm) removes it.
//! - The word axis is masked: a slot counts when it holds a word of the sentence that was fixated; in a sentence with
//!   no fixated word, every word of the sentence counts. A word's position is its index in the sentence.
//! - A masked key adds [`MASKED`](crate::blocks::MASKED) (-1e30) to its score, which absorbs any score of a practical
//!   size, so a query whose keys are all masked has equal scores and weighs every key equally. No encoded reading
//!   reaches it: the feed refuses a reading without words, and the word rule always counts a slot of a reading with
//!   words.
//! - In training the word stack drops attention weights `[B, heads, L, L]`, each element's draw keyed by its index in
//!   that row, so a reading's training pass depends on the slot count `L` its batch is padded to; every other dropout
//!   site is keyed by a window's epoch row or by a reading's row and slot. In evaluation a reading's vector does not
//!   depend on its batch.
//! - The harmonic code is computed in f64 under f64 activations and in f32 otherwise.
//! - A head count that does not divide a width is lowered to its largest divisor ([`largest_divisor`]: 8 asked over
//!   350 samples gives 7).
//! - It is tied to one channel count and one window: a montage or batch of another channel count is refused, and it
//!   cannot be moved to another montage or rate.
//!
//! With a brain front end ([`BrainFrontend`], `model.kind = "brainmodule"` in a recipe) the spatial mixer and the
//! conformer give way to position-conditioned spatial attention, a subject layer, dilated convolutions and an
//! attention pool over time, and the head decodes each word:
//!
//! ```text
//! per word slot:  fit -> [C, T] -> BrainFrontend                                               [B * L, d_w]
//! per reading:    [B, L, d_w] -> rotary WordStack (unless context is off) -> Head per slot        [B, L, d_e]
//! ```
//!
//! A recipe chooses it as a fixed-width arm beside the thought encoder: one tensor of `T` samples per word slot with
//! unmasked padding, attention across the electrodes and a conformer over time, against the encoder's masked windows;
//! run under `base` and `fixed` alike, on the same data, folds and loss.

mod attention;
mod batch;
mod brain;
mod conformer;
mod cost;
mod encoder;
mod mixer;
mod noise;
mod words;

pub use attention::Attention;
pub use batch::WindowedBatch;
pub use brain::{
  BRAIN_SITES, BrainFrontend, DilatedBlock, SpatialAttention, SubjectLayer, fourier_features, positions_2d,
};
pub use conformer::{ConformerLayer, ConformerStack, RawConformer};
pub use cost::{WindowedParams, WindowedWithText, brain_params};
pub use encoder::WindowedEncoder;
pub use mixer::{HarmonicEncoding, SpatialMixer};
pub use noise::{NOISE_SITE, noise_like};
pub use words::{Mlp, WordLayer, WordStack};

/// The errors of the `windowed` module.
///
/// # Examples
///
/// ```
/// use the_nn::windowed::WindowedError;
///
/// let error = WindowedError::Channels { what: "the batch", expected: 105, found: 7 };
///
/// assert_eq!(error.to_string(), "the windowed model is tied to 105 channels, but the batch has 7");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum WindowedError {
  /// A channel count other than the one the model is tied to.
  #[error("the windowed model is tied to {expected} channels, but {what} has {found}")]
  Channels {
    /// What brought the other count: the montage or the batch.
    what: &'static str,
    /// The model's channel count.
    expected: usize,
    /// The other count.
    found: usize,
  },

  /// A batch whose shape is not the windowed layout the model reads.
  #[error("the windowed batch's `{field}` has shape {found:?}, but the model reads {expected:?}")]
  Batch {
    /// The field.
    field: &'static str,
    /// The shape the model reads.
    expected: Vec<usize>,
    /// The batch's shape.
    found: Vec<usize>,
  },

  /// The model cannot be moved to another montage or rate: it is tied to one cap and one window.
  #[error(
    "the windowed model is tied to the cap and the window it was built for, so it cannot move to another montage or \
     rate"
  )]
  Rebase,
}

// Every attention asks for one head count; a width it does not divide runs the largest divisor below it instead,
// so the mixer over 350 samples runs 7 heads where 8 were asked.
/// The largest divisor of `value` that is at most `target`, and at least 1.
///
/// # Examples
///
/// ```
/// use the_nn::windowed::largest_divisor;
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
