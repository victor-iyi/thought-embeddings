//! The thought encoder: windows of samples to word vectors, word vectors gathered into readings, readings to
//! sentence vectors in the text encoder's width.
//!
//! ```text
//! per tile:    fit -> MontageProjection -> Stem -> temporal RotaryStack -> WordPool      [W, d_w]
//! per step:    table = concat(word vectors of every tile) ++ one zero row                  [N + 1, d_w]
//!              x = table.select(0, place).reshape([B, L, d_w])
//!              word RotaryStack -> SentencePool -> Head                                    [B, d_e]
//! ```
//!
//! Temporal positions are times, not indices: token `t` sits at `t * s * 125 / rate_hz`, its token index at 500 Hz,
//! so a frame at another rate lands on the same scale. Word positions are the packed index `0, 1, 2 ..` of the words
//! that have EEG, never a word's index in its sentence.

mod constants;
mod pool;
mod projection;
mod stem;

use burn::module::Module;
use burn::tensor::{Bool, Device, FloatDType, Int, Tensor};

pub use constants::{Constants, MAX_HELD};
pub use pool::{Head, WordPool};
pub use projection::MontageProjection;
pub use stem::Stem;

use crate::batch::{FitOp, Tile};
use crate::blocks::{AttentivePool, RotaryStack, key_mask};
use crate::config::{EncoderConfig, HeadConfig};
use crate::dropout::DropCx;
use crate::error::NnError;
use crate::harmonics::MontageBasis;
use crate::precision::{float_dtype, reduce_dtype};

/// The errors of the `encoder` module.
///
/// # Examples
///
/// ```
/// use the_nn::encoder::EncoderError;
///
/// let error = EncoderError::Rate { rate_hz: 0.0 };
///
/// assert_eq!(error.to_string(), "the sample rate 0 Hz must be a finite number above zero");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum EncoderError {
  /// A montage basis made to another harmonic degree than the encoder's.
  #[error("the montage basis has harmonic degree {montage}, but the encoder is built for degree {config}")]
  Degree {
    /// The basis's degree.
    montage: u32,
    /// The encoder's degree.
    config: u32,
  },

  /// A sample rate that is not a finite number above zero.
  #[error("the sample rate {rate_hz} Hz must be a finite number above zero")]
  Rate {
    /// The rate given.
    rate_hz: f64,
  },

  /// A text width of zero.
  #[error("the text encoder's width must be at least 1")]
  TextDim,
}

// A stride-4 stem at 500 Hz makes 125 tokens a second, so a position is that stem's token index, and a frame at any
// other rate or stride lands on the same scale of time.
/// Temporal positions per second of recording.
pub const POSITIONS_PER_SECOND: f64 = 125.0;

/// The thought encoder: every module of a step from fitted samples to sentence vectors.
#[derive(Module, Debug)]
pub struct Encoder {
  /// Samples to spatial filters, from the montage's harmonics.
  pub projection: MontageProjection,
  /// The convolution over time into tokens.
  pub stem: Stem,
  /// Rotary blocks over the tokens of a window.
  pub temporal: RotaryStack,
  /// A window's tokens to one word vector.
  pub word_pool: WordPool,
  /// Rotary blocks over the words of a reading.
  pub words: RotaryStack,
  /// A reading's words to one sentence vector.
  pub sentence_pool: AttentivePool,
  /// The sentence vector into the text encoder's width.
  pub head: Head,
  /// The frame's sample rate, which sets the temporal positions.
  pub(crate) rate_hz: f64,
  /// The tables the forward uploads once per device and shape, shared by the encoder's clones.
  #[module(skip)]
  pub(crate) constants: Constants,
}

impl Encoder {
  /// The encoder `config` describes, over `montage` at `rate_hz`, into a text width of `text_dim`.
  ///
  /// Every parameter starts at Burn's zeros or ones; [`init::fill`](crate::init::fill) gives it its initial value.
  /// Dropout sites are numbered in order: the temporal stack's from 0, then the word stack's, then the head's.
  ///
  /// # Errors
  ///
  /// The errors of [`EncoderConfig::validate`]; [`EncoderError::Degree`] when `montage` was made to another degree,
  /// [`EncoderError::Rate`] for a rate that is not finite and above zero, [`EncoderError::TextDim`] for a text width
  /// of zero.
  pub fn new(
    config: &EncoderConfig,
    montage: &MontageBasis,
    rate_hz: f64,
    text_dim: usize,
    device: &Device,
  ) -> Result<Self, NnError> {
    config.validate()?;
    check_rate(rate_hz)?;

    if montage.degree != config.degree {
      return Err(
        EncoderError::Degree {
          montage: montage.degree,
          config: config.degree,
        }
        .into(),
      );
    }

    if text_dim == 0 {
      return Err(EncoderError::TextDim.into());
    }

    let temporal = config.temporal.width as usize;
    let words = config.words.width as usize;
    let filters = config.filters as usize;
    let kernel = config.temporal.kernel.unwrap_or_default() as usize;
    let stride = config.temporal.stride.unwrap_or_default() as usize;
    let word_sites = RotaryStack::sites(&config.temporal);
    let head_site = word_sites + RotaryStack::sites(&config.words);
    let HeadConfig::Plain { hidden } = config.head;

    Ok(Self {
      projection: MontageProjection::new(montage, filters, device),
      stem: Stem::new(filters, temporal, kernel, stride, device),
      temporal: RotaryStack::new(&config.temporal, config.dropout, 0, device)?,
      word_pool: WordPool::new(temporal, words, device),
      words: RotaryStack::new(&config.words, config.dropout, word_sites, device)?,
      sentence_pool: AttentivePool::new(words, device),
      head: Head::new(words, hidden as usize, text_dim, config.dropout, head_site, device)?,
      rate_hz,
      constants: Constants::new(),
    })
  }

  /// The same weights over another montage at another rate: only the basis and the positions change.
  ///
  /// The holder of [`constants`](Self::constants) stays: a positions table is keyed by its step, so the new rate
  /// builds its own.
  ///
  /// # Errors
  ///
  /// [`EncoderError::Degree`] when `montage` was made to another degree, [`EncoderError::Rate`] for a rate that is
  /// not finite and above zero.
  pub fn rebase(mut self, montage: &MontageBasis, rate_hz: f64) -> Result<Self, NnError> {
    check_rate(rate_hz)?;

    self.projection = self.projection.rebase(montage)?;
    self.rate_hz = rate_hz;

    Ok(self)
  }

  /// The frame's sample rate, in Hz.
  #[must_use]
  pub const fn rate_hz(&self) -> f64 {
    self.rate_hz
  }

  /// The holder of the tables the forward uploads once per device and shape.
  #[must_use]
  pub const fn constants(&self) -> &Constants {
    &self.constants
  }

  /// The encoder with `constants` holding its tables in place of its own holder.
  ///
  /// [`Constants::unheld`] makes the forward build every table at each use; the bits of the forward are the same.
  #[must_use]
  pub fn with_constants(mut self, constants: Constants) -> Self {
    self.constants = constants;

    self
  }

  /// `[C, K]`: the montage's spatial filters in `dtype`, made once per step and shared by its tiles.
  #[must_use]
  pub fn filters(&self, dtype: FloatDType) -> Tensor<2> {
    self.projection.filters(dtype)
  }

  /// `[W, d_w]`: the word vector of every window of `tile`, the fit applied on the device.
  #[must_use]
  pub fn words(&self, tile: &Tile, fit: &FitOp, cx: &DropCx<'_>) -> Tensor<2> {
    self.words_with(tile, fit, &self.filters(FloatDType::F32), cx)
  }

  /// [`words`](Self::words) with the step's filters made already.
  #[must_use]
  pub fn words_with(&self, tile: &Tile, fit: &FitOp, filters: &Tensor<2>, cx: &DropCx<'_>) -> Tensor<2> {
    self.windows(fit.forward(tile), tile.valid.clone(), fit.gain(tile), filters, cx)
  }

  /// `[W, d_w]`: the word vectors of fitted `samples` `[W, T, C]` with sample validity `valid` `[W, T]` and gains
  /// `gain` `[W]`, in the samples' dtype; `filters` must share it.
  ///
  /// A window with no valid sample is a padding window: its tokens are all masked, so it changes no other window,
  /// and its word vector is the word pool's bias.
  #[must_use]
  pub fn windows(
    &self,
    samples: Tensor<3>,
    valid: Tensor<2, Bool>,
    gain: Tensor<1>,
    filters: &Tensor<2>,
    cx: &DropCx<'_>,
  ) -> Tensor<2> {
    let dtype = float_dtype(&samples);
    let tokens = self.stem.forward(self.projection.forward(samples, filters, gain));
    let [windows, count, _] = tokens.dims();
    let mask = key_mask(self.stem.token_valid(valid, count));
    let positions = self.temporal_positions(windows, count, reduce_dtype(dtype), &tokens.device());
    let tokens = self
      .temporal
      .forward_held(tokens, &positions, &mask, cx, &self.constants);

    self.word_pool.forward(tokens, &mask)
  }

  /// `[W, n]`: the temporal position of every token, `t * s * 125 / rate_hz`, the same for every window.
  ///
  /// The `[n]` table is uploaded once per device and shape through [`constants`](Self::constants), then broadcast.
  #[must_use]
  pub fn temporal_positions(&self, windows: usize, tokens: usize, dtype: FloatDType, device: &Device) -> Tensor<2> {
    positions(&self.constants, windows, tokens, self.position_step(), dtype, device)
  }

  /// The temporal position one token moves by, `s * 125 / rate_hz`: the step the forward and the ONNX export share.
  pub(crate) fn position_step(&self) -> f64 {
    usize_f64(self.stem.stride) * POSITIONS_PER_SECOND / self.rate_hz
  }

  /// `[B, L]`: the position of every word slot, its packed index `0, 1, 2 ..`, the same for every reading.
  ///
  /// The `[L]` table is uploaded once per device and shape through [`constants`](Self::constants), then broadcast.
  #[must_use]
  pub fn word_positions(&self, rows: usize, words: usize, dtype: FloatDType, device: &Device) -> Tensor<2> {
    positions(&self.constants, rows, words, 1.0, dtype, device)
  }

  /// `[N + 1, d_w]`: the step's word table, the word vectors of every tile in order, then one zero row that every
  /// empty word slot points at.
  #[must_use]
  pub fn table(&self, words: Vec<Tensor<2>>) -> Tensor<2> {
    let width = self.word_pool.map.weight.dims()[1];
    let zero = match words.first() {
      Some(first) => Tensor::zeros([1, width], (&first.device(), first.dtype())),
      None => Tensor::zeros([1, width], &self.word_pool.map.weight.device()),
    };

    Tensor::cat([words, vec![zero]].concat(), 0)
  }

  /// `[B, d_e]`, not normalised: the sentence vectors of `rows` readings of `words` slots each.
  ///
  /// Slot `j` of reading `b` takes row `place[b * words + j]` of `table`, each real row exactly once (a gather, never
  /// a scatter); `word_mask` `[B, L]` marks the slots that hold a word, packed from slot 0, whose index is the
  /// word's position.
  #[must_use]
  pub fn sentences(
    &self,
    table: Tensor<2>,
    place: &Tensor<1, Int>,
    word_mask: &Tensor<2, Bool>,
    rows: usize,
    words: usize,
    cx: &DropCx<'_>,
  ) -> Tensor<2> {
    let [_, width] = table.dims();
    let dtype = float_dtype(&table);
    let device = table.device();
    let x = table.select(0, place.clone()).reshape([rows, words, width]);
    let mask = key_mask(word_mask.clone());
    let positions = self.word_positions(rows, words, reduce_dtype(dtype), &device);
    let x = self.words.forward_held(x, &positions, &mask, cx, &self.constants);

    self
      .head
      .forward_held(self.sentence_pool.forward(x, &mask), cx, &self.constants)
  }
}

/// `[rows, count]`: position `j * step` in every row, the one short table `constants` holds, broadcast (a view).
fn positions(
  constants: &Constants,
  rows: usize,
  count: usize,
  step: f64,
  dtype: FloatDType,
  device: &Device,
) -> Tensor<2> {
  constants
    .positions(count, step, dtype, device)
    .reshape([1, count])
    .expand([rows, count])
}

/// `Ok` for a rate that is finite and above zero.
fn check_rate(rate_hz: f64) -> Result<(), NnError> {
  if rate_hz.is_finite() && rate_hz > 0.0 {
    Ok(())
  } else {
    Err(EncoderError::Rate { rate_hz }.into())
  }
}

/// A count as an f64, exact for every count below 2^53.
#[expect(
  clippy::cast_precision_loss,
  reason = "token and word counts are far below 2^53, where f64 is exact"
)]
pub(super) const fn usize_f64(count: usize) -> f64 {
  count as f64
}

#[cfg(test)]
mod tests;
