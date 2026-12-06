//! The two maps around the stacks' pools: the word pool, which turns a window's tokens into one word vector, and the
//! head, which maps a sentence vector into the text encoder's width.

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::activation::gelu;
use burn::tensor::{Device, Tensor};

use super::Constants;
use crate::blocks::AttentivePool;
use crate::dropout::{DropCx, HashDropout};
use crate::error::NnError;
use crate::precision::{lin, linear_layer};

/// `[W, n, d_t] -> [W, d_w]`: an attentive pool over a window's valid tokens, then a map to the word width.
#[derive(Module, Debug)]
pub struct WordPool {
  /// The pool over tokens.
  pub(crate) pool: AttentivePool,
  /// The map from the temporal width to the word width.
  pub(crate) map: Linear,
}

impl WordPool {
  /// A pool over tokens of `width` and a map to `words`; parameters start at zero until
  /// [`init::fill`](crate::init::fill).
  #[must_use]
  pub fn new(width: usize, words: usize, device: &Device) -> Self {
    Self {
      pool: AttentivePool::new(width, device),
      map: linear_layer(width, words, device),
    }
  }

  /// `[W, d_w]`: the tokens `x` `[W, n, d_t]` pooled under the additive key mask `[W, 1, 1, n]`, then mapped. A
  /// window with no valid token pools to zeros, so its word vector is the map's bias.
  #[must_use]
  pub fn forward(&self, x: Tensor<3>, mask: &Tensor<4>) -> Tensor<2> {
    lin(&self.map, self.pool.forward(x, mask))
  }
}

/// `[B, d_w] -> [B, d_e]`: `Linear`, GELU, dropout, `Linear`, straight into the text encoder's width.
#[derive(Module, Debug)]
pub struct Head {
  /// The map out to the hidden width `p`.
  pub(crate) fc1: Linear,
  /// The map from the hidden width into the text width.
  pub(crate) fc2: Linear,
  /// Dropout on the hidden activations.
  pub(crate) drop: HashDropout,
}

impl Head {
  /// A head from `inputs` through `hidden` to `outputs`, dropping at `rate` at `site`; parameters start at zero until
  /// [`init::fill`](crate::init::fill).
  ///
  /// # Errors
  ///
  /// [`DropoutError::Rate`](crate::dropout::DropoutError::Rate) for a rate outside `[0, 1)`.
  pub fn new(
    inputs: usize,
    hidden: usize,
    outputs: usize,
    rate: f64,
    site: u32,
    device: &Device,
  ) -> Result<Self, NnError> {
    Ok(Self {
      fc1: linear_layer(inputs, hidden, device),
      fc2: linear_layer(hidden, outputs, device),
      drop: HashDropout::new(site, rate)?,
    })
  }

  /// `[B, d_e]`: the sentence vectors `x` `[B, d_w]`, mapped; the rows of `x` are the rows of `cx`.
  #[must_use]
  pub fn forward(&self, x: Tensor<2>, cx: &DropCx<'_>) -> Tensor<2> {
    self.forward_held(x, cx, &Constants::unheld())
  }

  /// [`forward`](Self::forward) with its dropout's element steps held by `constants`.
  pub(crate) fn forward_held(&self, x: Tensor<2>, cx: &DropCx<'_>, constants: &Constants) -> Tensor<2> {
    lin(
      &self.fc2,
      self.drop.forward_held(gelu(lin(&self.fc1, x)), cx, constants),
    )
  }
}
