//! The hidden state after the first `n` layers of a [`BertFamily`]: what a middle-layer target reads.

use burn::tensor::{Int, Tensor};

use super::BertFamily;

impl BertFamily {
  /// The number of transformer layers.
  #[must_use]
  pub const fn depth(&self) -> usize {
    self.layers.len()
  }

  /// The hidden state `[batch, seq, width]` after the first `layers` layers (all of them when `layers` is at least
  /// [`depth`](Self::depth); the embeddings alone at 0); `mask` is 1 for a real token and 0 for padding.
  ///
  /// At `layers = depth()` it is [`forward`](Self::forward)'s output.
  #[must_use]
  pub fn forward_upto(
    &self,
    ids: Tensor<2, Int>,
    mask: Tensor<2, Int>,
    types: Tensor<2, Int>,
    layers: usize,
  ) -> Tensor<3> {
    let [rows, seq] = ids.dims();
    let device = ids.device();

    let positions = match self.positions {
      super::Positions::Absolute => Tensor::<1, Int>::arange(0..i64::try_from(seq).unwrap_or(i64::MAX), &device)
        .unsqueeze_dim::<2>(0)
        .expand([rows, seq]),
      super::Positions::PaddingOffset { pad } => {
        let real = ids.clone().not_equal_elem(pad).int();

        real.clone().cumsum(1) * real + pad
      }
    };

    let mut hidden = self.embeddings.forward(ids, positions, types);
    let pad = self.attention_pad(mask, rows, seq);

    for layer in self.layers.iter().take(layers) {
      hidden = layer.forward(hidden, pad.clone(), self.heads, self.defect);
    }

    hidden
  }
}
