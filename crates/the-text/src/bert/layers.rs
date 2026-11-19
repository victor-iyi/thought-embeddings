//! The two building blocks of [`BertFamily`](super::BertFamily): the embeddings and one post-norm layer.

use burn::module::Module;
use burn::nn::{Embedding, LayerNorm, Linear};
use burn::tensor::{Bool, Int, Tensor, activation};

use super::Defect;

// A large finite negative rather than `-inf`: a row whose keys are all masked then softmaxes to a uniform row
// instead of NaN, and every row with a real key gets the softmax Hugging Face's `finfo.min` gives.
/// What a masked attention score is set to before the softmax.
const MASKED_SCORE: f64 = -1.0e30;

/// Word, position and token-type embeddings, summed, then a layer norm.
#[derive(Module, Debug)]
#[expect(
  clippy::struct_field_names,
  reason = "the names are the checkpoint's, which the remapper keeps"
)]
pub(super) struct Embeddings {
  /// One vector per token id.
  pub(super) word_embeddings: Embedding,
  /// One vector per position.
  pub(super) position_embeddings: Embedding,
  /// One vector per token type.
  pub(super) token_type_embeddings: Embedding,
  /// The norm over their sum.
  pub(super) layer_norm: LayerNorm,
}

impl Embeddings {
  /// The embedded input `[batch, seq, width]`.
  pub(super) fn forward(&self, ids: Tensor<2, Int>, positions: Tensor<2, Int>, types: Tensor<2, Int>) -> Tensor<3> {
    let sum = self.word_embeddings.forward(ids)
      + self.position_embeddings.forward(positions)
      + self.token_type_embeddings.forward(types);

    self.layer_norm.forward(sum)
  }
}

/// One post-norm transformer layer: self-attention, residual, norm; feed-forward with GELU, residual, norm.
#[derive(Module, Debug)]
pub(super) struct Layer {
  /// The query projection.
  pub(super) query: Linear,
  /// The key projection.
  pub(super) key: Linear,
  /// The value projection.
  pub(super) value: Linear,
  /// The projection of the attended values.
  pub(super) attention_output: Linear,
  /// The norm after attention.
  pub(super) attention_norm: LayerNorm,
  /// The feed-forward block's first projection.
  pub(super) intermediate: Linear,
  /// The feed-forward block's second projection.
  pub(super) output: Linear,
  /// The norm after the feed-forward block.
  pub(super) output_norm: LayerNorm,
}

impl Layer {
  /// The layer applied to `x` `[batch, seq, width]`; `pad` marks the keys no query attends to.
  pub(super) fn forward(&self, x: Tensor<3>, pad: Tensor<4, Bool>, heads: usize, defect: Defect) -> Tensor<3> {
    let [rows, seq, width] = x.dims();
    let head = width / heads;
    let split = |t: Tensor<3>| t.reshape([rows, seq, heads, head]).swap_dims(1, 2);

    let query = split(self.query.forward(x.clone()));
    let key = split(self.key.forward(x.clone()));
    let value = split(self.value.forward(x.clone()));

    #[expect(
      clippy::cast_precision_loss,
      reason = "a head's width is small, so it is exact in f64"
    )]
    let scale = (head as f64).sqrt();
    let scores = query.matmul(key.swap_dims(2, 3)) / scale;
    let probabilities = activation::softmax(scores.mask_fill(pad, MASKED_SCORE), 3);
    let context = probabilities.matmul(value).swap_dims(1, 2).reshape([rows, seq, width]);

    let attended = self.attention_norm.forward(self.attention_output.forward(context) + x);
    let inner = self.intermediate.forward(attended.clone());
    let activated = if defect == Defect::TanhGelu {
      activation::gelu_approximate(inner)
    } else {
      activation::gelu(inner)
    };

    self.output_norm.forward(self.output.forward(activated) + attended)
  }
}
