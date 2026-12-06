//! The names of a Hugging Face BERT-family checkpoint, mapped onto [`BertFamily`](super::BertFamily)'s.

use burn::store::KeyRemapper;

use crate::TextError;

/// The checkpoint tensors a load may leave unused: the pooler (this encoder returns the last hidden state) and the
/// position-id buffer some checkpoints carry. `pooler.dense.` covers its weight and its bias.
pub const ALLOWED_UNUSED: [&str; 2] = ["pooler.dense.", "embeddings.position_ids"];

/// Whether a load may leave the checkpoint tensor `name` (after remapping) unused.
///
/// # Examples
///
/// ```
/// use the_text::bert::is_allowed_unused;
///
/// assert!(is_allowed_unused("pooler.dense.weight"));
/// assert!(is_allowed_unused("embeddings.position_ids"));
/// assert!(!is_allowed_unused("cls.predictions.bias"));
/// ```
#[must_use]
pub fn is_allowed_unused(name: &str) -> bool {
  name.starts_with(ALLOWED_UNUSED[0]) || name == ALLOWED_UNUSED[1]
}

/// The eight rules from `BertModel` and `XLMRobertaModel` names to this module's, an optional `bert.` or `roberta.`
/// prefix stripped first.
///
/// The layer norms' `weight` and `bias` become Burn's `gamma` and `beta`, and the linear weights are transposed, by
/// the adapter of the load, not here.
///
/// # Errors
///
/// [`TextError::Load`] if a rule is not a valid regular expression, which the fixed rules never are.
pub fn hf_remapper() -> Result<KeyRemapper, TextError> {
  KeyRemapper::from_patterns(vec![
    (r"^(?:bert|roberta)\.", ""),
    (
      r"^encoder\.layer\.(\d+)\.attention\.self\.(query|key|value)\.",
      "layers.$1.$2.",
    ),
    (
      r"^encoder\.layer\.(\d+)\.attention\.output\.dense\.",
      "layers.$1.attention_output.",
    ),
    (
      r"^encoder\.layer\.(\d+)\.attention\.output\.LayerNorm\.",
      "layers.$1.attention_norm.",
    ),
    (
      r"^encoder\.layer\.(\d+)\.intermediate\.dense\.",
      "layers.$1.intermediate.",
    ),
    (r"^encoder\.layer\.(\d+)\.output\.dense\.", "layers.$1.output."),
    (r"^encoder\.layer\.(\d+)\.output\.LayerNorm\.", "layers.$1.output_norm."),
    (r"^embeddings\.LayerNorm\.", "embeddings.layer_norm."),
  ])
  .map_err(|error| TextError::Load {
    path: "remapper".into(),
    reason: error.to_string(),
  })
}
