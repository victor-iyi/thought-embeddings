//! The BERT-family encoder, [`BertFamily`]: one module built from a Hugging Face `config.json` alone.
//!
//! BERT, `RoBERTa` and `XLM-RoBERTa` differ, for an encoder that returns the last hidden state, only in how position
//! ids are made: from 0 for BERT, from the pad id plus one over the real tokens for the `RoBERTa` family. Every size,
//! the layer-norm epsilon, the pad id and the number of token types are read from the file and never defaulted; a
//! `hidden_act` other than exact `gelu` and a position embedding other than `absolute` are refused.
//!
//! The architecture follows `tracel-ai/models`' `bert-burn` (MIT or Apache-2.0), written again here so that its
//! regex and Hub dependencies stay out.

mod layers;
mod remap;
mod upto;

use std::path::Path;

use burn::module::Module;
use burn::nn::{EmbeddingConfig, Initializer, LayerNormConfig, LinearConfig};
use burn::tensor::{Bool, Device, Int, Tensor};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use the_store::Closed;

use crate::TextError;
use layers::{Embeddings, Layer};

pub use remap::{ALLOWED_UNUSED, hf_remapper, is_allowed_unused};

/// How position ids are made from input ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Positions {
  /// BERT: `0..seq` on every row.
  Absolute,
  /// `RoBERTa` and `XLM-R`: `cumsum(ids != pad) * (ids != pad) + pad`, so real tokens start at `pad + 1`.
  PaddingOffset {
    /// The pad id.
    pad: i64,
  },
}

/// A deliberate defect, for the negative controls that show a parity check fails when it should.
///
/// Each is a mistake a port of this encoder could plausibly make; the parity gate and the CI test build the module
/// once with each and require the reference to be missed by far more than the tolerance.
///
/// Its name (`tanh_gelu`, ...) is the one a parity record gives the control.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Defect {
  /// The encoder as the reference defines it.
  #[default]
  None,
  /// The tanh approximation of GELU instead of the exact one.
  TanhGelu,
  /// The other common layer-norm epsilon (`1e-5` for `1e-12`, and the reverse).
  SwappedEpsilon,
  /// Attention to the padding instead of the real tokens.
  InvertedMask,
  /// No attention mask at all.
  NoMask,
}

impl Defect {
  /// The four defects, in the order the controls run.
  pub const CONTROLS: [Self; 4] = [Self::TanhGelu, Self::SwappedEpsilon, Self::InvertedMask, Self::NoMask];
}

/// The models of the BERT family, by the `model_type` their `config.json` names.
///
/// # Examples
///
/// ```
/// use the_text::ModelType;
///
/// assert_eq!(ModelType::NAMES, ["bert", "roberta", "xlm-roberta"]);
/// assert_eq!(ModelType::from_name("gpt2"), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Closed)]
#[closed(rename_all = "kebab-case")]
pub enum ModelType {
  /// BERT: absolute positions.
  Bert,
  /// `RoBERTa`: positions after the pad id.
  Roberta,
  /// `XLM-R`: positions after the pad id.
  XlmRoberta,
}

impl ModelType {
  /// How this model numbers positions, given its pad id.
  #[must_use]
  pub const fn positions(self, pad: i64) -> Positions {
    match self {
      Self::Bert => Positions::Absolute,
      Self::Roberta | Self::XlmRoberta => Positions::PaddingOffset { pad },
    }
  }
}

/// Everything the forward pass reads from `config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct BertFamilyConfig {
  /// `bert`, `roberta` or `xlm-roberta`.
  pub model_type: ModelType,
  /// The number of token ids.
  pub vocab_size: usize,
  /// The width of every hidden state.
  pub hidden_size: usize,
  /// The number of layers.
  pub num_hidden_layers: usize,
  /// The number of attention heads; it divides `hidden_size`.
  pub num_attention_heads: usize,
  /// The width of the feed-forward block.
  pub intermediate_size: usize,
  /// The number of position embeddings.
  pub max_position_embeddings: usize,
  /// The number of token types.
  pub type_vocab_size: usize,
  /// The layer-norm epsilon.
  pub layer_norm_eps: f64,
  /// The pad id.
  pub pad_token_id: i64,
  /// How position ids are made.
  pub positions: Positions,
}

impl BertFamilyConfig {
  /// Reads a Hugging Face `config.json`.
  ///
  /// # Errors
  ///
  /// [`TextError::Io`] or [`TextError::Json`] when the file does not read, and [`TextError::Config`] as
  /// [`BertFamilyConfig::from_value`] says.
  pub fn from_file(path: &Path) -> Result<Self, TextError> {
    let bytes = std::fs::read(path).map_err(|source| TextError::io(path, source))?;
    let value: Value = serde_json::from_slice(&bytes).map_err(|source| TextError::Json {
      path: path.to_owned(),
      source,
    })?;

    Self::from_value(&value, path)
  }

  /// Reads the fields this encoder needs from a parsed `config.json`; `path` names it in errors.
  ///
  /// # Errors
  ///
  /// [`TextError::Config`] for a missing field, a `hidden_act` other than `gelu`, a position embedding other than
  /// `absolute`, a `model_type` outside the BERT family, or heads that do not divide the width.
  pub fn from_value(value: &Value, path: &Path) -> Result<Self, TextError> {
    let refuse = |reason: String| TextError::Config {
      path: path.to_owned(),
      reason,
    };
    let text = |key: &str| value[key].as_str().ok_or_else(|| refuse(format!("`{key}` is missing")));
    let size = |key: &str| {
      value[key]
        .as_u64()
        .and_then(|size| usize::try_from(size).ok())
        .filter(|&size| size > 0)
        .ok_or_else(|| refuse(format!("`{key}` is missing or not a positive integer")))
    };

    let act = text("hidden_act")?;

    if act != "gelu" {
      return Err(refuse(format!(
        "hidden_act {act:?}: only the exact erf `gelu` is implemented"
      )));
    }

    // Hugging Face's own default when the key is absent.
    let embedding = value["position_embedding_type"].as_str().unwrap_or("absolute");

    if embedding != "absolute" {
      return Err(refuse(format!(
        "position_embedding_type {embedding:?}: only `absolute` is implemented"
      )));
    }

    let pad_token_id = value["pad_token_id"]
      .as_i64()
      .filter(|&pad| pad >= 0)
      .ok_or_else(|| refuse("`pad_token_id` is missing".to_owned()))?;
    let layer_norm_eps = value["layer_norm_eps"]
      .as_f64()
      .filter(|&eps| eps > 0.0)
      .ok_or_else(|| refuse("`layer_norm_eps` is missing".to_owned()))?;

    let named = text("model_type")?;
    let model_type =
      ModelType::from_name(named).ok_or_else(|| refuse(format!("model_type {named:?} is not of the BERT family")))?;
    let positions = model_type.positions(pad_token_id);

    let config = Self {
      model_type,
      vocab_size: size("vocab_size")?,
      hidden_size: size("hidden_size")?,
      num_hidden_layers: size("num_hidden_layers")?,
      num_attention_heads: size("num_attention_heads")?,
      intermediate_size: size("intermediate_size")?,
      max_position_embeddings: size("max_position_embeddings")?,
      type_vocab_size: size("type_vocab_size")?,
      layer_norm_eps,
      pad_token_id,
      positions,
    };

    if !config.hidden_size.is_multiple_of(config.num_attention_heads) {
      return Err(refuse(format!(
        "{} heads do not divide a width of {}",
        config.num_attention_heads, config.hidden_size
      )));
    }

    Ok(config)
  }

  /// The number of parameters the module holds, the pooler excluded.
  ///
  /// With vocabulary `V`, positions `Q`, token types `Y`, width `W`, feed-forward width `I` and `N` layers:
  /// `(V + Q + Y) W + 2 W + N (4 W^2 + 4 W + 2 W I + I + W + 4 W)`, which is `(V + Q + Y) W + 2 W + N (12 W^2 + 13 W)`
  /// when `I = 4 W`.
  #[must_use]
  pub const fn parameters(&self) -> usize {
    let (width, inner) = (self.hidden_size, self.intermediate_size);
    let embeddings = (self.vocab_size + self.max_position_embeddings + self.type_vocab_size) * width + 2 * width;
    let attention = 4 * (width * width + width) + 2 * width;
    let feed_forward = width * inner + inner + inner * width + width + 2 * width;

    embeddings + self.num_hidden_layers * (attention + feed_forward)
  }

  /// The module with zeroed weights on `device`, for [`load`](crate::load) to fill.
  #[must_use]
  pub fn init(&self, device: &Device, defect: Defect) -> BertFamily {
    let epsilon = match defect {
      Defect::SwappedEpsilon if self.layer_norm_eps < 1e-6 => 1e-5,
      Defect::SwappedEpsilon => 1e-12,
      _ => self.layer_norm_eps,
    };

    // Zeros: every value is overwritten by the load, so no random numbers are drawn for nothing.
    let norm = || {
      LayerNormConfig::new(self.hidden_size)
        .with_epsilon(epsilon)
        .init(device)
    };
    let linear = |inputs, outputs| {
      LinearConfig::new(inputs, outputs)
        .with_initializer(Initializer::Zeros)
        .init(device)
    };
    let table = |rows| {
      EmbeddingConfig::new(rows, self.hidden_size)
        .with_initializer(Initializer::Zeros)
        .init(device)
    };
    let width = self.hidden_size;

    BertFamily {
      embeddings: Embeddings {
        word_embeddings: table(self.vocab_size),
        position_embeddings: table(self.max_position_embeddings),
        token_type_embeddings: table(self.type_vocab_size),
        layer_norm: norm(),
      },
      layers: (0..self.num_hidden_layers)
        .map(|_| Layer {
          query: linear(width, width),
          key: linear(width, width),
          value: linear(width, width),
          attention_output: linear(width, width),
          attention_norm: norm(),
          intermediate: linear(width, self.intermediate_size),
          output: linear(self.intermediate_size, width),
          output_norm: norm(),
        })
        .collect(),
      heads: self.num_attention_heads,
      positions: self.positions,
      defect,
    }
  }
}

/// The encoder: token ids in, the last hidden state out; no pooler.
#[derive(Module, Debug)]
pub struct BertFamily {
  /// Word, position and token-type embeddings, then a layer norm.
  embeddings: Embeddings,
  /// The post-norm transformer layers.
  layers: Vec<Layer>,
  /// The number of attention heads.
  #[module(skip)]
  heads: usize,
  /// How position ids are made.
  #[module(skip)]
  positions: Positions,
  /// The defect built in, if any.
  #[module(skip)]
  defect: Defect,
}

impl BertFamily {
  /// The last hidden state `[batch, seq, width]` of `ids`; `mask` is 1 for a real token and 0 for padding.
  #[must_use]
  pub fn forward(&self, ids: Tensor<2, Int>, mask: Tensor<2, Int>, types: Tensor<2, Int>) -> Tensor<3> {
    let [rows, seq] = ids.dims();
    let device = ids.device();

    let positions = match self.positions {
      Positions::Absolute => Tensor::<1, Int>::arange(0..i64::try_from(seq).unwrap_or(i64::MAX), &device)
        .unsqueeze_dim::<2>(0)
        .expand([rows, seq]),
      Positions::PaddingOffset { pad } => {
        let real = ids.clone().not_equal_elem(pad).int();

        real.clone().cumsum(1) * real + pad
      }
    };

    let mut hidden = self.embeddings.forward(ids, positions, types);
    let pad = self.attention_pad(mask, rows, seq);

    for layer in &self.layers {
      hidden = layer.forward(hidden, pad.clone(), self.heads, self.defect);
    }

    hidden
  }

  /// Which keys each query must not attend to, `[batch, heads, seq, seq]`: the padding, or what a defect makes of it.
  fn attention_pad(&self, mask: Tensor<2, Int>, rows: usize, seq: usize) -> Tensor<4, Bool> {
    let polarity = i64::from(self.defect == Defect::InvertedMask);
    let pad = mask
      .equal_elem(polarity)
      .reshape([rows, 1, 1, seq])
      .expand([rows, self.heads, seq, seq]);

    if self.defect == Defect::NoMask {
      pad.clone().bool_and(pad.bool_not())
    } else {
      pad
    }
  }
}
