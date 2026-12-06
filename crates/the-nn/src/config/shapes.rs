//! The parameters a config describes, by path and shape, without building a module.
//!
//! The paths are the ones Burn gives the built encoder's parameters, so initial weights, their digest and a weight
//! file's names can all be made from a config alone.

use super::{EncoderConfig, HeadConfig, StackConfig};

/// One parameter: its path in the module tree and its shape, outermost first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamShape {
  /// The dotted path Burn gives the parameter, such as `temporal.blocks.0.q.weight`.
  pub path: String,
  /// The dimensions, outermost first.
  pub shape: Vec<usize>,
}

impl ParamShape {
  /// A parameter at `path` of `shape`.
  #[must_use]
  pub fn new(path: impl Into<String>, shape: &[usize]) -> Self {
    Self {
      path: path.into(),
      shape: shape.to_vec(),
    }
  }

  /// The number of elements.
  #[must_use]
  pub fn len(&self) -> usize {
    self.shape.iter().product()
  }

  /// Whether the parameter holds no element.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }
}

impl EncoderConfig {
  /// Every parameter of the encoder this config builds, for a text encoder of width `text_dim`, in module order.
  ///
  /// Burn stores a `Linear` as `weight [in, out]` and `bias [out]`, a `Conv1d` as `weight [out, in, kernel]` and
  /// `bias [out]`, a `LayerNorm` as `gamma` and `beta`.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_nn::config::EncoderConfig;
  ///
  /// let shapes = EncoderConfig::default().parameter_shapes(768);
  /// let total: usize = shapes.iter().map(|param| param.len()).sum();
  ///
  /// assert_eq!(total, 3_855_145);
  /// assert_eq!(shapes[0].path, "projection.log_gain");
  /// ```
  #[must_use]
  pub fn parameter_shapes(&self, text_dim: usize) -> Vec<ParamShape> {
    let filters = self.filters as usize;
    let temporal = self.temporal.width as usize;
    let words = self.words.width as usize;
    let kernel = self.temporal.kernel.unwrap_or_default() as usize;
    let mut shapes = vec![
      ParamShape::new("projection.log_gain", &[self.degree as usize + 1]),
      ParamShape::new("projection.mix", &[self.harmonics(), filters]),
      ParamShape::new("stem.conv.weight", &[temporal, filters, kernel]),
      ParamShape::new("stem.conv.bias", &[temporal]),
    ];

    norm_shapes("stem.norm", temporal, &mut shapes);
    self.temporal.parameter_shapes("temporal", &mut shapes);
    pool_shapes("word_pool.pool", temporal, &mut shapes);
    linear_shapes("word_pool.map", temporal, words, &mut shapes);
    self.words.parameter_shapes("words", &mut shapes);
    pool_shapes("sentence_pool", words, &mut shapes);

    match self.head {
      HeadConfig::Plain { hidden } => {
        linear_shapes("head.fc1", words, hidden as usize, &mut shapes);
        linear_shapes("head.fc2", hidden as usize, text_dim, &mut shapes);
      }
    }

    shapes
  }
}

impl StackConfig {
  /// Every parameter of a [`RotaryStack`](crate::blocks::RotaryStack) of this config, under `prefix`.
  pub fn parameter_shapes(&self, prefix: &str, shapes: &mut Vec<ParamShape>) {
    let width = self.width as usize;
    let hidden = self.feed_forward();

    for layer in 0..self.layers {
      let block = format!("{prefix}.blocks.{layer}");

      norm_shapes(&format!("{block}.norm1"), width, shapes);
      for map in ["q", "k", "v", "o"] {
        linear_shapes(&format!("{block}.{map}"), width, width, shapes);
      }
      norm_shapes(&format!("{block}.norm2"), width, shapes);
      linear_shapes(&format!("{block}.fc1"), width, hidden, shapes);
      linear_shapes(&format!("{block}.fc2"), hidden, width, shapes);
    }

    norm_shapes(&format!("{prefix}.norm"), width, shapes);
  }
}

/// The parameters of a `Linear` from `inputs` to `outputs` with a bias.
fn linear_shapes(prefix: &str, inputs: usize, outputs: usize, shapes: &mut Vec<ParamShape>) {
  shapes.push(ParamShape::new(format!("{prefix}.weight"), &[inputs, outputs]));
  shapes.push(ParamShape::new(format!("{prefix}.bias"), &[outputs]));
}

/// The parameters of a `LayerNorm` of `width`.
fn norm_shapes(prefix: &str, width: usize, shapes: &mut Vec<ParamShape>) {
  shapes.push(ParamShape::new(format!("{prefix}.gamma"), &[width]));
  shapes.push(ParamShape::new(format!("{prefix}.beta"), &[width]));
}

/// The parameters of an [`AttentivePool`](crate::blocks::AttentivePool) over rows of `width`.
fn pool_shapes(prefix: &str, width: usize, shapes: &mut Vec<ParamShape>) {
  linear_shapes(&format!("{prefix}.score"), width, 1, shapes);
}
