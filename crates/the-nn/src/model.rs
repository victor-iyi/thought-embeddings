//! The model a recipe builds: one enum of concrete modules, matched once per forward call, never per element.

use burn::module::Module;
use burn::tensor::{FloatDType, Tensor};
use the_compute::Compute;

pub use crate::dropout::Mode;
pub use crate::legacy::LegacyEncoder;

use crate::batch::{DeviceBatch, FitOp};
use crate::config::ModelConfig;
use crate::encoder::Encoder;
use crate::error::NnError;
use crate::harmonics::MontageBasis;
use crate::init;
use crate::legacy::{LegacyBatch, LegacyError};

/// The errors of the `model` module.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {}

/// The batch a model reads: the packed tiles of the encoder, or the fixed windows of the Python-equivalent arm.
#[derive(Clone, Copy, Debug)]
pub enum Input<'a> {
  /// Tiles of windows and the word slots that gather them, for [`Model::Encoder`].
  Packed(&'a DeviceBatch),
  /// One fixed window per word slot, for [`Model::Legacy`].
  Fixed(&'a LegacyBatch),
}

impl<'a> From<&'a DeviceBatch> for Input<'a> {
  fn from(batch: &'a DeviceBatch) -> Self {
    Self::Packed(batch)
  }
}

impl<'a> From<&'a LegacyBatch> for Input<'a> {
  fn from(batch: &'a LegacyBatch) -> Self {
    Self::Fixed(batch)
  }
}

/// Every encoder a recipe can name. One `match` per forward call, never per element.
#[derive(Module, Debug)]
#[expect(
  clippy::large_enum_variant,
  reason = "both variants are large; a model is made once per run and moved, never copied in a loop"
)]
pub enum Model {
  /// The thought encoder.
  Encoder(Encoder),
  /// The Python-equivalent arm.
  Legacy(LegacyEncoder),
}

impl Model {
  /// Builds the model on the training device of `compute`, with host-made initial weights under `seed` and
  /// path-derived parameter ids: the montage `montage` sampled at `rate_hz`, into a text width of `text_dim`.
  ///
  /// The model is made on the autodiff device so it can train; [`Module::valid`] gives a copy that records no graph.
  ///
  /// The Python-equivalent arm takes its harmonics from `montage`'s positions and reads windows of its own fixed
  /// length, whatever `rate_hz` is.
  ///
  /// # Errors
  ///
  /// The errors of [`ModelConfig::validate`], [`Encoder::new`], [`LegacyEncoder::build`] and [`init::fill`].
  pub fn build(
    config: &ModelConfig,
    montage: &MontageBasis,
    rate_hz: f64,
    text_dim: usize,
    seed: u64,
    compute: &Compute,
  ) -> Result<Self, NnError> {
    config.validate()?;

    match config {
      ModelConfig::Encoder(config) => {
        let encoder = Encoder::new(config, montage, rate_hz, text_dim, &compute.training())?;

        Ok(Self::Encoder(init::fill(encoder, seed, &init::by_role)?))
      }
      ModelConfig::Legacy(config) => Ok(Self::Legacy(LegacyEncoder::build(
        config,
        montage,
        text_dim,
        seed,
        &compute.training(),
      )?)),
    }
  }

  /// Sentence vectors `[B, d_e]`, not normalised, for one batch, the fit applied by `fit`.
  ///
  /// The encoder reads a [`DeviceBatch`], whose montage filters are made once and shared by every tile; the
  /// Python-equivalent arm reads a [`LegacyBatch`]. The feed builds the layout the model's kind names.
  ///
  /// # Panics
  ///
  /// When the batch is not the layout of the model's kind, or not in the arm's shape (which
  /// [`LegacyEncoder::check`] refuses with an error first).
  #[must_use]
  pub fn encode<'a>(&self, batch: impl Into<Input<'a>>, fit: &FitOp, mode: Mode) -> Tensor<2> {
    match (self, batch.into()) {
      (Self::Encoder(encoder), Input::Packed(batch)) => {
        let filters = encoder.filters(FloatDType::F32);

        // In order, on the one device thread: each call only queues device work, and the table's rows follow the
        // tiles' order.
        let words = batch
          .tiles
          .iter()
          .enumerate()
          .map(|(index, tile)| encoder.words_with(tile, fit, &filters, &batch.tile_cx(index, mode)))
          .collect();

        encoder.sentences(
          encoder.table(words),
          &batch.place,
          &batch.word_mask,
          batch.rows,
          batch.words,
          &batch.readings_cx(mode),
        )
      }
      (Self::Legacy(legacy), Input::Fixed(batch)) => legacy.encode(batch, fit, mode),
      (Self::Encoder(_), Input::Fixed(_)) => panic!("the thought encoder reads a packed batch, not a fixed one"),
      (Self::Legacy(_), Input::Packed(_)) => panic!("the Python-equivalent arm reads a fixed batch, not a packed one"),
    }
  }

  /// The same weights over another montage at another rate, for scoring a frame the model was not trained on.
  ///
  /// # Errors
  ///
  /// The errors of [`Encoder::rebase`]; [`LegacyError::Rebase`] for the Python-equivalent arm, which is tied to the
  /// cap and the window it was built for.
  pub fn rebase(self, montage: &MontageBasis, rate_hz: f64) -> Result<Self, NnError> {
    match self {
      Self::Encoder(encoder) => Ok(Self::Encoder(encoder.rebase(montage, rate_hz)?)),
      Self::Legacy(_) => Err(LegacyError::Rebase.into()),
    }
  }
}
