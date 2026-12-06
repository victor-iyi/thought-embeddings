//! The model a recipe builds: one enum of concrete modules, matched once per forward call, never per element.

use burn::module::Module;
use burn::tensor::{FloatDType, Tensor};
use the_compute::Compute;

pub use crate::dropout::Mode;
pub use crate::windowed::WindowedEncoder;

use crate::batch::{DeviceBatch, FitOp};
use crate::config::ModelConfig;
use crate::encoder::Encoder;
use crate::error::NnError;
use crate::harmonics::MontageBasis;
use crate::init;
use crate::windowed::{WindowedBatch, WindowedError};

/// The errors of the `model` module.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {}

/// The batch a model reads: the packed tiles of the encoder, or the fixed windows of the windowed model.
#[derive(Clone, Copy, Debug)]
pub enum Input<'a> {
  /// Tiles of windows and the word slots that gather them, for [`Model::Encoder`].
  Packed(&'a DeviceBatch),
  /// One fixed window per word slot, for [`Model::Windowed`].
  Windows(&'a WindowedBatch),
}

impl<'a> From<&'a DeviceBatch> for Input<'a> {
  fn from(batch: &'a DeviceBatch) -> Self {
    Self::Packed(batch)
  }
}

impl<'a> From<&'a WindowedBatch> for Input<'a> {
  fn from(batch: &'a WindowedBatch) -> Self {
    Self::Windows(batch)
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
  /// The windowed model.
  Windowed(WindowedEncoder),
}

impl Model {
  /// Builds the model on the training device of `compute`, with host-made initial weights under `seed` and
  /// path-derived parameter ids: the montage `montage` sampled at `rate_hz`, into a text width of `text_dim`.
  ///
  /// The model is made on the autodiff device so it can train; [`Module::valid`] gives a copy that records no graph.
  ///
  /// The windowed model takes its harmonics from `montage`'s positions and reads windows of its own fixed length,
  /// whatever `rate_hz` is.
  ///
  /// # Errors
  ///
  /// The errors of [`ModelConfig::validate`], [`Encoder::new`], [`WindowedEncoder::build`] and [`init::fill`].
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
      ModelConfig::Windowed(config) => Ok(Self::Windowed(WindowedEncoder::build(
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
  /// windowed model reads a [`WindowedBatch`]. The feed builds the layout the model's kind names.
  ///
  /// # Panics
  ///
  /// When the batch is not the layout of the model's kind, or not in the windowed model's shape (which
  /// [`WindowedEncoder::check`] refuses with an error first).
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
      (Self::Windowed(windowed), Input::Windows(batch)) => windowed.encode(batch, fit, mode),
      (Self::Encoder(_), Input::Windows(_)) => panic!("the thought encoder reads a packed batch, not windows"),
      (Self::Windowed(_), Input::Packed(_)) => panic!("the windowed model reads windows, not a packed batch"),
    }
  }

  /// The same weights over another montage at another rate, for scoring a frame the model was not trained on.
  ///
  /// # Errors
  ///
  /// The errors of [`Encoder::rebase`]; [`WindowedError::Rebase`] for the windowed model, which is tied to the cap
  /// and the window it was built for.
  pub fn rebase(self, montage: &MontageBasis, rate_hz: f64) -> Result<Self, NnError> {
    match self {
      Self::Encoder(encoder) => Ok(Self::Encoder(encoder.rebase(montage, rate_hz)?)),
      Self::Windowed(_) => Err(WindowedError::Rebase.into()),
    }
  }
}
