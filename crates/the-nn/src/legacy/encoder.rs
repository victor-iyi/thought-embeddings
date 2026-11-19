//! The arm as one module: its parts under the Python model's own names, built from a [`LegacyConfig`].

use burn::module::{Module, Param};
use burn::tensor::{Device, FloatDType, Int, Tensor};

use super::{
  ConformerLayer, LegacyBatch, LegacyError, LegacyParams, RawConformer, SpatialMixer, WordLayer, WordStack,
  largest_divisor,
};
use crate::batch::FitOp;
use crate::blocks::{AttentivePool, key_mask};
use crate::config::{HeadConfig, LegacyConfig};
use crate::dropout::Mode;
use crate::encoder::Head;
use crate::error::NnError;
use crate::harmonics::MontageBasis;
use crate::init::{self, Scheme};
use crate::precision::{float_dtype, reduce_dtype};

/// The path of the constant harmonics inside the arm.
pub(super) const HARMONICS: &str = "frontend.spatial_mixer.pos.harmonics";

/// The Python-equivalent arm: `frontend` (the spatial mixer inside the raw conformer), `context_encoder` (the word
/// stack), `pool` and `projection`, each named as the Python model names it.
#[derive(Module, Debug)]
pub struct LegacyEncoder {
  /// The spatial mixer and the raw conformer: windows to word vectors.
  pub frontend: RawConformer,
  /// The rotary word stack.
  pub context_encoder: WordStack,
  /// The attentive pool over the word slots.
  pub pool: AttentivePool,
  /// The head into the text encoder's width.
  pub projection: Head,
}

impl LegacyEncoder {
  /// The arm `config` describes over `montage`, into a text width of `text_dim`, on `device`: every parameter zero
  /// (norm scales one) until [`init::fill`], the harmonics those of `montage` at the config's degree.
  ///
  /// Dropout sites are numbered in order: the mixer's from 0, then the conformer's, the word stack's and the head's.
  ///
  /// # Errors
  ///
  /// The errors of [`LegacyConfig::validate`]; [`LegacyError::Channels`] for a montage of another channel count;
  /// the errors of [`MontageBasis::from_positions`] when the montage's basis has to be made at the config's degree;
  /// and the errors of the parts' constructors.
  pub fn new(config: &LegacyConfig, montage: &MontageBasis, text_dim: usize, device: &Device) -> Result<Self, NnError> {
    config.validate()?;

    let channels = config.channels as usize;
    if montage.len() != channels {
      return Err(
        LegacyError::Channels {
          what: "the montage",
          expected: channels,
          found: montage.len(),
        }
        .into(),
      );
    }

    let basis = if montage.degree == config.degree {
      montage.tensor(device)
    } else {
      MontageBasis::from_positions(&montage.channels, &montage.xyz, config.degree)?.tensor(device)
    };
    let window = config.window as usize;
    let filters = config.filters as usize;
    let width = config.words.width as usize;
    let mut mixer = SpatialMixer::new(
      channels,
      window,
      config.degree as usize,
      largest_divisor(window, config.mixer_heads as usize),
      config.dropout,
      0,
      device,
    )?;
    mixer.pos.harmonics = constant(basis);

    let word_site = 1 + config.conformer_layers * ConformerLayer::SITES;
    let head_site = word_site + config.words.layers * WordLayer::SITES;
    let HeadConfig::Plain { hidden } = config.head;

    Ok(Self {
      frontend: RawConformer::new(
        mixer,
        filters,
        config.kernel as usize,
        config.conformer_layers,
        largest_divisor(filters, config.conformer_heads as usize),
        width,
        config.dropout,
        1,
        device,
      )?,
      context_encoder: WordStack::new(&config.words, config.dropout, word_site, device)?,
      pool: AttentivePool::new(width, device),
      projection: Head::new(width, hidden as usize, text_dim, config.dropout, head_site, device)?,
    })
  }

  /// [`new`](Self::new), then initial weights under `seed` with path-derived ids, the harmonics kept.
  ///
  /// # Errors
  ///
  /// The errors of [`new`](Self::new) and [`init::fill`].
  pub fn build(
    config: &LegacyConfig,
    montage: &MontageBasis,
    text_dim: usize,
    seed: u64,
    device: &Device,
  ) -> Result<Self, NnError> {
    let arm = Self::new(config, montage, text_dim, device)?;
    let basis = arm.frontend.spatial_mixer.pos.harmonics.val();
    let mut arm = init::fill(arm, seed, &scheme)?;
    arm.frontend.spatial_mixer.pos.harmonics = constant(basis);

    Ok(arm)
  }

  /// The channels the arm is tied to.
  #[must_use]
  pub fn channels(&self) -> usize {
    self.frontend.spatial_mixer.pos.channels()
  }

  /// The samples of every window.
  #[must_use]
  pub fn window(&self) -> usize {
    self.frontend.spatial_mixer.norm.gamma.lazy_shape()[0]
  }

  /// `[C, (degree + 1)^2]`: the constant harmonics of the electrodes, which no gradient reaches.
  #[must_use]
  pub fn harmonics(&self) -> Tensor<2> {
    self.frontend.spatial_mixer.pos.harmonics.val()
  }

  /// Whether the harmonics came from a placeholder geometry (the Python system's coordinate-free fallback) rather
  /// than a real montage: what the imported checkpoint said, or `None` for an arm no checkpoint was imported into.
  ///
  /// A weight file does not carry it: whoever imports a checkpoint records it beside the run.
  #[must_use]
  pub fn placeholder_montage(&self) -> Option<bool> {
    self.frontend.spatial_mixer.pos.placeholder
  }

  /// The learned parameters: every float the arm holds but the constant harmonics, as the Python model counts them.
  #[must_use]
  pub fn learned_params(&self) -> usize {
    self.num_params() - self.frontend.spatial_mixer.pos.constant_values()
  }

  /// The learned parameters part by part, counted on the built modules, to hold against
  /// [`LegacyWithText::params_by_part`](super::LegacyWithText::params_by_part).
  #[must_use]
  pub fn learned_params_by_part(&self) -> LegacyParams {
    let mixer = &self.frontend.spatial_mixer;
    let count = |params: usize| params as u64;

    LegacyParams {
      mixer: count(mixer.num_params() - mixer.pos.constant_values()),
      conformer: count(self.frontend.num_params() - mixer.num_params()),
      words: count(self.context_encoder.num_params()),
      pool: count(self.pool.num_params()),
      head: count(self.projection.num_params()),
    }
  }

  /// Checks that `batch` is in the arm's fixed layout: `[B * L, T, C]` windows of its window and channels, and slot
  /// masks of `[B, L]`.
  ///
  /// # Errors
  ///
  /// [`LegacyError::Channels`] for windows of another channel count, [`LegacyError::Batch`] for any other shape.
  pub fn check(&self, batch: &LegacyBatch) -> Result<(), NnError> {
    let (rows, words) = (batch.rows, batch.words);
    let windows = rows * words;
    let [_, _, channels] = batch.samples.dims();

    if channels != self.channels() {
      return Err(
        LegacyError::Channels {
          what: "the batch",
          expected: self.channels(),
          found: channels,
        }
        .into(),
      );
    }

    let shapes = [
      (
        "samples",
        vec![windows, self.window(), channels],
        batch.samples.dims().to_vec(),
      ),
      ("valid", vec![windows, self.window()], batch.valid.dims().to_vec()),
      ("class", vec![windows], batch.class.dims().to_vec()),
      ("window_keys", vec![windows], batch.window_keys.dims().to_vec()),
      ("slots", vec![rows, words], batch.slots.dims().to_vec()),
      ("fixated", vec![rows, words], batch.fixated.dims().to_vec()),
      ("keys", vec![rows], batch.keys.dims().to_vec()),
    ];

    for (field, expected, found) in shapes {
      if expected != found {
        return Err(LegacyError::Batch { field, expected, found }.into());
      }
    }

    Ok(())
  }

  /// `[B, d_e]`, not normalised: the sentence vectors of `batch`, the fit applied by `fit`.
  ///
  /// # Panics
  ///
  /// When `batch` is not in the arm's layout, which [`check`](Self::check) refuses with an error first.
  #[must_use]
  pub fn encode(&self, batch: &LegacyBatch, fit: &FitOp, mode: Mode) -> Tensor<2> {
    let windows = fit.forward(&batch.tile()).swap_dims(1, 2);
    let words = self.frontend.forward(windows, &batch.windows_cx(mode));
    let [_, width] = words.dims();
    let x = words.reshape([batch.rows, batch.words, width]);
    let mask = key_mask(batch.word_mask());
    let positions = slots(batch.rows, batch.words, reduce_dtype(float_dtype(&x)), &x.device());
    let cx = batch.readings_cx(mode);
    let x = self.context_encoder.forward(x, &positions, &mask, &cx);

    self.projection.forward(self.pool.forward(x, &mask), &cx)
  }
}

/// The initial scheme of the arm: each degree's log-gain starts at zero, as in the Python model, and the harmonics
/// are drawn as zeros only to be replaced; everything else by [`init::by_role`].
fn scheme(path: &str) -> Scheme {
  match path.rsplit('.').next() {
    Some("log_scale" | "harmonics") => Scheme::Zeros,
    _ => init::by_role(path),
  }
}

/// `basis` as the constant harmonics: never trained, with the id of its path.
fn constant(basis: Tensor<2>) -> Param<Tensor<2>> {
  Param::initialized(init::param_id(HARMONICS), basis).set_require_grad(false)
}

/// `[rows, words]`: the position of every word slot, its index in the sentence, the same for every reading.
fn slots(rows: usize, words: usize, dtype: FloatDType, device: &Device) -> Tensor<2> {
  #[expect(clippy::cast_possible_wrap, reason = "a reading has far fewer than 2^63 slots")]
  let end = words as i64;

  // A reading has a few tens of slots, each index exact in every float dtype.
  Tensor::<1, Int>::arange(0..end, device)
    .float()
    .cast(dtype)
    .reshape([1, words])
    .expand([rows, words])
}
