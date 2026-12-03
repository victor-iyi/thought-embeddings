//! The windowed model as one module, built from a [`WindowedConfig`]: its parts' field names are its parameter paths.
//!
//! Without a brain front end it is the spatial mixer and conformer, the word stack, the pool and a head per reading.
//! With one ([`WindowedConfig::brain`]) it is the [`BrainFrontend`], the word stack (unless the config turns context
//! off) and a head per word: a reading's vector is its first counted word's.

use burn::module::{Module, Param};
use burn::tensor::{Device, FloatDType, Int, Tensor};

use super::{
  BRAIN_SITES, BrainFrontend, ConformerLayer, RawConformer, SpatialMixer, WindowedBatch, WindowedError, WindowedParams,
  WordLayer, WordStack, largest_divisor, noise_like,
};
use crate::batch::FitOp;
use crate::blocks::{AttentivePool, key_mask};
use crate::config::{HeadConfig, WindowedConfig};
use crate::dropout::{DropCx, Mode};
use crate::encoder::Head;
use crate::error::NnError;
use crate::harmonics::MontageBasis;
use crate::init::{self, Scheme};
use crate::precision::{float_dtype, matmul, reduce_dtype};

/// The path of the constant harmonics inside the model.
const HARMONICS: &str = "frontend.spatial_mixer.pos.harmonics";

/// The path of the brain front end's constant Fourier features inside the model.
const FOURIER: &str = "brain.spatial.basis";

/// The windowed model: a front end (windows to word vectors), `context_encoder` (the rotary word stack over the
/// slots), `pool` (the attentive pool, without a brain front end) and `projection` (the head into the text width).
///
/// Exactly one front end is set: `frontend` (the spatial mixer inside the raw conformer) or `brain`.
#[derive(Module, Debug)]
pub struct WindowedEncoder {
  /// The spatial mixer and the raw conformer: windows to word vectors; none under a brain front end.
  pub frontend: Option<RawConformer>,
  /// The brain front end; none without one.
  pub brain: Option<BrainFrontend>,
  /// The rotary word stack; none when a brain front end turns context off.
  pub context_encoder: Option<WordStack>,
  /// The attentive pool over the word slots; none under a brain front end, which decodes each word.
  pub pool: Option<AttentivePool>,
  /// The head into the text encoder's width: per reading, or per word under a brain front end.
  pub projection: Head,
  /// The samples of every window.
  pub(crate) window: usize,
  /// Whether every window is replaced by keyed noise before the front end: the noise control.
  pub(crate) noise: bool,
}

impl WindowedEncoder {
  /// The model `config` describes over `montage`, into a text width of `text_dim`, on `device`: every parameter zero
  /// (norm scales one) until [`init::fill`], the harmonics those of `montage` at the config's degree.
  ///
  /// Dropout sites are numbered in order: the mixer's from 0, then the conformer's, the word stack's and the head's.
  ///
  /// # Errors
  ///
  /// The errors of [`WindowedConfig::validate`]; [`WindowedError::Channels`] for a montage of another channel count;
  /// the errors of [`MontageBasis::from_positions`] when the montage's basis has to be made at the config's degree;
  /// and the errors of the parts' constructors.
  pub fn new(
    config: &WindowedConfig,
    montage: &MontageBasis,
    text_dim: usize,
    device: &Device,
  ) -> Result<Self, NnError> {
    config.validate()?;

    let channels = config.channels as usize;
    if montage.len() != channels {
      return Err(
        WindowedError::Channels {
          what: "the montage",
          expected: channels,
          found: montage.len(),
        }
        .into(),
      );
    }

    let window = config.window as usize;
    let width = config.words.width as usize;
    let HeadConfig::Plain { hidden } = config.head;

    if let Some(brain) = &config.brain {
      let word_site = BRAIN_SITES;
      let head_site = word_site
        + if brain.context {
          config.words.layers * WordLayer::SITES
        } else {
          0
        };

      return Ok(Self {
        frontend: None,
        brain: Some(BrainFrontend::new(brain, &montage.xyz, width, 0, device)),
        context_encoder: brain
          .context
          .then(|| WordStack::new(&config.words, config.dropout, word_site, device))
          .transpose()?,
        pool: None,
        projection: Head::new(width, hidden as usize, text_dim, config.dropout, head_site, device)?,
        window,
        noise: false,
      });
    }

    let basis = if montage.degree == config.degree {
      montage.tensor(device)
    } else {
      MontageBasis::from_positions(&montage.channels, &montage.xyz, config.degree)?.tensor(device)
    };
    let filters = config.filters as usize;
    let mut mixer = SpatialMixer::new(
      channels,
      window,
      config.degree as usize,
      largest_divisor(window, config.mixer_heads as usize),
      config.dropout,
      0,
      device,
    )?;
    mixer.pos.harmonics = constant(HARMONICS, basis);

    let word_site = 1 + config.conformer_layers * ConformerLayer::SITES;
    let head_site = word_site + config.words.layers * WordLayer::SITES;

    Ok(Self {
      frontend: Some(RawConformer::new(
        mixer,
        filters,
        config.kernel as usize,
        config.conformer_layers,
        largest_divisor(filters, config.conformer_heads as usize),
        width,
        config.dropout,
        1,
        device,
      )?),
      brain: None,
      context_encoder: Some(WordStack::new(&config.words, config.dropout, word_site, device)?),
      pool: Some(AttentivePool::new(width, device)),
      projection: Head::new(width, hidden as usize, text_dim, config.dropout, head_site, device)?,
      window,
      noise: false,
    })
  }

  /// [`new`](Self::new), then initial weights under `seed` with path-derived ids, the harmonics kept.
  ///
  /// # Errors
  ///
  /// The errors of [`new`](Self::new) and [`init::fill`].
  pub fn build(
    config: &WindowedConfig,
    montage: &MontageBasis,
    text_dim: usize,
    seed: u64,
    device: &Device,
  ) -> Result<Self, NnError> {
    let model = Self::new(config, montage, text_dim, device)?;
    let basis = model.harmonics();
    let mut model = init::fill(model, seed, &scheme)?;

    if let Some(frontend) = &mut model.frontend {
      frontend.spatial_mixer.pos.harmonics = constant(HARMONICS, basis);
    } else if let Some(brain) = &mut model.brain {
      brain.spatial.basis = constant(FOURIER, basis);
    }

    Ok(model)
  }

  /// Sets each class's subject slot of the brain front end's subject layer: `slots[class]`, any value at or past
  /// the known slots meaning the unknown one. Nothing without a brain front end or a subject layer; until it is set,
  /// every window takes the unknown slot.
  pub fn set_subjects(&mut self, slots: &[u32]) {
    if let Some(brain) = &mut self.brain {
      brain.set_subjects(slots);
    }
  }

  /// Replaces every recorded sample by keyed noise of the same shape ([`noise_like`]) when `on`, in training and
  /// evaluation alike: the noise control, which reads no brain data.
  pub const fn set_noise(&mut self, on: bool) {
    self.noise = on;
  }

  /// The channels the model is tied to.
  #[must_use]
  pub fn channels(&self) -> usize {
    match (&self.frontend, &self.brain) {
      (Some(frontend), _) => frontend.spatial_mixer.pos.channels(),
      (None, Some(brain)) => brain.spatial.channels(),
      (None, None) => 0,
    }
  }

  /// The samples of every window.
  #[must_use]
  pub const fn window(&self) -> usize {
    self.window
  }

  /// The constant basis of the electrodes, which no gradient reaches: `[C, (degree + 1)^2]` harmonics, or under a
  /// brain front end `[C, 2 K^2]` Fourier features.
  ///
  /// # Panics
  ///
  /// Never for a model [`new`](Self::new) built: it sets exactly one front end.
  #[must_use]
  pub fn harmonics(&self) -> Tensor<2> {
    match (&self.frontend, &self.brain) {
      (Some(frontend), _) => frontend.spatial_mixer.pos.harmonics.val(),
      (None, Some(brain)) => brain.spatial.basis.val(),
      (None, None) => unreachable!("a windowed model has a front end"),
    }
  }

  /// The values of the constant basis, which the learned parameters exclude.
  fn constant_values(&self) -> usize {
    self
      .frontend
      .as_ref()
      .map_or(0, |frontend| frontend.spatial_mixer.pos.constant_values())
      + self.brain.as_ref().map_or(0, |brain| brain.spatial.constant_values())
  }

  /// The learned parameters: every float the model holds but the constant basis.
  #[must_use]
  pub fn learned_params(&self) -> usize {
    self.num_params() - self.constant_values()
  }

  /// The learned parameters part by part, counted on the built modules, to hold against
  /// [`WindowedWithText::params_by_part`](super::WindowedWithText::params_by_part).
  #[must_use]
  pub fn learned_params_by_part(&self) -> WindowedParams {
    let count = |params: usize| params as u64;
    let (mixer, conformer) = self.frontend.as_ref().map_or((0, 0), |frontend| {
      let mixer = &frontend.spatial_mixer;

      (
        mixer.num_params() - mixer.pos.constant_values(),
        frontend.num_params() - mixer.num_params(),
      )
    });

    WindowedParams {
      mixer: count(mixer),
      conformer: count(conformer),
      brain: count(
        self
          .brain
          .as_ref()
          .map_or(0, |brain| brain.num_params() - brain.spatial.constant_values()),
      ),
      words: count(self.context_encoder.num_params()),
      pool: count(self.pool.num_params()),
      head: count(self.projection.num_params()),
    }
  }

  /// Checks that `batch` is in the model's windowed layout: `[B * L, T, C]` windows of its window and channels, and slot
  /// masks of `[B, L]`.
  ///
  /// # Errors
  ///
  /// [`WindowedError::Channels`] for windows of another channel count, [`WindowedError::Batch`] for any other shape.
  pub fn check(&self, batch: &WindowedBatch) -> Result<(), NnError> {
    let (rows, words) = (batch.rows, batch.words);
    let windows = rows * words;
    let [_, _, channels] = batch.samples.dims();

    if channels != self.channels() {
      return Err(
        WindowedError::Channels {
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
        return Err(WindowedError::Batch { field, expected, found }.into());
      }
    }

    Ok(())
  }

  /// `[B, d_e]`, not normalised: the vectors of `batch`, the fit applied by `fit`.
  ///
  /// Without a brain front end each reading's word slots are pooled into one vector. With one, each word is decoded
  /// on its own ([`encode_words`](Self::encode_words)) and a reading's vector is that of its first counted slot: a
  /// reading of one word is that word's vector.
  ///
  /// # Panics
  ///
  /// When `batch` is not in the model's layout, which [`check`](Self::check) refuses with an error first.
  #[must_use]
  pub fn encode(&self, batch: &WindowedBatch, fit: &FitOp, mode: Mode) -> Tensor<2> {
    let (rows, words) = (batch.rows, batch.words);

    if self.brain.is_some() {
      let per_word = self.encode_words(batch, fit, mode);
      let [_, _, width] = per_word.dims();
      let dtype = float_dtype(&per_word);
      let counted = batch.word_mask().int();
      // The first counted slot: counted, and no counted slot before it.
      let first = counted.clone().cumsum(1).equal_elem(1).int() * counted;
      let first = first.float().cast(dtype).reshape([rows, 1, words]);

      return matmul(first, per_word).reshape([rows, width]);
    }

    let x = self.word_vectors(batch, fit, mode);
    let mask = key_mask(batch.word_mask());
    let cx = batch.readings_cx(mode);
    let x = self.context(x, batch, &mask, &cx);
    let [_, _, width] = x.dims();
    // A model without a brain front end always has its pool; the mean is only the total form of the match.
    let pooled = match &self.pool {
      Some(pool) => pool.forward(x, &mask),
      None => x.mean_dim(1).reshape([rows, width]),
    };

    self.projection.forward(pooled, &cx)
  }

  /// `[B, L, d_e]`, not normalised: one vector per word slot of `batch`, the head applied to every slot, the fit
  /// applied by `fit`. A slot the word mask does not count holds a vector too; the caller keeps only counted ones.
  ///
  /// # Panics
  ///
  /// When `batch` is not in the model's layout, which [`check`](Self::check) refuses with an error first.
  #[must_use]
  pub fn encode_words(&self, batch: &WindowedBatch, fit: &FitOp, mode: Mode) -> Tensor<3> {
    let (rows, words) = (batch.rows, batch.words);
    let x = self.word_vectors(batch, fit, mode);
    let mask = key_mask(batch.word_mask());
    let x = self.context(x, batch, &mask, &batch.readings_cx(mode));
    let [_, _, width] = x.dims();
    let per_word = self
      .projection
      .forward(x.reshape([rows * words, width]), &batch.windows_cx(mode));
    let [_, text] = per_word.dims();

    per_word.reshape([rows, words, text])
  }

  /// `[B, L, d_w]`: the front end's vector of every window of `batch`.
  fn word_vectors(&self, batch: &WindowedBatch, fit: &FitOp, mode: Mode) -> Tensor<3> {
    let windows = fit.forward(&batch.tile());
    let windows = if self.noise {
      noise_like(&windows, &batch.valid, &batch.window_keys, batch.seed)
    } else {
      windows
    };
    let windows = windows.swap_dims(1, 2);
    let cx = batch.windows_cx(mode);
    let words = match (&self.frontend, &self.brain) {
      (Some(frontend), _) => frontend.forward(windows, &cx),
      (None, Some(brain)) => brain.forward(windows, &batch.class, &cx),
      (None, None) => unreachable!("a windowed model has a front end"),
    };
    let [_, width] = words.dims();

    words.reshape([batch.rows, batch.words, width])
  }

  /// `x` through the word stack at each slot's position under `mask`; `x` itself when context is off.
  fn context(&self, x: Tensor<3>, batch: &WindowedBatch, mask: &Tensor<4>, cx: &DropCx<'_>) -> Tensor<3> {
    let Some(stack) = &self.context_encoder else {
      return x;
    };
    let positions = slots(batch.rows, batch.words, reduce_dtype(float_dtype(&x)), &x.device());

    stack.forward(x, &positions, mask, cx)
  }
}

/// The initial scheme of the model: each degree's log-gain starts at zero (every gain one), and the harmonics are
/// drawn as zeros only to be replaced; everything else by [`init::by_role`].
fn scheme(path: &str) -> Scheme {
  match path.rsplit('.').next() {
    // The subject layer's changes start at zero, so every slot starts as the identity.
    Some("log_scale" | "harmonics" | "basis" | "delta") => Scheme::Zeros,
    _ => init::by_role(path),
  }
}

/// `basis` as the constant at `path`: never trained, with the id of its path.
fn constant(path: &str, basis: Tensor<2>) -> Param<Tensor<2>> {
  Param::initialized(init::param_id(path), basis).set_require_grad(false)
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
