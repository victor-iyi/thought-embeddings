//! What the `feed` and `train` suites share: a synthetic dataset, one fold of it as a training frame, the recipe that
//! frames it, and the pieces of a step built from them.
//!
//! The dataset is the readers of the `view` suite, written in a scratch store by the facade's own writers and sized
//! so that an epoch is a handful of steps. Its windows are short and of one length class, so the token axis of a
//! tile never varies; real lengths come from a built dataset, which the `nn` suite reads with `--corpus`.

use std::cell::OnceCell;
use std::sync::Arc;

use the::compute::Compute;
use the::compute::burn::tensor::{Tensor, TensorData};
use the::nn::batch::{DeviceBatch, FitOp};
use the::nn::config::ModelConfig;
use the::nn::harmonics::MontageBasis;
use the::nn::model::Model;
use the::store::Store;
use the::train::feed::{Feed, FeedMode, FeedOptions, FeedSource, MaskSource, StepPlan};
use the::train::guard::TrainFrame;
use the::train::recipe::Recipe;
use the::train::sampler::{Sampler, sampler};
use the::view::{Fitted, Frame, Splits, View};
use the_train::testing::{DEMO_RECIPE, HASHED_DIM, HashedText, loso};

use crate::error::BenchError;
use crate::scratch::Scratch;
use crate::suites::view::dataset::{DATASET, Readers, Shape};

/// The seed of every run and feed of these suites.
pub(crate) const SEED: u64 = 11;

/// The default recipe, with the smallest text encoder of the registry named: a recipe must name one.
pub(crate) const DEFAULT_RECIPE: &str = "[text]\nmodel = \"tiny-bert\"\n";

/// The subjects of the dataset of a full run: seven train or validate, one is held out.
const SUBJECTS: usize = 8;

/// Sentences a subject reads in one task in a full run: with the default batch, an epoch is about eight steps.
const SENTENCES: usize = 72;

/// The dataset's size: a full run's, or a quick run's few subjects and short sentences.
fn shape(quick: bool) -> Shape {
  if quick {
    Shape {
      subjects: 6,
      sentences: 6,
      words: 5,
      channels: 4,
    }
  } else {
    Shape {
      subjects: SUBJECTS,
      sentences: SENTENCES,
      ..Shape::FULL
    }
  }
}

/// One fold of the synthetic dataset as training may see it, and what a step is built from.
pub(crate) struct Rig {
  /// The dataset and its store.
  readers: Readers,
  /// The recipe: the demo's tiny sizes in a quick run, the defaults in a full one.
  pub(crate) recipe: Recipe,
  /// The folded frame, for packing as the stream feed does.
  pub(crate) frame: Frame,
  /// The fold's splits.
  pub(crate) splits: Splits,
  /// The fit, a z-score over the fold.
  pub(crate) fitted: Fitted,
  /// What training may see.
  pub(crate) train: Arc<TrainFrame>,
  /// The device.
  pub(crate) compute: &'static Compute,
  /// The size the dataset has.
  pub(crate) shape: Shape,
  /// Whether this is a quick run.
  pub(crate) quick: bool,
}

impl Rig {
  /// The dataset written in a scratch store, and fold 0 of it framed and fitted as the recipe says.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] if the recipe does not read, and the errors of the dataset, the view and the guard.
  pub(crate) fn build(scratch: &Scratch, compute: &'static Compute, quick: bool) -> Result<Self, BenchError> {
    let shape = shape(quick);
    let readers = Readers::write(scratch, shape)?;

    let text = if quick { DEMO_RECIPE } else { DEFAULT_RECIPE };
    let mut recipe = Recipe::parse(text).map_err(BenchError::other)?;

    // One epoch a run: a step of the suites is an update, and a run of them is as long as its one epoch.
    recipe = recipe
      .with("budget.epochs", serde_json::json!(1))
      .map_err(BenchError::other)?;

    let view = View::open(readers.store(), DATASET)?;
    let stream = view.stream(the::ir::StreamKind::Neural)?.to_owned();
    let unit = recipe.unit_kind();

    let epochs = view.epochs(&recipe.epoch(&stream).map_err(BenchError::other)?)?;
    let masks = view.masks(&epochs, unit)?;
    let splits = view.splits(&loso().split(&recipe).map_err(BenchError::other)?)?;
    let frame = view.frame(&epochs, &recipe.signal())?.fold(&masks, &splits, 0)?;

    let spec = recipe
      .fit_spec()
      .ok_or_else(|| BenchError::other("the recipe has no fit to apply"))?;
    let fitted = frame.fit(&spec)?;
    let train = Arc::new(TrainFrame::new(frame.clone(), &splits).map_err(BenchError::other)?);

    Ok(Self {
      readers,
      recipe,
      frame,
      splits,
      fitted,
      train,
      compute,
      shape,
      quick,
    })
  }

  /// The store that holds the dataset, its views and everything a run publishes.
  pub(crate) fn store(&self) -> &Store {
    self.readers.store()
  }

  /// The model's configuration.
  pub(crate) fn config(&self) -> ModelConfig {
    self.recipe.model.config()
  }

  /// A source over the fold, with its fit's tables.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] for a fit the feed cannot turn into tables.
  pub(crate) fn source(&self) -> Result<FeedSource, BenchError> {
    FeedSource::new(Arc::clone(&self.train), Some(&self.fitted)).map_err(BenchError::other)
  }

  /// The sampler of the recipe under `seed`.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] if the fold has nothing to sample.
  pub(crate) fn sampler(&self, seed: u64) -> Result<Arc<dyn Sampler>, BenchError> {
    sampler(&self.train, &self.recipe.sampler, seed).map_err(BenchError::other)
  }

  /// The feed options of the recipe's exec settings, with the mode and mask source named, and at most a few threads.
  pub(crate) fn options(&self, mode: FeedMode, masks: MaskSource) -> FeedOptions {
    FeedOptions {
      mode,
      masks,
      ..FeedOptions::from_recipe(&self.recipe, SEED)
    }
  }

  /// A feed over the fold from its first step, under `options`.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] for a source, a sampler or a feed that cannot be made.
  pub(crate) fn feed(&self, options: &FeedOptions) -> Result<Feed, BenchError> {
    Feed::start(
      self.source()?,
      self.sampler(options.seed)?,
      (0, 0),
      options,
      self.compute,
    )
    .map_err(BenchError::other)
  }

  /// The montage's harmonic basis at the model's degree, over the frame's channels.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] if the frame's positions are not complete or the basis cannot be made.
  pub(crate) fn montage(&self) -> Result<MontageBasis, BenchError> {
    let positions = self.frame.positions()?;

    let degree = match self.config() {
      ModelConfig::Encoder(encoder) => encoder.degree,
      ModelConfig::Windowed(windowed) => windowed.degree,
    };

    MontageBasis::from_positions(self.frame.channels(), &positions.xyz, degree).map_err(BenchError::other)
  }

  /// A model of the recipe under `seed`, on the training device.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] if the montage or the model cannot be made.
  pub(crate) fn model(&self, seed: u64) -> Result<Model, BenchError> {
    Model::build(
      &self.config(),
      &self.montage()?,
      self.frame.rate_hz(),
      HASHED_DIM,
      seed,
      self.compute,
    )
    .map_err(BenchError::other)
  }

  /// The fit as `feed` hands it over, on the device.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] if the tables do not fit the device.
  pub(crate) fn fit(&self, feed: &Feed) -> Result<FitOp, BenchError> {
    FitOp::new(feed.source().fit_tables(), self.compute).map_err(BenchError::other)
  }

  /// The text vector of every stimulus of the splits, `[stimuli, d_e]`, on the device.
  pub(crate) fn texts(&self) -> Tensor<2> {
    let values: Vec<f32> = self
      .splits
      .stimuli()
      .iter()
      .flat_map(|&id| HashedText::vector(id))
      .collect();

    Tensor::<2>::from_data(
      TensorData::new(values, [self.splits.stimuli().len(), HASHED_DIM]),
      self.compute.device(),
    )
  }

  /// The updates one epoch of the recipe holds.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] if the fold has nothing to sample.
  pub(crate) fn updates(&self) -> Result<u64, BenchError> {
    let epochs = u64::from(self.recipe.budget.epochs);

    Ok(self.sampler(SEED)?.total(epochs))
  }
}

/// The rig of a suite, made the first time a benchmark asks for it, so a run whose filters leave out every benchmark
/// that needs it never writes the dataset.
// A cell rather than an `Option` behind `&mut self`, so the rig a benchmark asks for can outlive that benchmark's
// closure: two benchmarks can then share one run trained on it.
pub(crate) struct LazyRig {
  /// The rig, once made.
  rig: OnceCell<Rig>,
  /// The device it is made on.
  compute: &'static Compute,
  /// Whether this is a quick run.
  quick: bool,
}

impl LazyRig {
  /// No rig yet; one on `compute`, at a quick run's sizes when `quick`, when first asked for.
  pub(crate) const fn new(compute: &'static Compute, quick: bool) -> Self {
    Self {
      rig: OnceCell::new(),
      compute,
      quick,
    }
  }

  /// The rig, made in `scratch` if this is the first call.
  ///
  /// # Errors
  ///
  /// As [`Rig::build`].
  pub(crate) fn get(&self, scratch: &Scratch) -> Result<&Rig, BenchError> {
    if let Some(rig) = self.rig.get() {
      return Ok(rig);
    }

    let rig = Rig::build(scratch, self.compute, self.quick)?;

    Ok(self.rig.get_or_init(|| rig))
  }

  /// The rig, if a benchmark has made it.
  pub(crate) fn built(&self) -> Option<&Rig> {
    self.rig.get()
  }
}

/// The rig of a quick run on Flex, for a unit test that runs one of the suites' checks without a suite.
///
/// # Errors
///
/// As [`Rig::build`], and [`BenchError::NoScratch`] outside a workspace.
#[cfg(test)]
pub(crate) fn for_tests() -> Result<Rig, BenchError> {
  Rig::build(
    &Scratch::under(Some(the::store::scratch_root()?)),
    crate::suites::compute::device::for_tests()?,
    true,
  )
}

/// The first item `take` yields within two epochs: an epoch may end before a step, never two in a row.
///
/// # Errors
///
/// `take`'s errors, and [`BenchError::Other`] naming `what` when two epochs in a row end without one.
fn within_two_epochs<T>(mut take: impl FnMut() -> Result<Option<T>, BenchError>, what: &str) -> Result<T, BenchError> {
  for _ in 0..2 {
    if let Some(item) = take()? {
      return Ok(item);
    }
  }

  Err(BenchError::other(format!(
    "the feed ended two epochs in a row without a {what}"
  )))
}

/// The next step of `feed`, past the end of an epoch.
///
/// # Errors
///
/// [`BenchError::Other`] for a feed that fails or holds no batch for two epochs in a row.
pub(crate) fn next(feed: &mut Feed) -> Result<(DeviceBatch, Arc<StepPlan>), BenchError> {
  within_two_epochs(|| feed.next().map_err(BenchError::other), "batch")
}

/// The next step's plan of a feed that only plans, past the end of an epoch.
///
/// # Errors
///
/// As [`next`].
pub(crate) fn next_plan(feed: &mut Feed) -> Result<Arc<StepPlan>, BenchError> {
  within_two_epochs(|| feed.next_plan().map_err(BenchError::other), "plan")
}
