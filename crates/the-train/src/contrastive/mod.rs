//! The contrastive training program: [`ContrastiveFit`] trains the thought encoder towards frozen text vectors on the
//! training readings of one fold, and scores it for selection on the fold's validation readings through Verdict.
//!
//! [`run`] prepares a run's inputs (views, the fold's frame, the fit, the text targets), computes its bill and key,
//! and hands the lifecycle a builder for the program; the lifecycle does the rest (states, events, pause, resume,
//! the record).
//!
//! | Part | What it holds |
//! | --- | --- |
//! | Model | the encoder (or the windowed model), on the training device |
//! | Objective | the learned logit scale and the loss's weights |
//! | Stepper | `AdamW`, the schedule, clipping, accumulation, the scalar ring |
//! | Feed | the sampler's batches as device tensors, started at the cursor |
//! | Scorer | the validation readings, gallery and floors, scored through Verdict |

mod embed;
mod feeding;
mod fold;
mod inputs;
mod load;
mod pass;
mod plain;
mod program;
mod run;
mod schedule;
mod score;
mod startup;
mod state;
mod warm;
mod words;

use std::sync::Arc;

use burn::tensor::Tensor;
use the_compute::Compute;
use the_nn::batch::FitOp;
use the_nn::config::ModelConfig;
use the_nn::harmonics::MontageBasis;
use the_nn::model::Model;
use the_store::Key;
use the_verdict::ModelFit;

pub use embed::QueuedEmbedding;
pub use load::{LoadedModel, OptimiserState, Weights, last_state, load_model};
pub use plain::{FrameModel, MODEL_EMBEDDINGS_KIND, ModelEmbedded, embed_with, model_for};
#[cfg(feature = "testing")]
pub use run::program;
pub use run::{Prepared, prepare_run, run, run_bill, run_key, run_prepared, run_with, stopped_spec};
pub use warm::{WarmReport, WarmShape, WarmTile, warm, warm_runs};

pub(crate) use inputs::{Inputs, Text, montage, on_tasks, prepare, resolve};
pub(crate) use load::{model_only, rebuilt};
pub(crate) use run::{card_field, card_spec, planned_inputs, run_planned, text_table};
pub(crate) use score::{Ask, Scorer};
pub(crate) use state::read as read_state_file;
pub(crate) use words::fold_readings;

use crate::feed::{Arena, Feed, FeedOptions, FeedSource, windowed::WindowedHost};
use crate::matrix::Arenas;
use crate::objective::Objective;
use crate::optim::Stepper;
use crate::recipe::Recipe;
use crate::sampler::Sampler;
use schedule::Schedule;
use score::Built;

/// The errors of the `contrastive` module.
///
/// # Examples
///
/// ```
/// use the_train::contrastive::ContrastiveError;
///
/// let error = ContrastiveError::Validators { spec: vec!["s2".into()], fold: vec!["s3".into(), "s4".into()] };
///
/// assert_eq!(error.to_string(), "the run names validators s2, but its fold names s3, s4");
///
/// // A provider's error stays the cause, so a chain shows why it could not resolve.
/// let offline = std::io::Error::new(std::io::ErrorKind::NotConnected, "the model's files are not cached");
/// let error = ContrastiveError::Resolve { model: "e5-base-v2".into(), source: Box::new(offline) };
///
/// assert_eq!(
///   the_store::WithCauses(&error).to_string(),
///   "cannot resolve the text targets of e5-base-v2: the model's files are not cached"
/// );
/// ```
#[derive(Debug, thiserror::Error)]
pub enum ContrastiveError {
  /// The held-out subject names no fold of the protocol's splits.
  #[error("no fold of the protocol holds out subject {held_out}")]
  NoFold {
    /// The held-out subject.
    held_out: String,
  },

  /// The run selects on its own held-out subject.
  #[error("the run validates on subject {subject}, which it holds out: selection would see the held-out readings")]
  HeldOutValidates {
    /// The held-out subject.
    subject: String,
  },

  /// The run's validators are not the ones the fold names.
  #[error("the run names validators {}, but its fold names {}", .spec.join(", "), .fold.join(", "))]
  Validators {
    /// The run's.
    spec: Vec<String>,
    /// The fold's.
    fold: Vec<String>,
  },

  /// The text targets cannot be had or read.
  #[error("cannot use the text targets: {0}")]
  Text(String),

  /// The text provider could not resolve the targets of a text model; the provider's error is the source.
  #[error("cannot resolve the text targets of {model}")]
  Resolve {
    /// The text model.
    model: String,
    /// The provider's error.
    #[source]
    source: the_store::BoxError,
  },

  /// The store's copy of the text targets is not the one the run's bill recorded.
  #[error("text targets {key} hold vectors {found}, but the run's bill recorded {recorded}: this store's copy differs")]
  TextChanged {
    /// The targets' key.
    key: Key,
    /// The group hash the bill recorded.
    recorded: Key,
    /// The group hash this store holds.
    found: Key,
  },

  /// An input the run reads is not in the store.
  #[error("the {what} {key} are not in this store")]
  Missing {
    /// What it is.
    what: &'static str,
    /// Its key.
    key: Key,
  },

  /// A value of the IR's vocabulary that does not read.
  #[error("the IR has no {0}")]
  Ir(String),

  /// A run with nothing to train.
  #[error("the run has nothing to train: {0}")]
  Empty(String),

  /// A recipe this program cannot run.
  #[error("{0}")]
  Unsupported(String),

  /// A tensor that cannot be read back to the host.
  #[error("cannot read a tensor back from the device: {0}")]
  Read(String),

  /// A state's cursor that does not read or does not fit the run.
  #[error("the state's cursor does not fit the run: {0}")]
  Cursor(String),

  /// A state made over another montage than the run's frame has.
  #[error("the state was made over another montage than the run's frame, so it is another run's state")]
  Montage,

  /// The model or the objective is out of the program while it steps: a step failed half way.
  #[error("the model is not in the program, since a step failed half way")]
  Taken,

  /// A card that has no rank percentile to select by.
  #[error("the validation card has no rank percentile to select by")]
  NoMetric,

  /// A run's record that does not say what run it is.
  #[error("record {key} does not say what run it is: {reason}")]
  Record {
    /// The record.
    key: Key,
    /// What is missing.
    reason: String,
  },
}

/// The contrastive program: a model, its objective and stepper, the fold's feed, the text targets on the device, and
/// the validation scorer, at a place in the run's plan.
///
/// One update is one unit: `optim.accumulate` batches. The lifecycle drives it; nothing in it publishes a state.
pub struct ContrastiveFit {
  /// The run's recipe, with the exec settings it runs under.
  recipe: Recipe,
  /// The run's seed.
  seed: u64,
  /// The device.
  compute: Compute,
  /// What the feed reads: the fold as training may see it.
  source: FeedSource,
  /// The sampler.
  sampler: Arc<dyn Sampler>,
  /// The feed's options.
  options: FeedOptions,
  /// The feed, started at the cursor on the first slice.
  feed: Option<Feed>,
  /// The worker's pool its resident arena is leased from; `None` outside a worker: the feed builds its own.
  arenas: Option<Arc<Arenas>>,
  /// The arena leased from `arenas`, held until the program ends so a feed started again reads it too.
  arena: Option<Arc<Arena>>,
  /// The model; out only while a step holds it.
  model: Option<Model>,
  /// The newest best not yet sealed: a device clone of the model then, and the cursor of that moment.
  best: Option<(Model, serde_json::Value)>,
  /// The objective; out only while a step holds it.
  objective: Option<Objective>,
  /// The optimiser.
  stepper: Stepper,
  /// The fit, on the device.
  fit: FitOp,
  /// The text targets, `[stimuli, d_e]`: row `i` is the vector of stimulus row `i` of the splits; for word readings
  /// the word table, `[words, d_e]`.
  texts: Tensor<2>,
  /// For word readings (`view.unit = "word"`), each epoch row's row of the word table; `None` for sentence readings.
  words: Option<Arc<[u32]>>,
  /// The montage the model was built over.
  montage: MontageBasis,
  /// Batches, updates and evaluations.
  schedule: Schedule,
  /// Updates done.
  done: u64,
  /// Batches read.
  step: u64,
  /// Updates between two reads of the scalar ring.
  log_every: u64,
  /// Readings per `GradCache` chunk; 0 is off.
  chunk: usize,
  /// The windowed model's window and buffers, for that model.
  windowed: Option<(usize, WindowedHost)>,
  /// Readings packed by role.
  packed: [u64; 4],
  /// The validation scorer.
  scorer: Scorer,
  /// What validation embeds and scores.
  validation: Validation,
}

impl std::fmt::Debug for ContrastiveFit {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("ContrastiveFit")
      .field("done", &self.done)
      .field("step", &self.step)
      .field("total", &self.schedule.total)
      .finish_non_exhaustive()
  }
}

/// What validation scores: the gallery, built once per run, the readings embedded, the model fit.
#[derive(Clone, Debug)]
struct Validation {
  /// The gallery over the validation readings (the queries) and the training and validation readings (the
  /// candidates), with its candidate texts' vectors for a text gallery.
  built: Built,
  /// The readings embedded, rising: the queries, and for a reader gallery the training readings too.
  rows: Vec<usize>,
  /// Their units, in the same order.
  units: Vec<u32>,
  /// Who the model trained on: the training subjects.
  model: ModelFit,
  /// Bootstrap resamples of a validation interval.
  resamples: u32,
}

/// The windowed model's window and fresh buffers, `None` for the encoder.
pub(crate) fn windowed_layout(config: &ModelConfig) -> Option<(usize, WindowedHost)> {
  match config {
    ModelConfig::Encoder(_) => None,
    ModelConfig::Windowed(windowed) => Some((windowed.window as usize, WindowedHost::default())),
  }
}
