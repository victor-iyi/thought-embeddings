//! The feed: a sampler's batches as device tensors, built off the device thread.
//!
//! ```text
//! sampler (pure function of seed, epoch)                         host, integers only
//!   -> StepPlan: reading rows, tiles by ladder shape, word places, loss masks
//! feed worker (one thread, its own bounded rayon pool)
//!   stream:    Frame::pack(rows, None) -> tiles, zero padded       host f32
//!   resident:  nothing to pack: each window's (start, length)      host integers
//!   both:      dropout masks on the host, unless the device builds them
//!   both:      every integer table of the step, its loss masks' too, packed into one side table
//!   windowed:  a feed that only plans lays each step's fixed windows out (one per word slot)     host f32
//!   GradCache: the step cut into chunks, each planned, packed and tabled as a step is
//!   -> bounded channel of `prefetch` steps, a ring of `prefetch + 2` reused buffers
//! device thread: Feed::next_fed uploads the side table once and cuts it, uploads the samples (or gathers them from
//!   the arena), and makes the DeviceBatch (or the chunks) and the StepMasks; Feed::laid_out uploads the windows
//! ```
//!
//! Samples are packed without the fit; [`FitOp`](the_nn::batch::FitOp) applies it on the device from the tables
//! [`FeedSource::fit_tables`] gives, so both feeds run the same device arithmetic and give the same bits. For the
//! same reason a resident [`Arena`] holds no fit, and the feeds of one source can share one ([`Feed::start_with`]).

mod assemble;
mod device;
mod fit;
mod host;
mod job;
mod ladder;
mod masks;
mod plan;
mod side;
mod thread;
pub mod windowed;
mod worker;

use std::sync::Arc;

use the_compute::Compute;
use the_nn::batch::FitTables;
use the_nn::config::ModelConfig;
use the_store::Cancel;
use the_view::Fitted;

pub use crate::keys::FEED_VERSION;
pub use crate::recipe::{FeedMode, MaskSource};
pub use device::{Arena, ArenaId, arena_bytes};
pub use fit::{FitClasses, fit_classes};
pub use ladder::{LEAD, Ladder, Rungs, STRIDE, Shape, StemGeometry, TILE_TOKENS};
pub use masks::MaskSites;
pub use plan::{LossMasks, StepPlan, TilePlan};
pub use worker::{FedStep, Feed};

use device::ArenaPlan;

use crate::error::TrainError;
use crate::guard::TrainFrame;
use crate::parts::LossPart;
use crate::recipe::Recipe;

/// The errors of the `feed` module.
///
/// # Examples
///
/// ```
/// use the_train::feed::FeedError;
///
/// assert_eq!(FeedError::Stopped.to_string(), "the feed's worker stopped");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum FeedError {
  /// A batch no step plan can hold.
  #[error("the feed cannot hold the batch: {0}")]
  Batch(String),

  /// A fit the feed cannot turn into device tables.
  #[error("the feed cannot use the fit: {0}")]
  Fit(String),

  /// An arena too large to number.
  #[error("the arena has too many rows to number: {0}")]
  Arena(String),

  /// An arena handed to a feed that was built from another source, or on another device: never used.
  #[error("the arena handed to the feed was built for another source or device: {0}")]
  OtherArena(String),

  /// A packed epoch outside the training and validation roles.
  #[error("a packed epoch is not a training or validation epoch, and training never reads one")]
  Role,

  /// The worker stopped: it panicked, or the feed was taken apart.
  #[error("the feed's worker stopped")]
  Stopped,

  /// The worker's thread pool could not be made.
  #[error("cannot start the feed's worker pool: {0}")]
  Pool(String),

  /// A batch the windowed layout cannot hold: a reading without words (the windowed layout is tied to words) or an
  /// epoch with no word index.
  #[error("the windowed layout is tied to words: {0}")]
  Windowed(String),
}

/// What a feed reads: a fold as training may see it, each window's fit class, and the fit's device tables.
#[derive(Clone, Debug)]
pub struct FeedSource {
  /// What training may see.
  frame: Arc<TrainFrame>,
  /// Each epoch row's class, indexed by row.
  class_of: Arc<[u16]>,
  /// The fit's tables, one row per class.
  tables: FitTables,
  /// Each epoch row's first row in a resident arena, indexed by row.
  arena_start: Arc<[u32]>,
  /// What a resident arena of this source is built from, before it has a device.
  arena: ArenaPlan,
}

impl FeedSource {
  /// The source over `frame`, the fit `fitted` applied on the device (`None`: no fit).
  ///
  /// # Errors
  ///
  /// [`FeedError::Fit`] for a fit made in another frame or without a group for some epoch's subject;
  /// [`FeedError::Arena`] for more rows than a `u32` numbers; the errors of
  /// [`FitTables::check`](the_nn::batch::FitTables::check).
  pub fn new(frame: Arc<TrainFrame>, fitted: Option<&Fitted>) -> Result<Self, TrainError> {
    let classes = fit::classes(&frame, fitted)?;
    let (arena_start, arena_rows) = device::arena_layout(&frame)?;
    let arena = ArenaPlan::of(&frame, arena_rows);

    Ok(Self {
      frame,
      class_of: classes.class_of.into(),
      tables: classes.tables,
      arena_start: arena_start.into(),
      arena,
    })
  }

  /// What training may see.
  #[must_use]
  pub fn frame(&self) -> &TrainFrame {
    &self.frame
  }

  /// The fit's tables, for [`FitOp::new`](the_nn::batch::FitOp::new): handed over once per run.
  #[must_use]
  pub fn fit_tables(&self) -> &FitTables {
    &self.tables
  }

  /// Epoch `row`'s class: its row of the fit's tables.
  #[must_use]
  pub fn class(&self, row: u32) -> u16 {
    self.class_of.get(row as usize).copied().unwrap_or(0)
  }

  /// Bytes a resident arena of this source takes on the device.
  #[must_use]
  pub fn arena_bytes(&self) -> u64 {
    arena_bytes(self.arena.rows(), self.arena.channels())
  }

  /// The identity of this source's resident arena on the device of `compute`: computed with the source, so a run
  /// that leases, builds and checks its arena hashes the frame's layout once.
  pub(crate) fn arena_id(&self, compute: &Compute) -> ArenaId {
    self.arena.on(compute)
  }
}

/// Uploads a feed made to the device, by kind: the counts a step costs the device thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FeedUploads {
  /// Integer side tables: tile classes, keys and starts, word places and masks, reading keys, loss masks.
  pub side: u64,
  /// Streamed samples and their validity.
  pub samples: u64,
  /// Host dropout masks, one per site and tile.
  pub masks: u64,
  /// Tables uploaded once per feed.
  pub constants: u64,
}

/// How a feed runs: its mode, its pool, its ring, its tiles, its masks and the loss's mask rules.
#[derive(Clone, Debug)]
pub struct FeedOptions {
  /// Resident, stream, or the memory rule's choice.
  pub mode: FeedMode,
  /// Threads of the worker's pool; 0 is `max(2, cores / 4)`.
  pub threads: u32,
  /// Steps built ahead of the device thread.
  pub prefetch: u32,
  /// The tile shapes.
  pub ladder: Ladder,
  /// Where dropout masks are built; `auto` resolves on the feed's device when it starts ([`FeedOptions::host_masks`]).
  pub masks: MaskSource,
  /// The model's dropout sites, for host masks; `None` leaves every mask to the device.
  pub sites: Option<MaskSites>,
  /// The loss's mask rules.
  pub loss: LossMasks,
  /// The run's seed.
  pub seed: u64,
  /// Stops the worker between two tiles.
  pub cancel: Cancel,
  /// Whether the worker only plans: a caller that packs each step itself takes the plans with [`Feed::next_plan`], so
  /// no step is packed or uploaded twice.
  pub plan_only: bool,
  /// Readings per `GradCache` chunk: above 0 the worker cuts each step into chunks of this many readings and packs
  /// each, never the whole step ([`Feed::next_fed`]); 0 packs the step whole. Not read when the feed only plans.
  pub chunk: u32,
  /// Whether the worker builds each step's loss masks ([`Feed::next_fed`]).
  pub step_masks: bool,
  /// A pool the worker runs on, shared with other feeds (a matrix slot's, for every run it trains); `None` builds
  /// one of [`pool_threads`](Self::pool_threads) threads for this feed alone.
  pub pool: Option<Arc<rayon::ThreadPool>>,
  /// The windowed model's window, in samples: a feed that only plans then lays each step's fixed windows out on its
  /// worker too, for the step thread to take with [`Feed::laid_out`]; unless it builds nothing ahead (`prefetch` 0).
  /// `None` for the encoder.
  pub windowed: Option<u32>,
}

impl Default for FeedOptions {
  fn default() -> Self {
    Self {
      mode: FeedMode::Auto,
      threads: 0,
      prefetch: 2,
      ladder: Ladder::default(),
      masks: MaskSource::Auto,
      sites: None,
      loss: LossMasks::default(),
      seed: 0,
      cancel: Cancel::new(),
      plan_only: false,
      chunk: 0,
      step_masks: false,
      pool: None,
      windowed: None,
    }
  }
}

impl FeedOptions {
  /// The options `recipe` gives a run under `seed`: its `[exec]` feed settings, its model's dropout sites, window
  /// bound and stem, its loss's band rules, and the windowed model's window.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::feed::FeedOptions;
  /// use the_train::recipe::Recipe;
  /// use the_train::testing::DEMO_RECIPE;
  ///
  /// let recipe = Recipe::parse(DEMO_RECIPE)?;
  /// let options = FeedOptions::from_recipe(&recipe, 7);
  ///
  /// assert_eq!(options.seed, 7);
  /// assert_eq!(options.windowed, None, "the demo trains the encoder, which lays out no fixed windows");
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  #[must_use]
  pub fn from_recipe(recipe: &Recipe, seed: u64) -> Self {
    let config = recipe.model.config();
    let (max_tokens, windowed) = match &config {
      ModelConfig::Encoder(encoder) => (encoder.max_tokens, None),
      ModelConfig::Windowed(windowed) => (Ladder::default().max_tokens, Some(windowed.window)),
    };
    let LossPart::InfoNce(loss) = &recipe.loss;

    Self {
      mode: recipe.exec.feed,
      threads: recipe.exec.feed_threads,
      prefetch: recipe.exec.prefetch,
      ladder: Ladder::new(&recipe.exec.ladder, max_tokens).with_stem(StemGeometry::of(&config)),
      masks: recipe.exec.masks,
      sites: MaskSites::of(&config),
      loss: LossMasks {
        band: loss.band,
        same_task: loss.same_task,
        min_candidates: loss.min_candidates,
      },
      seed,
      cancel: Cancel::new(),
      plan_only: false,
      chunk: 0,
      step_masks: false,
      pool: None,
      windowed,
    }
  }

  /// Whether the feed's worker draws the dropout masks on the host for a feed on `compute`: [`MaskSource::on`] its
  /// backend, so `auto` is the host on Flex and the device on a GPU.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::feed::{FeedOptions, MaskSource};
  /// use the_train::testing::test_compute;
  ///
  /// let flex = test_compute()?;
  /// let device = FeedOptions { masks: MaskSource::Device, ..FeedOptions::default() };
  ///
  /// assert!(FeedOptions::default().host_masks(&flex), "auto draws on the host on Flex");
  /// assert!(!device.host_masks(&flex), "an explicit choice is kept");
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  #[must_use]
  pub fn host_masks(&self, compute: &Compute) -> bool {
    self.masks.on(compute.identity().id.backend) == MaskSource::Host
  }

  /// Threads of the worker's pool: the setting, or `max(2, cores / 4)` for 0.
  #[must_use]
  pub fn pool_threads(&self) -> usize {
    if self.threads > 0 {
      return self.threads as usize;
    }

    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);

    (cores / 4).max(2)
  }
}

/// The feed mode a run uses: `mode` itself, or for [`FeedMode::Auto`] resident when an arena of `arena_bytes` is at
/// most a quarter of the device's `memory` bytes, else stream (also when the device does not report its memory).
///
/// # Examples
///
/// ```
/// use the_train::feed::{FeedMode, choose_mode};
///
/// assert_eq!(choose_mode(FeedMode::Auto, 1 << 30, Some(1 << 32)), FeedMode::Resident);
/// assert_eq!(choose_mode(FeedMode::Auto, (1 << 30) + 1, Some(1 << 32)), FeedMode::Stream);
/// assert_eq!(choose_mode(FeedMode::Auto, 1, None), FeedMode::Stream);
/// assert_eq!(choose_mode(FeedMode::Resident, u64::MAX, None), FeedMode::Resident);
/// ```
#[must_use]
pub fn choose_mode(mode: FeedMode, arena_bytes: u64, memory: Option<u64>) -> FeedMode {
  match mode {
    FeedMode::Auto => {
      if memory.is_some_and(|memory| arena_bytes.saturating_mul(4) <= memory) {
        FeedMode::Resident
      } else {
        FeedMode::Stream
      }
    }
    chosen => chosen,
  }
}

/// The feed mode `options` resolve to for `source` on the device of `compute`.
#[must_use]
pub fn resolved_mode(source: &FeedSource, options: &FeedOptions, compute: &Compute) -> FeedMode {
  choose_mode(options.mode, source.arena_bytes(), compute.identity().memory_bytes)
}

/// A packed offset as an index.
fn to_usize(offset: u64) -> usize {
  usize::try_from(offset).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests;
