//! [`Feed`]: the worker thread that plans and packs steps ahead, and the device-thread side that uploads them.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

use rayon::{ThreadPool, ThreadPoolBuilder};
use the_compute::Compute;
use the_nn::batch::DeviceBatch;
use the_store::Cancel;

use burn::tensor::Tensor;

use super::device::{Arena, PackedArena};
use super::host::HostStep;
use super::job::{Hold, Job, Message};
use super::masks::MaskSites;
use super::plan::{PlanScratch, Planner, StepPlan};
use super::thread::{StepThread, feed_side};
use super::{FeedError, FeedMode, FeedOptions, FeedSource, FeedUploads, resolved_mode};
use crate::error::TrainError;
use crate::sampler::Sampler;

mod ahead;
mod fed;
mod laid;
mod oneoff;

pub use fed::FedStep;

/// The channels between the device thread and the worker; dropped first when the feed is, so the worker stops.
struct Channels {
  /// Planned steps, at most `prefetch` waiting.
  ready: Receiver<Message>,
  /// Ring slots going back to the worker.
  free: SyncSender<Box<HostStep>>,
  /// Plans going back to the worker for reuse.
  plans: SyncSender<StepPlan>,
}

/// Batches of a sampler as device tensors, planned and packed ahead on a worker thread, uploaded on the device thread:
/// every integer table of a step (and its loss masks', when the feed builds them) in one side table, uploaded once.
///
/// The worker runs on its own pool of `threads` threads, never the caller's: a step slowed by about half while every
/// core built batches, because the device thread and the backend's own threads were starved. A ring of
/// `prefetch + 2` host slots circulates between the two threads: their tile and mask lists, and the worker's plan
/// scratch, stop growing once every slot has held the largest step, and each slot keeps its packing buffer for reuse
/// (its size is not readable, so [`ring_bytes`](Self::ring_bytes) leaves it out). Each step's sample, validity and
/// mask bytes are not kept: they are made on the worker and move into the device batch without a copy, as the
/// tensors' storage.
pub struct Feed {
  /// The channels; `None` only while the feed is dropped.
  channels: Option<Channels>,
  /// The worker thread.
  worker: Option<JoinHandle<()>>,
  /// Stops the worker when the feed is dropped.
  stop: Cancel,
  /// The source.
  source: FeedSource,
  /// The plan builder, also used for one-off batches.
  planner: Planner,
  /// The worker's pool, also used for one-off batches.
  pool: Arc<ThreadPool>,
  /// The arena, in resident mode: built by this feed, or handed in and shared with other feeds of the same source.
  arena: Option<Arc<Arena>>,
  /// The mode in use: resident or stream.
  mode: FeedMode,
  /// Whether masks are built on the host.
  host_masks: bool,
  /// The dropout sites host masks are built for, when they are.
  sites: Option<MaskSites>,
  /// The run's seed.
  seed: u64,
  /// The options' cancel token.
  cancel: Cancel,
  /// The device.
  compute: Compute,
  /// The buffers of one-off batches.
  eval: (HostStep, PlanScratch),
  /// A plan given back, kept for the next one-off batch.
  spare: Option<StepPlan>,
  /// The worker's sum of windows refused for their length, up to the last step received.
  refused: u64,
  /// The bytes each ring slot held when it was last received, by its place in the ring.
  slots: Vec<usize>,
  /// The bytes the worker's plan scratch held after the last step received.
  scratch_bytes: usize,
  /// Whether the worker only plans: steps are taken with [`next_plan`](Self::next_plan).
  plan_only: bool,
  /// Set while the worker holds before its next step.
  hold: Arc<Hold>,
  /// Uploads made so far, by kind.
  uploads: FeedUploads,
  /// Readings per `GradCache` chunk the worker cuts each step into; 0 makes each step's batch whole.
  chunk: usize,
  /// The most readings a step holds: the last row of the log table.
  most: usize,
  /// The log table of the loss masks' offsets, uploaded once, at the first step that needs it.
  ln_table: Option<Tensor<1>>,
  /// The one-off batch being packed ahead on the pool, if any.
  ahead: Option<ahead::Ahead>,
  /// The thread that started the feed: every upload of its steps runs here, on its device stream.
  owner: StepThread,
  /// The ring slot of the last plan handed out, while the windowed layout the worker made of it waits to be taken
  /// ([`laid_out`](Self::laid_out)); behind a cell because the step thread takes it through a shared borrow.
  laid: RefCell<Option<Box<HostStep>>>,
}

impl Feed {
  /// Starts a feed of `sampler`'s batches over `source`, from step `from` = (epoch, batch index), on the device of
  /// `compute`. In resident mode the arena is built first: packed on the feed's pool, uploaded on the calling thread.
  ///
  /// The calling thread is the feed's step thread: every upload of its steps runs there, on the device stream they
  /// are read on, and each call that uploads must come from it.
  ///
  /// # Errors
  ///
  /// [`FeedError::Pool`] when the worker's pool or thread cannot be made; the errors of [`Arena::build`].
  ///
  /// # Panics
  ///
  /// In debug builds, a later call that uploads ([`next`](Self::next), [`next_fed`](Self::next_fed),
  /// [`batch_of`](Self::batch_of) and the other one-off batches) from any other thread.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use std::sync::Arc;
  ///
  /// use the_train::feed::{Feed, FeedMode, FeedOptions, FeedSource};
  /// use the_train::guard::TrainFrame;
  /// use the_train::sampler::UniformSampler;
  /// use the_view::{Epoch, Protocol, Signal, Split, View, testing};
  ///
  /// let root = testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::readers(&store, "readers")?;
  ///
  /// let sentence = || serde_json::from_value(serde_json::json!("sentence"));
  /// let view = View::open(&store, "readers")?;
  /// let epochs = view.epochs(&Epoch::new(sentence()?, "eeg"))?;
  /// let masks = view.masks(&epochs, sentence()?)?;
  /// let splits = view.splits(&Split::new(Protocol::Loso, sentence()?))?;
  /// let frame = TrainFrame::new(view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?, &splits)?;
  /// let sampler = Arc::new(UniformSampler::new(&frame, 4, 42)?);
  /// let source = FeedSource::new(Arc::new(frame), None)?;
  /// let options = FeedOptions { mode: FeedMode::Stream, ..FeedOptions::default() };
  ///
  /// // This thread starts the feed, so its steps are uploaded and read here.
  /// let mut feed = Feed::start(source, sampler, (0, 0), &options, &the_train::testing::test_compute()?)?;
  ///
  /// assert!(feed.next()?.is_some(), "the first epoch has a step");
  /// # Ok(())
  /// # }
  /// ```
  pub fn start(
    source: FeedSource,
    sampler: Arc<dyn Sampler>,
    from: (u64, u64),
    options: &FeedOptions,
    compute: &Compute,
  ) -> Result<Self, TrainError> {
    Self::start_with(source, sampler, from, options, compute, None)
  }

  /// [`start`](Self::start), reading the resident arena `arena` when one is handed in instead of building its own: an
  /// arena already on the device, shared with other feeds of the same source. It is checked to be this source's
  /// arena on this device first. In stream mode `arena` is not read.
  ///
  /// # Errors
  ///
  /// [`FeedError::OtherArena`] for an arena built from another source or on another device; as
  /// [`start`](Self::start) otherwise.
  pub fn start_with(
    source: FeedSource,
    sampler: Arc<dyn Sampler>,
    from: (u64, u64),
    options: &FeedOptions,
    compute: &Compute,
    arena: Option<Arc<Arena>>,
  ) -> Result<Self, TrainError> {
    Self::start_cancellable(source, sampler, from, options, compute, arena, &options.cancel)
  }

  /// [`start_with`](Self::start_with), its resident arena built under `build` rather than the options' cancel token:
  /// a run's own interrupt stops the build of a whole fold, while the token that stops one batch stays the options'.
  ///
  /// # Errors
  ///
  /// [`TrainError::Cancelled`] when `build` fires during the arena's build; as [`start_with`](Self::start_with)
  /// otherwise.
  pub(crate) fn start_cancellable(
    source: FeedSource,
    sampler: Arc<dyn Sampler>,
    from: (u64, u64),
    options: &FeedOptions,
    compute: &Compute,
    arena: Option<Arc<Arena>>,
    build: &Cancel,
  ) -> Result<Self, TrainError> {
    let owner = StepThread::current();
    let mode = resolved_mode(&source, options, compute);
    let given = match (mode, arena) {
      (FeedMode::Resident, Some(arena)) => Some(checked(arena, &source, compute)?),
      _ => None,
    };

    let pool = match &options.pool {
      Some(pool) => Arc::clone(pool),
      None => Arc::new(
        ThreadPoolBuilder::new()
          .num_threads(options.pool_threads())
          .thread_name(|index| format!("feed-{index}"))
          .build()
          .map_err(|error| FeedError::Pool(error.to_string()))?,
      ),
    };
    let arena = match (mode, given) {
      (FeedMode::Resident, Some(arena)) => Some(arena),
      (FeedMode::Resident, None) => {
        // Packed on the pool; uploaded here, on the step thread, whose stream reads the arena.
        let packed =
          pool.install(|| feed_side(|| PackedArena::pack(source.frame(), source.arena_id(compute), build)))?;

        Some(Arc::new(packed.upload(compute, owner)))
      }
      (FeedMode::Auto | FeedMode::Stream, _) => None,
    };
    let host_masks = options.host_masks(compute);
    let planner = Planner {
      frame: Arc::clone(&source.frame),
      ladder: options.ladder.clone(),
      loss: options.loss,
      class_of: Arc::clone(&source.class_of),
      arena_start: Arc::clone(&source.arena_start),
    };

    let ring = options.prefetch as usize + 2;
    let (ready_tx, ready) = sync_channel(options.prefetch as usize);
    let (free, free_rx) = sync_channel(ring);
    let (plans, plans_rx) = sync_channel(ring);

    for id in 0..ring {
      free.send(Box::new(HostStep::new(id))).map_err(|_| FeedError::Stopped)?;
    }

    let stop = Cancel::new();
    let hold = Arc::new(Hold::new(stop.clone()));
    let chunk = if options.plan_only { 0 } else { options.chunk as usize };
    let most = sampler.batch_size() as usize;
    let job = Job {
      planner: planner.clone(),
      sampler,
      from,
      pool: Arc::clone(&pool),
      sites: if host_masks && !options.plan_only && chunk == 0 {
        options.sites.clone()
      } else {
        None
      },
      stream: mode != FeedMode::Resident && !options.plan_only,
      batches: !options.plan_only,
      chunk,
      step_masks: options.step_masks,
      // With nothing built ahead there is nothing to overlap: such a feed (an embedding's) lays out no step.
      window: options
        .windowed
        .filter(|_| options.plan_only && options.prefetch > 0)
        .map(|window| window as usize),
      seed: options.seed,
      cancel: options.cancel.clone(),
      stop: stop.clone(),
      hold: Arc::clone(&hold),
    };
    let worker = std::thread::Builder::new()
      .name("feed".to_owned())
      .spawn(move || feed_side(|| job.run(&ready_tx, &free_rx, &plans_rx)))
      .map_err(|error| FeedError::Pool(error.to_string()))?;

    Ok(Self {
      channels: Some(Channels { ready, free, plans }),
      worker: Some(worker),
      stop,
      source,
      planner,
      pool,
      arena,
      mode,
      host_masks,
      sites: if host_masks { options.sites.clone() } else { None },
      seed: options.seed,
      cancel: options.cancel.clone(),
      compute: compute.clone(),
      eval: (HostStep::default(), PlanScratch::default()),
      spare: None,
      refused: 0,
      slots: vec![0; ring],
      scratch_bytes: 0,
      plan_only: options.plan_only,
      hold,
      uploads: FeedUploads::default(),
      chunk,
      most,
      ln_table: None,
      ahead: None,
      owner,
      laid: RefCell::new(None),
    })
  }

  /// The next step's device batch and its plan, or `None` at the end of the epoch (the call after it starts the next
  /// one). Called on the device thread.
  ///
  /// Not an [`Iterator`]: a step fails with an error, and `None` ends an epoch, not the feed.
  ///
  /// # Errors
  ///
  /// The worker's error, which stops it; [`FeedError::Stopped`] once it has stopped; [`FeedError::Batch`] for a feed
  /// that only plans, or that cuts its steps into chunks.
  #[expect(
    clippy::should_implement_trait,
    reason = "a feed's `None` ends an epoch, not the sequence, and each step can fail"
  )]
  pub fn next(&mut self) -> Result<Option<(DeviceBatch, Arc<StepPlan>)>, TrainError> {
    if self.plan_only {
      return Err(
        FeedError::Batch("a feed that only plans hands out plans: take them with `next_plan`".to_owned()).into(),
      );
    }

    if self.chunk > 0 {
      return Err(
        FeedError::Batch("a feed that cuts its steps into chunks hands them out with `next_fed`".to_owned()).into(),
      );
    }

    let Some(fed) = self.next_fed()? else {
      return Ok(None);
    };
    let batch = fed.batch.ok_or(FeedError::Stopped)?;

    Ok(Some((batch, fed.plan)))
  }

  /// The next step's plan alone, or `None` at the end of the epoch, from a feed started with
  /// [`FeedOptions::plan_only`]: the caller packs the step itself (as [`batch_padded`](Self::batch_padded) does, a
  /// piece at a time). Called on the device thread.
  ///
  /// # Errors
  ///
  /// [`FeedError::Batch`] for a feed that packs its steps; as [`next`](Self::next) otherwise.
  pub fn next_plan(&mut self) -> Result<Option<Arc<StepPlan>>, TrainError> {
    if !self.plan_only {
      return Err(FeedError::Batch("a feed that packs its steps hands them out with `next`".to_owned()).into());
    }

    let channels = self.channels.as_ref().ok_or(FeedError::Stopped)?;
    let message = channels.ready.recv().map_err(|_| FeedError::Stopped)?;

    match message {
      Message::Step(slot, plan, scratch_bytes) => {
        self.refused += u64::from(plan.refused);
        self.scratch_bytes = scratch_bytes;

        if let Some(bytes) = self.slots.get_mut(slot.id) {
          *bytes = slot.capacity();
        }

        // A slot whose windows were laid out waits for the step thread to take them; the one before it, never
        // taken, goes back to the ring.
        let back = if slot.windowed.is_built() {
          self.laid.get_mut().replace(slot)
        } else {
          Some(slot)
        };

        if let Some(back) = back {
          let _ = channels.free.try_send(back);
        }

        Ok(Some(Arc::new(*plan)))
      }
      Message::End => Ok(None),
      Message::Failed(error) => Err(error),
    }
  }

  /// Holds the worker before its next step (`true`), or lets it go on (`false`): a step it is building is finished
  /// first, and one-off batches are not held.
  pub fn hold(&self, on: bool) {
    self.hold.set(on);
  }

  /// Gives a plan back once its step is done, so its buffers are reused: by the next one-off batch while none is
  /// kept for it, else by the worker.
  pub fn recycle(&mut self, plan: Arc<StepPlan>) {
    // The step is done: windows laid out for it and never taken go back to the worker.
    if self
      .laid
      .get_mut()
      .as_ref()
      .is_some_and(|slot| slot.windowed.is_of(&plan))
      && let (Some(slot), Some(channels)) = (self.laid.get_mut().take(), self.channels.as_ref())
    {
      let _ = channels.free.try_send(slot);
    }

    let Ok(plan) = Arc::try_unwrap(plan) else {
      return;
    };

    if self.spare.is_none() {
      self.spare = Some(plan);
    } else if let Some(channels) = self.channels.as_ref() {
      let _ = channels.plans.try_send(plan);
    }
  }

  /// The mode in use: [`FeedMode::Resident`] or [`FeedMode::Stream`].
  #[must_use]
  pub const fn mode(&self) -> FeedMode {
    self.mode
  }

  /// The source.
  #[must_use]
  pub const fn source(&self) -> &FeedSource {
    &self.source
  }

  /// The arena, in resident mode.
  #[must_use]
  pub fn arena(&self) -> Option<&Arena> {
    self.arena.as_deref()
  }

  /// Uploads made so far, by kind.
  #[cfg(feature = "testing")]
  #[must_use]
  pub const fn uploads(&self) -> FeedUploads {
    self.uploads
  }

  /// Windows refused for their length in the steps received so far.
  #[must_use]
  pub const fn refused(&self) -> u64 {
    self.refused
  }

  /// Bytes the ring keeps: every slot as it was last received, and the worker's plan scratch. Not counted: the bytes
  /// moved into device batches, and the tiles that travel with plans; a slot not yet received counts 0.
  #[must_use]
  pub fn ring_bytes(&self) -> usize {
    self.slots.iter().sum::<usize>() + self.scratch_bytes
  }

  /// Bytes the one-off batch buffers keep: the slot, the plan scratch, and the plan given back for reuse, if any.
  #[must_use]
  pub fn eval_bytes(&self) -> usize {
    self.eval.0.capacity() + self.eval.1.capacity() + self.spare.as_ref().map_or(0, StepPlan::capacity)
  }
}

impl Drop for Feed {
  fn drop(&mut self) {
    self.stop.cancel();
    self.hold.set(false);

    // Closing the channels unblocks the worker wherever it waits.
    self.channels = None;

    if let Some(worker) = self.worker.take() {
      let _ = worker.join();
    }
  }
}

impl std::fmt::Debug for Feed {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Feed")
      .field("mode", &self.mode)
      .field("host_masks", &self.host_masks)
      .field("refused", &self.refused)
      .finish_non_exhaustive()
  }
}

// A shared arena was uploaded on the thread of the run that first leased it, and this feed reads it from its own
// thread's stream. The backend orders that read after the upload: Burn's fusion layer gives a tensor cloned on
// another thread's stream a shared view of its buffer, draining the stream that writes it first (burn-fusion's
// `MultiStream`), and CubeCL flushes the stream that wrote a buffer to an event that the reading stream waits on before
// it binds the buffer (cubecl-server's `MultiStream::resolve`). Flex computes each operation when it is made, on no
// stream. So the one rule to check here is the device: an arena is read only on the device it was uploaded to, which
// its identity holds.
/// `arena`, once it is checked to be the arena of `source` on the device of `compute`: an arena uploaded on any step
/// thread, read here from this one.
///
/// # Errors
///
/// [`FeedError::OtherArena`] naming both when it is not, another device among them.
///
/// # Examples
///
/// [`Feed::start_with`] runs it; the test `a_shared_arena_is_read_on_another_thread_as_on_its_own` in
/// `feed::tests::thread` shows an arena leased on one thread read on another.
fn checked(arena: Arc<Arena>, source: &FeedSource, compute: &Compute) -> Result<Arc<Arena>, TrainError> {
  let wanted = source.arena_id(compute);
  let found = arena.identity();

  if *found == wanted {
    return Ok(arena);
  }

  // Same shape and device, yet another identity: the samples come from another frame, or other epochs.
  let same_shape =
    (found.rows(), found.channels(), found.device()) == (wanted.rows(), wanted.channels(), wanted.device());

  Err(
    FeedError::OtherArena(format!(
      "it holds {} rows of {} channels on {:?}; this source needs {} rows of {} channels on {:?}{}",
      found.rows(),
      found.channels(),
      found.device(),
      wanted.rows(),
      wanted.channels(),
      wanted.device(),
      if same_shape {
        ", from another frame or other epochs"
      } else {
        ""
      }
    ))
    .into(),
  )
}
