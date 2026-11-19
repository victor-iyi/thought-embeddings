//! [`Feed`]: the worker thread that plans and packs steps ahead, and the device-thread side that uploads them.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

use rayon::{ThreadPool, ThreadPoolBuilder};
use the_compute::Compute;
use the_nn::batch::DeviceBatch;
use the_store::Cancel;

use super::device::{Arena, Samples, upload};
use super::host::HostStep;
use super::job::{Hold, Job, Message};
use super::masks::MaskSites;
use super::plan::{PlanScratch, Planner, StepPlan};
use super::{FeedError, FeedMode, FeedOptions, FeedSource, MaskSource, resolved_mode};
use crate::error::TrainError;
use crate::sampler::Sampler;

/// The channels between the device thread and the worker; dropped first when the feed is, so the worker stops.
struct Channels {
  /// Planned steps, at most `prefetch` waiting.
  ready: Receiver<Message>,
  /// Ring slots going back to the worker.
  free: SyncSender<Box<HostStep>>,
  /// Plans going back to the worker for reuse.
  plans: SyncSender<StepPlan>,
}

/// Batches of a sampler as device tensors, planned and packed ahead on a worker thread, uploaded on the device thread.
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
}

impl Feed {
  /// Starts a feed of `sampler`'s batches over `source`, from step `from` = (epoch, batch index), on the device of
  /// `compute`. In resident mode the arena is built and uploaded first, on the calling (device) thread.
  ///
  /// # Errors
  ///
  /// [`FeedError::Pool`] when the worker's pool or thread cannot be made; the errors of [`Arena::build`].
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
    let mode = resolved_mode(&source, options, compute);
    let given = match (mode, arena) {
      (FeedMode::Resident, Some(arena)) => Some(checked(arena, &source, compute)?),
      _ => None,
    };

    let pool = Arc::new(
      ThreadPoolBuilder::new()
        .num_threads(options.pool_threads())
        .thread_name(|index| format!("feed-{index}"))
        .build()
        .map_err(|error| FeedError::Pool(error.to_string()))?,
    );
    let arena = match (mode, given) {
      (FeedMode::Resident, Some(arena)) => Some(arena),
      (FeedMode::Resident, None) => {
        Some(Arc::new(pool.install(|| {
          Arena::build_as(source.frame(), source.arena_id(compute), compute, build)
        })?))
      }
      (FeedMode::Auto | FeedMode::Stream, _) => None,
    };
    let host_masks = options.masks == MaskSource::Host;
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
    let hold = Arc::new(Hold::default());
    let job = Job {
      planner: planner.clone(),
      sampler,
      from,
      pool: Arc::clone(&pool),
      sites: if host_masks && !options.plan_only {
        options.sites.clone()
      } else {
        None
      },
      stream: mode != FeedMode::Resident && !options.plan_only,
      seed: options.seed,
      cancel: options.cancel.clone(),
      stop: stop.clone(),
      hold: Arc::clone(&hold),
    };
    let worker = std::thread::Builder::new()
      .name("feed".to_owned())
      .spawn(move || job.run(&ready_tx, &free_rx, &plans_rx))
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
    })
  }

  /// The next step's device batch and its plan, or `None` at the end of the epoch (the call after it starts the next
  /// one). Called on the device thread.
  ///
  /// Not an [`Iterator`]: a step fails with an error, and `None` ends an epoch, not the feed.
  ///
  /// # Errors
  ///
  /// The worker's error, which stops it; [`FeedError::Stopped`] once it has stopped.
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

    let channels = self.channels.as_ref().ok_or(FeedError::Stopped)?;
    let message = channels.ready.recv().map_err(|_| FeedError::Stopped)?;

    match message {
      Message::Step(mut slot, plan, scratch_bytes) => {
        let width = self.source.frame().channels().len();
        let HostStep { tiles, masks, .. } = &mut *slot;
        let samples = match self.arena.as_deref() {
          Some(arena) => Samples::Resident(arena),
          None => Samples::Stream(tiles),
        };
        let masks = self.host_masks.then_some(masks);
        let batch = upload(&plan, samples, masks, (self.seed, width), &self.compute)?;

        self.refused += u64::from(plan.refused);
        self.scratch_bytes = scratch_bytes;

        if let Some(bytes) = self.slots.get_mut(slot.id) {
          *bytes = slot.capacity();
        }

        // The worker may have stopped after sending; the slot is then dropped here.
        let _ = channels.free.try_send(slot);

        Ok(Some((batch, Arc::new(*plan))))
      }
      Message::End => Ok(None),
      Message::Failed(error) => Err(error),
    }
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

        let _ = channels.free.try_send(slot);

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
    let Ok(plan) = Arc::try_unwrap(plan) else {
      return;
    };

    if self.spare.is_none() {
      self.spare = Some(plan);
    } else if let Some(channels) = self.channels.as_ref() {
      let _ = channels.plans.try_send(plan);
    }
  }

  /// A one-off batch of `units` for evaluation (dropout off: the masks are left to the device and never drawn),
  /// through the same tiles, on the calling thread with the worker's pool.
  ///
  /// # Errors
  ///
  /// [`GuardError::Role`](crate::guard::GuardError::Role) for a unit that is not a training or validation unit; the
  /// errors of packing and uploading.
  pub fn batch_of(&mut self, units: &[u32]) -> Result<(DeviceBatch, Arc<StepPlan>), TrainError> {
    self.batch_padded(units, units.len())
  }

  /// [`batch_of`](Self::batch_of) padded with empty readings up to `rows`: the last chunk of a short step that
  /// `GradCache` cuts, whose padding rows the full step also holds.
  ///
  /// # Errors
  ///
  /// As [`batch_of`](Self::batch_of), and [`FeedError::Batch`] for more units than `rows`.
  pub fn batch_padded(&mut self, units: &[u32], rows: usize) -> Result<(DeviceBatch, Arc<StepPlan>), TrainError> {
    let mut plan = self.spare.take().unwrap_or_default();
    let (step, scratch) = &mut self.eval;
    let stream = self.arena.is_none();

    self.pool.install(|| -> Result<(), TrainError> {
      self.planner.plan((0, 0, 0), units, rows, &mut plan, scratch)?;

      if stream {
        step.pack(self.source.frame(), &plan, &self.cancel)?;
      }

      Ok(())
    })?;

    let samples = match self.arena.as_deref() {
      Some(arena) => Samples::Resident(arena),
      None => Samples::Stream(&mut step.tiles),
    };
    let channels = self.source.frame().channels().len();
    let batch = upload(&plan, samples, None, (self.seed, channels), &self.compute)?;

    Ok((batch, Arc::new(plan)))
  }

  /// The plan of a one-off batch of `units`, laid out as [`batch_of`](Self::batch_of) lays it out, with nothing packed
  /// or uploaded: for a caller that lays the readings out itself.
  ///
  /// # Errors
  ///
  /// [`GuardError::Role`](crate::guard::GuardError::Role) for a unit that is not a training or validation unit.
  pub(crate) fn plan_of(&mut self, units: &[u32]) -> Result<Arc<StepPlan>, TrainError> {
    let mut plan = self.spare.take().unwrap_or_default();
    let (_, scratch) = &mut self.eval;

    self
      .pool
      .install(|| self.planner.plan((0, 0, 0), units, units.len(), &mut plan, scratch))?;

    Ok(Arc::new(plan))
  }

  /// The device batch of `plan`, a step this feed planned, packed and uploaded on the calling thread as the worker
  /// would have made it: its samples, and its dropout masks when they are drawn on the host.
  ///
  /// # Errors
  ///
  /// The errors of packing and uploading.
  pub(crate) fn packed(&mut self, plan: &StepPlan) -> Result<DeviceBatch, TrainError> {
    let (step, _) = &mut self.eval;
    let stream = self.arena.is_none();

    self.pool.install(|| -> Result<(), TrainError> {
      if stream {
        step.pack(self.source.frame(), plan, &self.cancel)?;
      }

      step.masks(self.sites.as_ref(), plan, self.seed);

      Ok(())
    })?;

    let HostStep { tiles, masks, .. } = step;
    let samples = match self.arena.as_deref() {
      Some(arena) => Samples::Resident(arena),
      None => Samples::Stream(tiles),
    };
    let channels = self.source.frame().channels().len();

    upload(
      plan,
      samples,
      self.host_masks.then_some(masks),
      (self.seed, channels),
      &self.compute,
    )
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

/// `arena`, once it is checked to be the arena of `source` on the device of `compute`.
///
/// # Errors
///
/// [`FeedError::OtherArena`] naming both when it is not.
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
