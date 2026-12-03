//! [`Stepper`]: one update from a step's loss: accumulation, global-norm clipping, the rate, `AdamW`, the scalars.

use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::AdamWConfig;
use burn::tensor::{Device, Tensor};
use the_compute::Compute;
use the_nn::batch::FitOp;
use the_nn::model::{Input, Model};
use the_nn::weights::{OneRead, ReadBack};

use super::clip::Factor;
use super::gradcache::{StepGradients, cached_gradients, gradients_of};
use super::moments::{Moments, Registered, STATE_TENSORS, record_from};
use super::ring::{self, Entry, Ring, Scalars};
use super::{OptimError, clip, rate};
use crate::error::TrainError;
use crate::objective::{Objective, StepMasks, Terms};
use crate::parts::{Adamw, Decay, OptimPart, SchedulePart};

/// The optimiser state tensors a [`OneRead`] holds, as the stepper registered them.
#[derive(Clone, Debug)]
pub(crate) struct MomentSlots(Vec<Registered>);

/// Gradients summed over the batches of an update not yet made.
#[derive(Debug)]
struct Pending {
  /// The sum so far.
  gradients: StepGradients,
  /// Batches in it.
  batches: u32,
}

/// Turns a step's loss into an update: `AdamW` at the scheduled rate, after `accumulate` batches, the whole gradient
/// clipped to one global norm; and queues the step's scalars on the device.
///
/// Nothing in a step waits on the device: the loss terms, the gradient norm and the scale go to a ring that issues
/// each step's read as it is queued; [`drain_lagged`](Self::drain_lagged) resolves the older ones between steps, and
/// [`drain`](Self::drain) every one.
pub struct Stepper {
  /// `AdamW` and its moments.
  moments: Moments,
  /// The schedule.
  schedule: SchedulePart,
  /// The peak learning rate.
  peak: f64,
  /// The global norm a gradient is clipped to; 0 is off.
  clip: f64,
  /// Batches per update.
  accumulate: u32,
  /// The batches of the update in progress.
  pending: Option<Pending>,
  /// The scalars not yet read.
  ring: Ring,
  /// The run's device: where every optimiser state lives.
  device: Device,
  /// Updates a lagged drain leaves queued.
  lag: usize,
}

impl Stepper {
  /// A stepper for `optim` under `schedule` on the device of `compute`, its ring holding `2 * log_every` steps.
  ///
  /// # Errors
  ///
  /// [`OptimError::Reserved`] for `decay = "matrices"`, which arrives as an arm; [`OptimError::Config`] for a rate,
  /// decay, beta or epsilon out of range, or `accumulate = 0`.
  pub fn new(
    optim: &OptimPart,
    schedule: &SchedulePart,
    compute: &Compute,
    log_every: u32,
  ) -> Result<Self, TrainError> {
    let OptimPart::Adamw(adamw) = optim;

    check(adamw)?;

    #[expect(clippy::cast_possible_truncation, reason = "Burn's AdamW holds its settings as f32")]
    let config = AdamWConfig::new()
      .with_beta_1(adamw.betas[0] as f32)
      .with_beta_2(adamw.betas[1] as f32)
      .with_epsilon(adamw.eps as f32)
      .with_weight_decay(adamw.weight_decay as f32);

    Ok(Self {
      moments: Moments::new(config.build()),
      schedule: schedule.clone(),
      peak: adamw.lr,
      clip: adamw.clip_norm,
      accumulate: adamw.accumulate,
      pending: None,
      ring: Ring::new(2 * log_every as usize),
      device: compute.device().clone(),
      lag: 0,
    })
  }

  /// The same stepper, its lagged drains (and a full ring) leaving the last `lag` updates queued; 0 resolves every
  /// step, as [`drain`](Self::drain) does.
  #[must_use]
  pub fn with_lag(mut self, lag: usize) -> Self {
    self.lag = lag;
    self.ring.set_lag(lag);

    self
  }

  /// Updates a lagged drain leaves queued.
  #[must_use]
  pub const fn lag(&self) -> usize {
    self.lag
  }

  /// Backward from `terms.total`, then one update at update index `update` of `total`: accumulation, the global
  /// clip and `AdamW`.
  pub fn step<M: Module>(
    &mut self,
    model: M,
    objective: Objective,
    terms: Terms,
    update: u64,
    total: u64,
  ) -> (M, Objective) {
    let entry = entry(&terms, update);
    let total_loss = terms.total;
    let gradients = gradients_of(&total_loss, &model, &objective);

    self.apply(model, objective, gradients, entry, (update, total))
  }

  /// One step over a batch given as `chunks` of readings (`GradCache`), then the same update as [`step`](Self::step).
  ///
  /// `chunks` are the step's readings in order, cut into consecutive runs; the masks of every chunk are the full
  /// batch's, since dropout depends on rows, not on chunks.
  ///
  /// # Panics
  ///
  /// When the chunks' rows do not add up to the masks' `B`.
  #[expect(
    clippy::too_many_arguments,
    reason = "a step's model, loss, batch, fit, texts, masks and position"
  )]
  pub fn grad_cache(
    &mut self,
    model: Model,
    objective: Objective,
    chunks: &[Input<'_>],
    fit: &FitOp,
    texts: &Tensor<2>,
    masks: &StepMasks,
    (update, total): (u64, u64),
  ) -> (Model, Objective) {
    let (gradients, terms) = cached_gradients(&model, &objective, chunks, fit, texts, masks);
    let entry = entry(&terms, update);

    self.apply(model, objective, gradients, entry, (update, total))
  }

  /// Adds one batch's `gradients`; once `accumulate` batches are in, averages them, clips them to the global norm,
  /// and steps both modules at the rate of update `update` of `total`. Queues the step's scalars either way.
  fn apply<M: Module>(
    &mut self,
    model: M,
    objective: Objective,
    gradients: StepGradients,
    mut entry: Entry,
    (update, total): (u64, u64),
  ) -> (M, Objective) {
    let pending = match self.pending.take() {
      Some(pending) => Pending {
        gradients: StepGradients {
          model: clip::add(pending.gradients.model, gradients.model, &model),
          objective: clip::add(pending.gradients.objective, gradients.objective, &objective),
        },
        batches: pending.batches + 1,
      },
      None => Pending { gradients, batches: 1 },
    };

    if pending.batches < self.accumulate {
      self.pending = Some(pending);
      self.ring.push(entry);

      return (model, objective);
    }

    let StepGradients {
      model: mut model_grads,
      objective: mut objective_grads,
    } = pending.gradients;

    if pending.batches > 1 {
      let share = 1.0 / f64::from(pending.batches);

      model_grads = clip::scaled(model_grads, &model, Factor::Host(share));
      objective_grads = clip::scaled(objective_grads, &objective, Factor::Host(share));
    }

    let squared = clip::squared_norm(&model_grads, &model, None);

    if let Some(norm) = clip::squared_norm(&objective_grads, &objective, squared).map(Tensor::sqrt) {
      if self.clip > 0.0 {
        let factor = clip::coefficient(norm.clone(), self.clip);

        model_grads = clip::scaled(model_grads, &model, Factor::Device(&factor));
        objective_grads = clip::scaled(objective_grads, &objective, Factor::Device(&factor));
      }

      entry.device.push((ring::GRAD_NORM, norm.inner()));
    }

    let lr = rate(&self.schedule, self.peak, update, total);
    entry.host.push((ring::LR, lr));
    self.ring.push(entry);

    let model = self.moments.step(lr, model, &mut model_grads);
    let objective = self.moments.step(lr, objective, &mut objective_grads);

    (model, objective)
  }

  /// Whether no update is half made: a state taken now resumes exactly.
  #[must_use]
  pub const fn between_updates(&self) -> bool {
    self.pending.is_none()
  }

  /// Reads the ring once, waiting for the newest step: every step's scalars since the last drain, by update. Call
  /// it between steps, where every scalar must be on the host.
  ///
  /// # Errors
  ///
  /// [`OptimError::Read`] when a read of the device failed since the last drain; those steps' scalars are lost.
  pub fn drain(&mut self) -> Result<Scalars, TrainError> {
    self.ring.drain().map_err(|reason| OptimError::Read(reason).into())
  }

  /// Reads the ring once, the last [`lag`](Self::lag) updates left queued: every older step's scalars since the last
  /// drain, by update, read without waiting for the step the device is computing. At lag 0 it is
  /// [`drain`](Self::drain). Call it between steps, every `log_every` steps.
  ///
  /// # Errors
  ///
  /// As [`drain`](Self::drain).
  pub fn drain_lagged(&mut self) -> Result<Scalars, TrainError> {
    self
      .ring
      .drain_lagged(self.lag)
      .map_err(|reason| OptimError::Read(reason).into())
  }

  /// The sync points of the ring so far.
  #[cfg(feature = "testing")]
  #[must_use]
  pub const fn sync_points(&self) -> ring::SyncPoints {
    self.ring.sync_points()
  }

  /// Steps whose scalars were dropped because no drain took them in time.
  #[must_use]
  pub const fn dropped(&self) -> u64 {
    self.ring.dropped()
  }

  /// The optimiser's state as burnpack bytes in Burn's optimiser record layout, keyed by parameter id (the
  /// `optim.bpk` of a state).
  ///
  /// # Errors
  ///
  /// [`OptimError::Record`] when the record cannot be written.
  pub fn record(&self) -> Result<Vec<u8>, TrainError> {
    Ok(self.moments.record()?)
  }

  /// Registers every optimiser state tensor in `read`, for [`record_from`](Self::record_from) once it is read.
  ///
  /// # Errors
  ///
  /// [`OptimError::Record`] for a state of a rank above 4.
  pub(crate) fn register(&self, read: &mut OneRead) -> Result<MomentSlots, TrainError> {
    Ok(MomentSlots(self.moments.register(read)?))
  }

  /// The bytes [`record`](Self::record) writes, from the state tensors [`register`](Self::register) registered and
  /// `read` read back.
  ///
  /// # Errors
  ///
  /// [`OptimError::Record`] when a registered tensor was not read back or the record cannot be written.
  #[expect(
    clippy::unused_self,
    reason = "the record is the stepper's, as `record` is; the slots and the read hold all it needs"
  )]
  pub(crate) fn record_from(&self, slots: &MomentSlots, read: &ReadBack) -> Result<Vec<u8>, TrainError> {
    Ok(record_from(&slots.0, read)?)
  }

  /// Replaces the optimiser's state with the record `bytes`, every tensor made on the device of `compute`, and checks
  /// that it holds a state for exactly `expected` parameters ([`parameters`]).
  ///
  /// # Errors
  ///
  /// [`OptimError::Record`] for bytes that are not such a record; [`OptimError::Count`] when the parameters or the
  /// state tensors are not `expected` and `expected` times the tensors `AdamW` keeps; [`OptimError::Device`] when a
  /// state tensor is not on the run's device. On an error the state held before is kept.
  pub fn restore(&mut self, bytes: &[u8], compute: &Compute, expected: usize) -> Result<(), TrainError> {
    let mut restored = self.moments.clone();
    let tensors = restored.restore(bytes, compute.device())?;

    if restored.len() != expected || tensors != expected * STATE_TENSORS {
      return Err(
        OptimError::Count {
          expected,
          parameters: restored.len(),
          tensors,
        }
        .into(),
      );
    }

    if let Some(device) = restored
      .devices()?
      .into_iter()
      .find(|device| device != compute.device())
    {
      return Err(
        OptimError::Device {
          found: format!("{device:?}"),
          wanted: format!("{:?}", compute.device()),
        }
        .into(),
      );
    }

    self.moments = restored;
    self.device = compute.device().clone();
    self.pending = None;

    Ok(())
  }

  /// The device of every optimiser state tensor, in parameter order.
  ///
  /// # Errors
  ///
  /// [`OptimError::Record`] for a state of a rank above 4.
  pub fn state_devices(&self) -> Result<Vec<Device>, TrainError> {
    Ok(self.moments.devices()?)
  }

  /// The run's device.
  #[must_use]
  pub const fn device(&self) -> &Device {
    &self.device
  }
}

/// The trained float parameters of `module`, the count [`Stepper::restore`] expects for it: a constant carried as a
/// parameter (one that requires no gradient) never gets an optimiser state, so it is not counted.
#[must_use]
pub fn parameters<M: Module>(module: &M) -> usize {
  /// Counts float parameters that require a gradient.
  struct Count(usize);

  impl ModuleVisitor for Count {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
      if param.is_require_grad() {
        self.0 += 1;
      }
    }
  }

  let mut count = Count(0);
  module.visit(&mut count);

  count.0
}

/// A step's scalars from its terms: the loss terms and the scale on the device, the anchor counts on the host.
fn entry(terms: &Terms, update: u64) -> Entry {
  let device = [
    (ring::LOSS_TOTAL, &terms.total),
    (ring::LOSS_E2T, &terms.e2t),
    (ring::LOSS_T2E, &terms.t2e),
    (ring::LOSS_VAR, &terms.var),
    (ring::LOSS_COV, &terms.cov),
    (ring::SCALE, &terms.scale),
  ]
  .into_iter()
  .map(|(name, value)| (name, value.clone().inner()))
  .collect();

  Entry {
    update,
    device,
    host: vec![
      (ring::BATCH_ANCHORS, f64::from(terms.anchors)),
      (ring::BATCH_SHORT_BAND, f64::from(terms.short_band)),
    ],
  }
}

/// Checks the settings of `AdamW`.
fn check(adamw: &Adamw) -> Result<(), OptimError> {
  if adamw.decay == Decay::Matrices {
    return Err(OptimError::Reserved {
      what: "optim.decay = \"matrices\"".to_owned(),
    });
  }

  let unit = |value: f64| (0.0..1.0).contains(&value);
  let bad = |what: &str| Err(OptimError::Config(what.to_owned()));

  if !(adamw.lr.is_finite() && adamw.lr > 0.0) {
    return bad("the learning rate is not positive and finite");
  }

  if !(adamw.weight_decay.is_finite() && adamw.weight_decay >= 0.0) {
    return bad("the weight decay is not at least 0 and finite");
  }

  if !(unit(adamw.betas[0]) && unit(adamw.betas[1])) {
    return bad("a beta is not in [0, 1)");
  }

  if !(adamw.eps.is_finite() && adamw.eps > 0.0) {
    return bad("epsilon is not positive and finite");
  }

  if !adamw.clip_norm.is_finite() {
    return bad("the clip norm is not finite");
  }

  if adamw.accumulate == 0 {
    return bad("accumulate is 0: an update needs at least one batch");
  }

  Ok(())
}
