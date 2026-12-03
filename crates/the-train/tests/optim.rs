//! Global-norm clipping against the oracle, the schedule's closed form, `AdamW` as Burn's module optimiser steps it,
//! accumulation, the scalar ring, and a restore that checks its count and lands on the run's device. The `decay`
//! module holds the windowed model's decay of every trainable parameter and none of its constant harmonics.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use std::error::Error;
use std::ops::Range;
use std::path::Path;
use std::process::Command;

use burn::grad_clipping::GradientClippingConfig;
use burn::module::{Module, Param};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::{Bytes, Tensor, TensorData};
use the_kernels::oracle;
use the_runs::event::ScalarName;
use the_train::objective::{Objective, Terms};
use the_train::optim::{STATE_TENSORS, Stepper, clip_global, parameters, rate, ring};
use the_train::parts::{Adamw, Constant, Decay, InfoNce, LossPart, OptimPart, SchedulePart, WarmupCosine};
use the_train::testing::flex_compute;
use the_view::testing;

#[path = "optim/decay.rs"]
mod decay;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The variable that turns this binary into the child of the `BURN_DEVICE` test: the record to restore.
const CHILD: &str = "THE_TRAIN_OPTIM_CHILD_RECORD";

/// Two parameters of different ranks.
#[derive(Module, Debug)]
struct Pair {
  /// `[3, 4]`.
  a: Param<Tensor<2>>,
  /// `[5]`.
  b: Param<Tensor<1>>,
}

/// `n` values, a pure function of `seed`, in `[-1, 1)`.
fn values(seed: u64, n: usize) -> Vec<f32> {
  (0..n as u64)
    .map(|index| {
      let bits = the_compute::counter::draw(seed, 11, index);
      #[expect(clippy::cast_precision_loss, reason = "24 bits convert to f32 exactly")]
      let unit = (bits >> 40) as f32 / 16_777_216.0;

      2.0 * unit - 1.0
    })
    .collect()
}

impl Pair {
  /// The pair drawn from `seed`, on the training device.
  fn new(seed: u64) -> Self {
    let device = flex_compute().expect("Flex resolves").training();
    let a = Tensor::<2>::from_data(TensorData::new(values(seed, 12), [3, 4]), &device);
    let b = Tensor::<1>::from_data(TensorData::new(values(seed + 1, 5), [5]), &device);

    Self {
      a: Param::initialized(the_nn::init::param_id("a"), a.require_grad()),
      b: Param::initialized(the_nn::init::param_id("b"), b.require_grad()),
    }
  }

  /// A loss with a gradient for both parameters that changes with `batch`.
  fn loss(&self, batch: u64) -> Tensor<1> {
    let device = flex_compute().expect("Flex resolves").training();
    let x = Tensor::<2>::from_data(TensorData::new(values(100 + batch, 4), [4, 1]), &device);
    let y = Tensor::<1>::from_data(TensorData::new(values(200 + batch, 5), [5]), &device);
    let first = self.a.val().matmul(x).sin();
    let second = (self.b.val() * y).exp();

    the_compute::ops::sum_all(first.square()) + the_compute::ops::sum_all(second)
  }

  /// Every weight, as bits.
  fn bits(&self) -> Result<Vec<u32>> {
    let mut bits = read(self.a.val())?;
    bits.extend(read(self.b.val())?);

    Ok(bits.into_iter().map(f32::to_bits).collect())
  }
}

/// A float tensor's values.
fn read<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>> {
  Ok(
    tensor
      .into_data()
      .convert::<f32>()
      .try_to_vec()
      .map_err(|e| format!("{e:?}"))?,
  )
}

/// The default objective, whose scale takes no gradient from a loss that ignores it.
fn objective() -> Result<Objective> {
  Ok(Objective::new(&LossPart::InfoNce(InfoNce::default()), flex_compute()?)?)
}

/// The terms of a loss outside the objective: `total` and zeros.
fn terms(total: Tensor<1>) -> Terms {
  let zero = Tensor::zeros([1], flex_compute().expect("Flex resolves").device());

  Terms {
    total,
    e2t: zero.clone(),
    t2e: zero.clone(),
    var: zero.clone(),
    cov: zero.clone(),
    scale: zero,
    anchors: 0,
    short_band: 0,
  }
}

/// `AdamW` at the design's settings with the given clip and accumulation, at a constant rate.
fn adamw(clip_norm: f64, accumulate: u32) -> OptimPart {
  OptimPart::Adamw(Adamw {
    lr: 1e-2,
    clip_norm,
    accumulate,
    ..Adamw::default()
  })
}

/// A constant schedule.
fn constant() -> SchedulePart {
  SchedulePart::Constant(Constant {})
}

#[test]
fn clip_global_equals_the_oracle_and_not_burns_per_tensor_clip() -> Result<()> {
  let pair = Pair::new(1);
  let device = flex_compute()?.device();

  // Two gradients whose norms are 3 and 4 times larger than their values: a global norm well above 1.
  let a: Vec<f32> = values(7, 12).iter().map(|v| 3.0 * v).collect();
  let b: Vec<f32> = values(8, 5).iter().map(|v| 4.0 * v).collect();
  let mut grads = GradientsParams::new();
  grads.register(
    pair.a.id,
    Tensor::<2>::from_data(TensorData::new(a.clone(), [3, 4]), device),
  );
  grads.register(
    pair.b.id,
    Tensor::<1>::from_data(TensorData::new(b.clone(), [5]), device),
  );

  let (clipped, norm) = clip_global(grads, &pair, 1.0)?;

  let wide = |v: &[f32]| v.iter().map(|&x| f64::from(x)).collect::<Vec<f64>>();
  let (wa, wb) = (wide(&a), wide(&b));
  let factor = oracle::clip_scale(&[&wa, &wb], 1.0);
  let want_norm = wa.iter().chain(&wb).map(|g| g * g).sum::<f64>().sqrt();
  let got_a = read(clipped.get::<2>(pair.a.id).ok_or("a's gradient")?)?;
  let got_b = read(clipped.get::<1>(pair.b.id).ok_or("b's gradient")?)?;
  let error = got_a
    .iter()
    .zip(&wa)
    .chain(got_b.iter().zip(&wb))
    .map(|(&got, &raw)| (f64::from(got) - raw * factor).abs())
    .fold(0.0, f64::max);

  assert!(factor < 1.0, "the case clips");
  assert!(
    (f64::from(read(norm)?[0]) - want_norm).abs() < 1e-5 * want_norm,
    "the pre-clip norm"
  );
  assert!(
    error < 1e-6,
    "every gradient times the oracle's one factor: {error:.3e}"
  );

  // Burn's norm clip scales each tensor by its own norm, so each ends at norm 1 and the two differ from ours.
  let per_tensor = GradientClippingConfig::Norm(1.0).init();
  let burn_a = read(per_tensor.clip_gradient(Tensor::<2>::from_data(TensorData::new(a, [3, 4]), device)))?;
  let burn_norm = burn_a.iter().map(|g| f64::from(*g).powi(2)).sum::<f64>().sqrt();
  let ours_norm = got_a.iter().map(|g| f64::from(*g).powi(2)).sum::<f64>().sqrt();

  assert!(
    (burn_norm - 1.0).abs() < 1e-3,
    "Burn's clip puts one tensor at norm 1: {burn_norm}"
  );
  assert!(
    (burn_norm - ours_norm).abs() > 0.1,
    "the global clip does not: {ours_norm}"
  );

  Ok(())
}

#[test]
fn rate_equals_the_closed_form_at_the_warm_up_edge_the_middle_and_the_last_update() {
  let (peak, floor, total) = (3e-4, 0.01, 1000_u64);
  let schedule = SchedulePart::WarmupCosine(WarmupCosine { warmup: 0.1, floor });
  let warm = 100_u64;
  #[expect(clippy::cast_precision_loss, reason = "small counts")]
  let cosine = |update: u64| {
    let progress = (update - warm) as f64 / (total - warm) as f64;

    peak * (floor + (1.0 - floor) * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()))
  };
  let close = |a: f64, b: f64| (a - b).abs() <= 1e-15 * b.abs().max(1e-30);

  assert!(close(rate(&schedule, peak, 0, total), peak / 100.0), "the first update");
  assert!(
    close(rate(&schedule, peak, warm - 1, total), peak),
    "the last warm-up update reaches the peak"
  );
  assert!(
    close(rate(&schedule, peak, warm, total), cosine(warm)),
    "the first cosine update, also the peak"
  );
  assert!(close(rate(&schedule, peak, 550, total), cosine(550)), "the middle");
  assert!(
    close(rate(&schedule, peak, 550, total), peak * (floor + (1.0 - floor) * 0.5)),
    "half way down the cosine"
  );
  assert!(
    close(rate(&schedule, peak, total - 1, total), cosine(total - 1)),
    "the last update"
  );
  assert!(
    close(rate(&schedule, peak, total + 5, total), peak * floor),
    "past the end: the floor"
  );
  assert!(close(rate(&constant(), peak, 777, total), peak), "a constant rate");
}

/// Runs one step per batch of `batches` over `pair` through a stepper at a constant rate with no clip.
fn run(stepper: &mut Stepper, mut pair: Pair, mut objective: Objective, batches: Range<u64>) -> (Pair, Objective) {
  for batch in batches {
    let loss = pair.loss(batch);
    (pair, objective) = stepper.step(pair, objective, terms(loss), batch, 100);
  }

  (pair, objective)
}

#[test]
fn the_stepper_steps_as_burns_module_optimizer_and_their_records_agree() -> Result<()> {
  let mut stepper = Stepper::new(&adamw(0.0, 1), &constant(), flex_compute()?, 10)?;
  let mut burn = AdamWConfig::new().with_epsilon(1e-8).with_weight_decay(0.01).init();

  let (ours, objective) = run(&mut stepper, Pair::new(3), objective()?, 0..3);
  let mut theirs = Pair::new(3);

  for batch in 0..3 {
    let grads = GradientsParams::from_grads(theirs.loss(batch).backward(), &theirs);
    theirs = burn.step(1e-2, theirs, grads);
  }

  assert_eq!(ours.bits()?, theirs.bits()?, "three AdamW steps, bit for bit");

  // Burn reads our record and steps on from it as we do.
  let record = stepper.record()?;
  let mut reread = AdamWConfig::new()
    .with_epsilon(1e-8)
    .with_weight_decay(0.01)
    .init()
    .from_bytes(Bytes::from_bytes_vec(record))?;
  let grads = GradientsParams::from_grads(ours.loss(3).backward(), &ours);
  let theirs = reread.step(1e-2, ours.clone(), grads);
  let (ours, _) = run(&mut stepper, ours, objective, 3..4);

  assert_eq!(
    ours.bits()?,
    theirs.bits()?,
    "a fourth step from the record, bit for bit"
  );

  Ok(())
}

#[test]
fn a_restored_stepper_goes_on_as_the_one_that_never_stopped() -> Result<()> {
  let mut straight = Stepper::new(&adamw(1.0, 1), &constant(), flex_compute()?, 10)?;
  let (pair, objective) = run(&mut straight, Pair::new(4), objective()?, 0..3);
  let record = straight.record()?;

  let expected = parameters(&pair);
  let mut resumed = Stepper::new(&adamw(1.0, 1), &constant(), flex_compute()?, 10)?;
  resumed.restore(&record, flex_compute()?, expected)?;

  let (copy, copy_objective) = (pair.clone(), objective.clone());

  let (end, _) = run(&mut straight, pair, objective, 3..6);
  let (resumed_end, _) = run(&mut resumed, copy, copy_objective, 3..6);

  assert_eq!(
    end.bits()?,
    resumed_end.bits()?,
    "three steps after a restore, bit for bit"
  );

  Ok(())
}

#[test]
fn restore_checks_the_count_of_state_tensors() -> Result<()> {
  let mut stepper = Stepper::new(&adamw(1.0, 1), &constant(), flex_compute()?, 10)?;
  let (pair, _) = run(&mut stepper, Pair::new(5), objective()?, 0..2);
  let record = stepper.record()?;

  let mut fresh = Stepper::new(&adamw(1.0, 1), &constant(), flex_compute()?, 10)?;
  let refused = fresh.restore(&record, flex_compute()?, parameters(&pair) + 1);

  assert!(refused.is_err(), "a record for two parameters is refused for three");
  assert!(
    refused.is_err_and(|error| error.to_string().contains("2 parameters in 4 tensors")),
    "the refusal names what the record holds"
  );
  assert_eq!(
    fresh.state_devices()?.len(),
    0,
    "a refused restore keeps the state held before"
  );

  fresh.restore(&record, flex_compute()?, parameters(&pair))?;
  assert_eq!(fresh.state_devices()?.len(), parameters(&pair) * STATE_TENSORS);

  Ok(())
}

#[test]
fn a_restore_with_burn_device_set_to_nonsense_lands_on_the_runs_device() -> Result<()> {
  if let Some(path) = std::env::var_os(CHILD) {
    return in_the_child(Path::new(&path));
  }

  let mut stepper = Stepper::new(&adamw(1.0, 1), &constant(), flex_compute()?, 10)?;
  let _ = run(&mut stepper, Pair::new(6), objective()?, 0..2);
  let folder = testing::tempdir()?;
  let path = folder.path().join("optim.bpk");
  std::fs::write(&path, stepper.record()?)?;

  let child = Command::new(std::env::current_exe()?)
    .args([
      "--exact",
      "a_restore_with_burn_device_set_to_nonsense_lands_on_the_runs_device",
      "--test-threads",
      "1",
      "--nocapture",
    ])
    .env(CHILD, &path)
    .env("BURN_DEVICE", "nonsense")
    .env("THE_NO_DOTENV", "1")
    .output()?;

  assert!(
    child.status.success(),
    "the child restores under BURN_DEVICE=nonsense:\n{}\n{}",
    String::from_utf8_lossy(&child.stdout),
    String::from_utf8_lossy(&child.stderr)
  );
  assert!(String::from_utf8_lossy(&child.stdout).contains("every state tensor on the run's device"));

  Ok(())
}

/// The child: restores the record at `path`, reads every state tensor's device, and steps once.
fn in_the_child(path: &Path) -> Result<()> {
  assert_eq!(std::env::var("BURN_DEVICE").ok().as_deref(), Some("nonsense"));

  let pair = Pair::new(6);
  let mut stepper = Stepper::new(&adamw(1.0, 1), &constant(), flex_compute()?, 10)?;
  stepper.restore(&std::fs::read(path)?, flex_compute()?, parameters(&pair))?;

  let devices = stepper.state_devices()?;

  assert_eq!(devices.len(), parameters(&pair) * STATE_TENSORS);
  assert!(
    devices
      .iter()
      .all(|device| device == flex_compute().expect("Flex resolves").device()),
    "{devices:?}"
  );

  let _ = run(&mut stepper, pair, objective()?, 2..3);
  println!("every state tensor on the run's device: {}", devices.len());

  Ok(())
}

#[test]
fn accumulating_two_batches_makes_one_update_of_their_mean_gradient() -> Result<()> {
  let mut twice = Stepper::new(&adamw(1.0, 2), &constant(), flex_compute()?, 10)?;
  let (first, objective_1) = run(&mut twice, Pair::new(8), objective()?, 0..1);

  assert!(!twice.between_updates(), "one batch of two is in");
  assert_eq!(first.bits()?, Pair::new(8).bits()?, "no update after the first batch");

  let (accumulated, _) = run(&mut twice, first, objective_1, 1..2);
  assert!(twice.between_updates());

  // The same update from one backward over the mean of the two losses.
  let mut once = Stepper::new(&adamw(1.0, 1), &constant(), flex_compute()?, 10)?;
  let pair = Pair::new(8);
  let loss = (pair.loss(0) + pair.loss(1)).div_scalar(2.0);
  let (mean, _) = once.step(pair, objective()?, terms(loss), 1, 100);

  let got = accumulated.bits()?;
  let want = mean.bits()?;
  let error = got
    .iter()
    .zip(&want)
    .map(|(a, b)| (f32::from_bits(*a) - f32::from_bits(*b)).abs())
    .fold(0.0_f32, f32::max);

  // The two orders of summation differ in the last bits of the gradient; AdamW's step is about the rate, 1e-2.
  assert!(error < 1e-6, "{error:.3e}");

  Ok(())
}

#[test]
fn the_ring_holds_a_closed_set_of_scalars_and_loses_none_when_full() -> Result<()> {
  for name in ring::SCALARS {
    ScalarName::new(name)?;
  }

  let mut stepper = Stepper::new(&adamw(1.0, 1), &constant(), flex_compute()?, 2)?;
  let (pair, objective) = run(&mut stepper, Pair::new(9), objective()?, 0..7);
  let scalars = stepper.drain()?;

  assert_eq!(
    scalars.iter().map(|(update, _)| *update).collect::<Vec<_>>(),
    (0..7).collect::<Vec<_>>()
  );
  assert_eq!(stepper.dropped(), 0);

  for (_, row) in &scalars {
    assert!(row.keys().all(|name| ring::SCALARS.contains(name)), "{row:?}");
    assert_eq!(row.get(ring::LR), Some(&1e-2));
    assert!(
      row
        .get(ring::GRAD_NORM)
        .is_some_and(|norm| norm.is_finite() && *norm > 0.0)
    );
    assert!(row.get(ring::LOSS_TOTAL).is_some());
  }

  let _ = run(&mut stepper, pair, objective, 7..8);
  assert_eq!(
    stepper.drain()?.len(),
    1,
    "a drain takes only what came after the last one"
  );

  Ok(())
}

#[test]
fn decay_of_matrices_only_is_reserved() {
  let optim = OptimPart::Adamw(Adamw {
    decay: Decay::Matrices,
    ..Adamw::default()
  });

  assert!(
    Stepper::new(&optim, &constant(), flex_compute().expect("Flex resolves"), 10)
      .is_err_and(|error| error.to_string().contains("reserved"))
  );
}

/// The pair beside a constant carried as a parameter, as a model carries its sensors' fixed features.
#[derive(Module, Debug)]
struct WithConstant {
  /// The trained parameters.
  pair: Pair,
  /// `[2, 2]`: never trained.
  fixed: Param<Tensor<2>>,
}

#[test]
fn parameters_counts_the_trained_parameters_and_a_record_restores_beside_a_constant() -> Result<()> {
  let mut stepper = Stepper::new(&adamw(1.0, 1), &constant(), flex_compute()?, 10)?;
  let (pair, _) = run(&mut stepper, Pair::new(10), objective()?, 0..2);
  let record = stepper.record()?;

  let device = flex_compute()?.training();
  let fixed = Tensor::<2>::from_data(TensorData::new(values(11, 4), [2, 2]), &device);
  let model = WithConstant {
    pair,
    fixed: Param::initialized(the_nn::init::param_id("fixed"), fixed).set_require_grad(false),
  };

  assert_eq!(parameters(&model.pair), 2);
  assert_eq!(
    parameters(&model),
    2,
    "the constant gets no optimiser state, so it is not counted"
  );

  let mut fresh = Stepper::new(&adamw(1.0, 1), &constant(), flex_compute()?, 10)?;
  fresh.restore(&record, flex_compute()?, parameters(&model))?;

  assert_eq!(fresh.state_devices()?.len(), 2 * STATE_TENSORS);

  Ok(())
}
