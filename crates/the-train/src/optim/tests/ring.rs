//! Sync points and lagged reads of the scalar ring, on the tests' device.

use burn::module::{Module, Param};
use burn::tensor::{Tensor, TensorData};

use crate::objective::{Objective, Terms};
use crate::optim::Stepper;
use crate::optim::ring::{Entry, LR, Ring, Scalars};
use crate::parts::{Adamw, InfoNce, LossPart, OptimPart, SchedulePart};
use crate::testing::{read_probe, test_compute};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// One parameter, enough for a loss with a gradient.
#[derive(Module, Debug)]
struct One {
  /// `[4]`.
  w: Param<Tensor<1>>,
}

impl One {
  /// The parameter on the training device.
  fn new() -> Result<Self> {
    let device = test_compute()?.training();
    let w = Tensor::<1>::from_data(TensorData::new(vec![0.5_f32, -0.25, 1.0, 2.0], [4]), &device);

    Ok(Self {
      w: Param::initialized(the_nn::init::param_id("w"), w.require_grad()),
    })
  }

  /// A loss that changes with `step`.
  fn loss(&self, step: u64) -> Result<Tensor<1>> {
    let device = test_compute()?.training();
    #[expect(clippy::cast_precision_loss, reason = "small step counts")]
    let x = Tensor::<1>::from_data(TensorData::new(vec![step as f32 * 0.01 + 0.1; 4], [4]), &device);

    Ok(the_compute::ops::sum_all((self.w.val() * x).sin().square()))
  }
}

/// The terms of `total`, the other device scalars derived from it.
fn terms(total: Tensor<1>) -> Terms {
  Terms {
    e2t: total.clone().mul_scalar(0.5),
    t2e: total.clone().mul_scalar(0.25),
    var: total.clone().add_scalar(1.0),
    cov: total.clone().sub_scalar(1.0),
    scale: total.clone().exp(),
    total,
    anchors: 3,
    short_band: 1,
  }
}

/// The ring's size in `log_every` units: room for ten updates of two steps and the two left queued.
const LOG_EVERY: u32 = 10;

/// Every value read, by update, as bits.
type Read = Vec<(u64, Vec<(&'static str, u64)>)>;

/// A stepper of `accumulate` batches per update at `lag`, its ring sized for [`LOG_EVERY`].
fn stepper(accumulate: u32, lag: usize) -> Result<Stepper> {
  let optim = OptimPart::Adamw(Adamw {
    accumulate,
    ..Adamw::default()
  });

  Ok(Stepper::new(&optim, &SchedulePart::default(), &test_compute()?, LOG_EVERY)?.with_lag(lag))
}

/// Runs `updates` updates of `accumulate` steps at `lag`, a lagged drain after every `every` updates, then a full
/// drain; returns the stepper and every value read.
fn run(accumulate: u32, lag: usize, updates: u64, every: u64) -> Result<(Stepper, Read)> {
  let mut stepper = stepper(accumulate, lag)?;
  let mut model = One::new()?;
  let mut objective = Objective::new(&LossPart::InfoNce(InfoNce::default()), &test_compute()?)?;
  let mut read = Vec::new();
  let mut step = 0;

  for update in 0..updates {
    for _ in 0..accumulate {
      let total = model.loss(step)?;
      (model, objective) = stepper.step(model, objective, terms(total), update, updates);
      step += 1;
    }

    if (update + 1) % every == 0 {
      collect(&mut read, stepper.drain_lagged()?);
    }
  }

  collect(&mut read, stepper.drain()?);

  Ok((stepper, read))
}

/// Appends `scalars` to `read` as bits.
fn collect(read: &mut Read, scalars: Scalars) {
  read.extend(scalars.into_iter().map(|(update, row)| {
    (
      update,
      row.into_iter().map(|(name, value)| (name, value.to_bits())).collect(),
    )
  }));
}

#[test]
fn a_hundred_steps_at_log_every_ten_make_ten_lagged_and_one_full_sync_point() -> Result<()> {
  for (accumulate, updates, every) in [(1, 100, 10), (2, 50, 5)] {
    let (lagged, read) = run(accumulate, 2, updates, every)?;
    let sync = lagged.sync_points();

    println!("accumulate {accumulate}, lag 2: {sync:?}");
    assert_eq!((sync.full, sync.lagged), (1, 10), "accumulate {accumulate}, lag 2");
    assert_eq!(
      read.len() as u64,
      updates * u64::from(accumulate),
      "every step is read once"
    );

    let (today, _) = run(accumulate, 0, updates, every)?;
    let sync = today.sync_points();

    println!("accumulate {accumulate}, lag 0: {sync:?}");
    assert_eq!(
      (sync.full, sync.lagged, sync.pending),
      (10, 0, 0),
      "accumulate {accumulate}, lag 0"
    );
  }

  Ok(())
}

#[test]
fn a_lagged_drain_leaves_the_last_k_updates_queued() -> Result<()> {
  let mut stepper = stepper(1, 2)?;
  let mut model = One::new()?;
  let mut objective = Objective::new(&LossPart::InfoNce(InfoNce::default()), &test_compute()?)?;

  for update in 0..5 {
    let total = model.loss(update)?;
    (model, objective) = stepper.step(model, objective, terms(total), update, 5);
  }

  let older: Vec<u64> = stepper.drain_lagged()?.into_iter().map(|(update, _)| update).collect();
  let again = stepper.drain_lagged()?;
  let rest: Vec<u64> = stepper.drain()?.into_iter().map(|(update, _)| update).collect();

  assert_eq!(older, [0, 1, 2], "the last two updates stay queued");
  assert!(again.is_empty(), "nothing new is old enough");
  assert_eq!(rest, [3, 4], "a full drain reads the rest");
  assert_eq!(
    stepper.sync_points().lagged,
    1,
    "an empty lagged drain waits for nothing"
  );

  Ok(())
}

#[test]
fn lag_zero_drains_like_today() -> Result<()> {
  let (lagged, by_lag) = run(1, 0, 30, 10)?;
  let (drained, by_drain) = {
    let mut stepper = stepper(1, 0)?;
    let mut model = One::new()?;
    let mut objective = Objective::new(&LossPart::InfoNce(InfoNce::default()), &test_compute()?)?;
    let mut read = Vec::new();

    for update in 0..30 {
      let total = model.loss(update)?;
      (model, objective) = stepper.step(model, objective, terms(total), update, 30);

      if (update + 1) % 10 == 0 {
        collect(&mut read, stepper.drain()?);
      }
    }

    collect(&mut read, stepper.drain()?);

    (stepper, read)
  };

  assert_eq!(by_lag, by_drain, "the same values, read at the same drains");
  assert_eq!(lagged.sync_points(), drained.sync_points(), "the same sync points");
  assert_eq!(lagged.sync_points().full, 3);

  Ok(())
}

#[test]
fn a_failed_read_is_reported_at_the_next_drain() {
  let mut ring = Ring::new(4);

  ring.push(Entry {
    update: 0,
    device: Vec::new(),
    host: vec![(LR, 0.5)],
  });
  ring.push_failed(1, "the device was lost");
  ring.push(Entry {
    update: 2,
    device: Vec::new(),
    host: vec![(LR, 0.25)],
  });

  let failed = ring.drain_lagged(1);
  let next = ring.drain();

  assert_eq!(
    failed,
    Err("the device was lost".to_owned()),
    "the failure is reported, those steps lost"
  );
  assert_eq!(
    next.map(|read| read.len()),
    Ok(1),
    "the drain after it reads the step left queued"
  );
}

#[test]
fn values_are_bit_equal_at_lag_zero_and_two() -> Result<()> {
  for accumulate in [1, 2] {
    let (_, today) = run(accumulate, 0, 40, 10)?;
    let (_, lagged) = run(accumulate, 2, 40, 10)?;

    assert_eq!(
      today, lagged,
      "accumulate {accumulate}: the same values by update, as bits"
    );
  }

  Ok(())
}

#[test]
fn the_read_probe_returns() -> Result<()> {
  let probe = read_probe(&test_compute()?)?;

  println!("{probe:?}");

  Ok(())
}
