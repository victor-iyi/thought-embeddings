//! [`read_probe`]: what a device read does when it is issued before the device has caught up: whether issuing it
//! already finds it done, and how long resolving an older entry takes beside resolving the newest one.

use std::time::{Duration, Instant};

use burn::tensor::{Tensor, TensorData};
use the_compute::Compute;
use the_compute::ops::sum_all;

use crate::error::TrainError;
use crate::optim::{IssuedRead, OptimError};

/// Heavy steps queued before the probed entry's read is issued.
const STEPS_BEFORE: usize = 4;

/// Heavy steps queued after the probed entry's read is issued, before it is resolved.
const STEPS_AFTER: usize = 4;

/// Rows and columns of each step's square matmul.
const SIZE: usize = 256;

/// What [`read_probe`] saw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadProbe {
  /// Whether the older entry's read was done at the one poll that issued it.
  pub first_poll_ready: bool,
  /// How long resolving the older entry took, with more steps queued after it.
  pub older: Duration,
  /// How long resolving the newest entry took.
  pub newest: Duration,
}

/// Queues `STEPS_BEFORE` heavy steps (a matmul chain), issues the read of the last one's scalar as the ring does at
/// push, queues `STEPS_AFTER` more, then times resolving that older entry and resolving the newest one.
///
/// # Errors
///
/// [`OptimError::Read`] when either read fails.
pub fn read_probe(compute: &Compute) -> Result<ReadProbe, TrainError> {
  let device = compute.device();
  #[expect(clippy::cast_precision_loss, reason = "a small index")]
  let values: Vec<f32> = (0..SIZE * SIZE)
    .map(|index| ((index % 97) as f32 - 48.0) / 4096.0)
    .collect();
  let weight = Tensor::<2>::from_data(TensorData::new(values, [SIZE, SIZE]), device);
  let mut x = weight.clone();

  let step = |x: Tensor<2>| {
    let next = x.matmul(weight.clone()).tanh();
    let scalar = sum_all(next.clone());

    (next, scalar)
  };

  let mut older = None;

  for _ in 0..STEPS_BEFORE {
    let (next, scalar) = step(x);
    x = next;
    older = Some(scalar);
  }

  let older = older.map(IssuedRead::issue);
  let first_poll_ready = older.as_ref().is_some_and(IssuedRead::first_poll_ready);
  let mut newest = None;

  for _ in 0..STEPS_AFTER {
    let (next, scalar) = step(x);
    x = next;
    newest = Some(scalar);
  }

  let started = Instant::now();
  older
    .map(IssuedRead::into_result)
    .transpose()
    .map_err(OptimError::Read)?;
  let older = started.elapsed();

  let started = Instant::now();
  newest
    .map(|scalar| IssuedRead::issue(scalar).into_result())
    .transpose()
    .map_err(OptimError::Read)?;
  let newest = started.elapsed();

  Ok(ReadProbe {
    first_poll_ready,
    older,
    newest,
  })
}
