//! What a device's first step costs: a tiny transformer step on a shape it has not run, against the same step again.
//!
//! The runtime fixes its settings once per process, so a fresh tuning folder cannot be had inside one: the cold row
//! builds a new model and a step of a shape this process has not run yet for every iteration, which is what a
//! device pays to meet a new shape (a kernel it must compile once, an autotune it must run). Compiling a kernel
//! the first time is paid by the first iteration of the first cold row only; run the bench target alone to see it.

use std::cell::Cell;

use the::compute::Compute;
use the::compute::ops::sum_all;
use the::nn::dropout::Mode;

use super::device::sync;
use crate::error::BenchError;
use crate::suite::Suite;
use crate::suites::nn::Workload;
use crate::suites::nn::step::{Prepared, Sizes};

/// The shapes one cold run goes through before one repeats.
const SHAPES: usize = 24;

/// A step of the tiny transformer, forward and backward from the sum of its sentence vectors, then a wait.
fn train(step: &Prepared, compute: &Compute) -> Result<(), BenchError> {
  let sentences = step.model.encode(&step.batch, &step.fit, Mode::Train);
  let gradients = sum_all(sentences).backward();

  sync(compute)?;
  drop(gradients);

  Ok(())
}

/// The benchmarks `first-step/cold` and `first-step/warm`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a step fails.
pub(super) fn benchmarks(suite: &mut Suite, compute: &Compute) -> Result<(), BenchError> {
  let counter = Cell::new(0_usize);

  suite.bench("first-step/cold", |b| {
    b.throughput_items(1);

    b.try_iter_with_setup(
      || {
        // A step of one more window each time, so no shape repeats within a lap of `SHAPES`.
        let lap = counter.get() % SHAPES;
        counter.set(counter.get() + 1);

        Prepared::make(compute, Sizes::tiny(), Workload::tiny_of(lap), true)
      },
      |step| {
        train(&step, compute)?;

        Ok(step)
      },
    )
  })?;

  suite.bench("first-step/warm", |b| {
    let step = Prepared::make(compute, Sizes::tiny(), Workload::tiny_of(0), true)?;

    // The same step, run once before the clock starts: the kernels it needs are built and its shapes are known.
    train(&step, compute)?;
    b.throughput_items(1);

    b.try_iter(|| train(&step, compute))
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_first_step_of_a_new_shape_and_its_repeat_both_run() -> Result<(), BenchError> {
    let compute = super::super::device::for_tests()?;
    let step = Prepared::make(compute, Sizes::tiny(), Workload::tiny_of(3), true)?;

    train(&step, compute)?;
    train(&step, compute)
  }
}
