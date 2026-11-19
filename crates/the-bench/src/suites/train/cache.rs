//! `GradCache`: the gradients of one step computed whole, and in chunks of readings with the loss's gradient cached
//! between two passes.

use the::compute::burn::module::{Module, ModuleVisitor, Param};
use the::compute::burn::optim::GradientsParams;
use the::compute::burn::tensor::Tensor;
use the::nn::batch::{DeviceBatch, FitOp};
use the::nn::model::{Input, Model};
use the::train::feed::{FeedMode, FeedOptions, MaskSource};
use the::train::objective::{Objective, StepMasks};
use the::train::optim::{cached_gradients, full_gradients};
use the::view::UNSET;

use super::Shared;
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::compute::device::sync;
use crate::suites::feed::rig::{Rig, SEED, next_plan};
use crate::suites::lazily;

/// Readings in a chunk of the cached step, at full size: half the default batch.
const CHUNK: usize = 64;

/// The same in a quick run, whose batch is eight readings.
const QUICK_CHUNK: usize = 4;

/// The most the cached gradients may differ from the whole step's, relative to the largest gradient. Measured on
/// Flex by `the-train`'s own test at 7.8e-7 over six chunk layouts; this is the bound that test holds.
const TOLERANCE: f64 = 1e-5;

/// One step's modules and its batch, whole and in chunks.
struct Setup {
  /// The model.
  model: Model,
  /// The objective.
  objective: Objective,
  /// The fit.
  fit: FitOp,
  /// The text vector of each of the step's texts.
  texts: Tensor<2>,
  /// The loss's masks.
  masks: StepMasks,
  /// The step as one batch.
  whole: DeviceBatch,
  /// The step cut into consecutive chunks of readings.
  chunks: Vec<DeviceBatch>,
}

impl Setup {
  /// The first step of the rig's epoch, packed whole and in chunks of `chunk` readings.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] for a feed, a model or a mask that fails.
  fn make(rig: &Rig, chunk: usize) -> Result<Self, BenchError> {
    let options = FeedOptions {
      plan_only: true,
      ..rig.options(FeedMode::Stream, MaskSource::Host)
    };
    let mut feed = rig.feed(&options)?;
    let fit = rig.fit(&feed)?;
    let plan = next_plan(&mut feed)?;

    let masks = StepMasks::new(&plan, rig.compute.device()).map_err(BenchError::other)?;
    let texts = masks.texts(&rig.texts());

    // A short batch's padding rows come last; a chunk holds its real readings and is padded to its size.
    let mut pack = |units: &[u32]| -> Result<DeviceBatch, BenchError> {
      let real = units.iter().take_while(|&&unit| unit != UNSET).count();
      let (mut batch, spent) = feed
        .batch_padded(&units[..real], units.len())
        .map_err(BenchError::other)?;

      batch.update = plan.update;
      feed.recycle(spent);

      Ok(batch)
    };

    let whole = pack(&plan.units)?;
    let chunks = plan.units.chunks(chunk).map(&mut pack).collect::<Result<Vec<_>, _>>()?;

    Ok(Self {
      model: rig.model(SEED)?,
      objective: Objective::new(&rig.recipe.loss, rig.compute).map_err(BenchError::other)?,
      fit,
      texts,
      masks,
      whole,
      chunks,
    })
  }

  /// The step's gradients computed whole.
  fn off(&self) -> the::train::optim::StepGradients {
    full_gradients(
      &self.model,
      &self.objective,
      &self.whole,
      &self.fit,
      &self.texts,
      &self.masks,
    )
    .0
  }

  /// The step's gradients computed in chunks.
  fn cached(&self) -> the::train::optim::StepGradients {
    let inputs: Vec<Input<'_>> = self.chunks.iter().map(Input::from).collect();

    cached_gradients(
      &self.model,
      &self.objective,
      &inputs,
      &self.fit,
      &self.texts,
      &self.masks,
    )
    .0
  }
}

/// Every gradient of `module` in `grads`, by parameter, as f64.
///
/// # Errors
///
/// [`BenchError::Other`] naming the first parameter whose gradient is missing or cannot be read back.
fn collect<M: Module>(grads: &GradientsParams, module: &M) -> Result<Vec<Vec<f64>>, BenchError> {
  /// Reads each parameter's gradient, and keeps the first one that is missing or does not read.
  struct Read<'a> {
    /// The gradients.
    grads: &'a GradientsParams,
    /// Each parameter's gradient, in the module's order.
    values: Vec<Vec<f64>>,
    /// The first failure.
    failure: Option<String>,
  }

  impl ModuleVisitor for Read<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
      if self.failure.is_some() {
        return;
      }

      let Some(grad) = self.grads.get::<D>(param.id) else {
        self.failure = Some(format!("parameter {} has no gradient", param.id));

        return;
      };

      match grad.into_data().convert::<f32>().try_to_vec::<f32>() {
        Ok(values) => self.values.push(values.into_iter().map(f64::from).collect()),
        Err(error) => {
          self.failure = Some(format!(
            "the gradient of parameter {} does not read: {error:?}",
            param.id
          ));
        }
      }
    }
  }

  let mut read = Read {
    grads,
    values: Vec::new(),
    failure: None,
  };
  module.visit(&mut read);

  match read.failure {
    Some(failure) => Err(BenchError::other(failure)),
    None => Ok(read.values),
  }
}

/// The largest difference of two gradients over the largest absolute value of the first.
///
/// # Errors
///
/// [`BenchError::Check`] unless both hold the same parameters, each of the same length, and hold something.
fn relative(want: &[Vec<f64>], got: &[Vec<f64>]) -> Result<f64, BenchError> {
  check(
    !want.is_empty()
      && want.len() == got.len()
      && want.iter().zip(got).all(|(a, b)| a.len() == b.len())
      && want.iter().any(|a| !a.is_empty()),
    "both gradients hold the same parameters, each of one shape",
  )?;

  let peak = want.iter().flatten().fold(0.0_f64, |peak, value| peak.max(value.abs()));

  let error = want
    .iter()
    .zip(got)
    .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
    .fold(0.0_f64, f64::max);

  Ok(error / peak.max(f64::MIN_POSITIVE))
}

/// Computes the step's gradients whole and in chunks, and holds them equal to the bound.
///
/// Returns the largest relative difference, over the model's and the objective's gradients.
///
/// # Errors
///
/// [`BenchError::Check`] if the chunks' gradients differ from the whole step's by more than [`TOLERANCE`], or if a
/// gradient is missing or misshapen.
fn gap(setup: &Setup) -> Result<f64, BenchError> {
  let (whole, chunked) = (setup.off(), setup.cached());
  let error = relative(
    &collect(&whole.model, &setup.model)?,
    &collect(&chunked.model, &setup.model)?,
  )?
  .max(relative(
    &collect(&whole.objective, &setup.objective)?,
    &collect(&chunked.objective, &setup.objective)?,
  )?);

  check(
    error <= TOLERANCE,
    "the gradients of the chunks are the whole step's, to the bound",
  )?;

  Ok(error)
}

/// The benchmarks `gradcache/off` and `gradcache/64`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the chunks' gradients differ from the whole step's by more than the bound.
pub(super) fn benchmarks(suite: &mut Suite, shared: &mut Shared) -> Result<(), BenchError> {
  let chunk = suite.sized(CHUNK, QUICK_CHUNK);
  let mut setup: Option<Setup> = None;
  let mut measured = None;

  for name in ["gradcache/off", "gradcache/64"] {
    suite.bench(name, |b| {
      let rig = shared.rig.get(b.scratch())?;
      let setup = lazily(&mut setup, || Setup::make(rig, chunk))?;

      if measured.is_none() {
        measured = Some(gap(setup)?);
      }

      b.throughput_items(setup.masks.rows as u64);

      if name == "gradcache/off" {
        b.try_iter(|| {
          let gradients = setup.off();

          sync(rig.compute)?;

          Ok(gradients)
        })
      } else {
        b.try_iter(|| {
          let gradients = setup.cached();

          sync(rig.compute)?;

          Ok(gradients)
        })
      }
    })?;
  }

  if let Some(error) = measured {
    shared.notes.push(format!(
      "gradcache: the step's gradients cached in chunks of {chunk} readings differ from the whole step's by at most \
       {error:.1e} of the largest gradient; the batches are packed before the clock starts, so the rows hold the two \
       backward passes and not the feed (a quick run cuts chunks of {QUICK_CHUNK})"
    ));
  }

  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::suites::feed::rig;
  use crate::testing::TestResult;

  #[test]
  fn the_difference_of_gradients_is_taken_over_the_largest_gradient_of_the_first() -> TestResult {
    let want = vec![vec![1.0, -4.0], vec![2.0]];
    let got = vec![vec![1.0, -3.0], vec![2.0]];

    assert!(
      (relative(&want, &got)? - 0.25).abs() < 1e-12,
      "a gap of 1 over a peak of 4"
    );
    assert!(relative(&want, &want)?.abs() < f64::MIN_POSITIVE);

    Ok(())
  }

  #[test]
  fn gradients_of_other_parameters_or_shapes_or_none_are_refused_not_truncated() {
    let want = vec![vec![1.0, -4.0], vec![2.0]];

    assert!(relative(&want, &[vec![1.0, -4.0]]).is_err(), "a parameter missing");
    assert!(
      relative(&want, &[vec![1.0], vec![2.0]]).is_err(),
      "a gradient cut short"
    );
    assert!(relative(&[], &[]).is_err(), "nothing to compare");
    assert!(relative(&[vec![]], &[vec![]]).is_err(), "only empty gradients");
  }

  #[test]
  fn gradients_cached_in_chunks_are_the_whole_steps_to_the_bound_on_flex() -> TestResult {
    let rig = rig::for_tests()?;
    let setup = Setup::make(&rig, QUICK_CHUNK)?;

    assert!(gap(&setup)? <= TOLERANCE);

    Ok(())
  }
}
