//! A step's gradients, in one pass or a chunk of readings at a time (`GradCache`).
//!
//! ```text
//! 1. embed every chunk with no graph; keep z on the device
//! 2. make z a tracked leaf, compute the loss, backward, keep dL/dz; the logit scale takes its gradient here
//! 3. for each chunk again, with the graph: forward, the surrogate sum(z_chunk * dL/dz_chunk), backward, accumulate
//! ```
//!
//! Pass 3 draws the same dropout masks as pass 1, since a mask is a function of the seed, the update, the site and
//! the row alone, whatever chunk the row is in. The result equals the one-pass gradient to a tolerance, not bit for
//! bit: the chunks' sums are added in another order.

use burn::module::Module;
use burn::optim::GradientsParams;
use burn::tensor::Tensor;
use the_compute::ops::sum_all;
use the_nn::batch::FitOp;
use the_nn::model::{Input, Mode, Model};

use super::clip;
use crate::objective::{Objective, StepMasks, Terms};

/// One step's gradients: the model's and the objective's (the logit scale's).
#[derive(Debug)]
pub struct StepGradients {
  /// The model's parameters' gradients.
  pub model: GradientsParams,
  /// The objective's parameters' gradients.
  pub objective: GradientsParams,
}

/// The gradients of one batch `input` in one forward and backward pass, with dropout on, and the loss's terms.
#[must_use]
pub fn full_gradients<'a>(
  model: &Model,
  objective: &Objective,
  input: impl Into<Input<'a>>,
  fit: &FitOp,
  texts: &Tensor<2>,
  masks: &StepMasks,
) -> (StepGradients, Terms) {
  let z = model.encode(input, fit, Mode::Train);
  let terms = objective.forward(z, texts.clone(), masks);
  let gradients = gradients_of(&terms.total, model, objective);

  (gradients, terms)
}

/// The gradients of `total` for `model`'s parameters and `objective`'s, in one backward pass.
pub(crate) fn gradients_of<M: Module>(total: &Tensor<1>, model: &M, objective: &Objective) -> StepGradients {
  let mut grads = total.backward();

  StepGradients {
    model: GradientsParams::from_module(&mut grads, model),
    objective: GradientsParams::from_module(&mut grads, objective),
  }
}

/// The gradients of one batch given as `chunks` (consecutive readings of the step, in order, together its `B`
/// rows), a chunk at a time, with dropout on, and the loss's terms.
///
/// Only one chunk's activations are held for a backward pass at a time; the whole batch's sentence vectors and their
/// gradient stay on the device between the passes.
///
/// # Panics
///
/// When the chunks' rows do not add up to the masks' `B`.
#[must_use]
pub fn cached_gradients(
  model: &Model,
  objective: &Objective,
  chunks: &[Input<'_>],
  fit: &FitOp,
  texts: &Tensor<2>,
  masks: &StepMasks,
) -> (StepGradients, Terms) {
  // Pass 1: every chunk with no graph.
  let frozen = model.valid();
  let parts: Vec<Tensor<2>> = chunks
    .iter()
    .map(|chunk| frozen.encode(*chunk, fit, Mode::Train))
    .collect();
  let z = Tensor::cat(parts, 0);

  assert_eq!(z.dims()[0], masks.rows, "the chunks' readings against the step's");

  // Pass 2: the loss on the cached vectors, its gradient kept for the chunks and the logit scale's taken now.
  let leaf = z.autodiff().require_grad();
  let terms = objective.forward(leaf.clone(), texts.clone(), masks);
  let mut grads = terms.total.backward();
  let dz = leaf
    .grad(&grads)
    .unwrap_or_else(|| Tensor::zeros(leaf.dims(), &leaf.device().inner()));
  let objective_grads = GradientsParams::from_module(&mut grads, objective);

  // Pass 3: each chunk again with the graph, pulled by its slice of dL/dz.
  let mut model_grads = GradientsParams::new();
  let mut start = 0;

  for chunk in chunks {
    let z = model.encode(*chunk, fit, Mode::Train);
    let rows = z.dims()[0];
    let pull = dz.clone().slice(start..start + rows);
    let surrogate = sum_all(z * pull);

    model_grads = clip::add(
      model_grads,
      GradientsParams::from_grads(surrogate.backward(), model),
      model,
    );
    start += rows;
  }

  let gradients = StepGradients {
    model: model_grads,
    objective: objective_grads,
  };

  (gradients, terms)
}
