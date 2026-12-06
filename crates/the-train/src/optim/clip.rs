//! Global-norm clipping, written by hand: one norm over every gradient together, never one per tensor.
//!
//! The gradients are visited in module order twice: once to sum their squares on the device, once to multiply each
//! by the device scalar `min(1, clip / (norm + 1e-6))`. Nothing is read back to the host.

use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::GradientsParams;
use burn::tensor::Tensor;
use the_compute::ops::sum_all;

use super::OptimError;

/// The floor added to the norm before the clip divides by it: `min(1, clip / (norm + 1e-6))`.
pub const CLIP_EPSILON: f64 = 1e-6;

/// `grads` of `module` clipped to a global L2 norm of `clip`, and that norm before clipping, as a device scalar.
///
/// The norm is `sqrt(sum over every tensor and element of g^2)`, as `PyTorch`'s `clip_grad_norm_` takes it; Burn's own
/// norm clip scales each tensor by its own norm instead. A `clip` of 0 or less leaves the gradients as they are.
///
/// # Errors
///
/// [`OptimError::Empty`] when no parameter of `module` has a gradient in `grads`.
pub fn clip_global<M: Module>(
  grads: GradientsParams,
  module: &M,
  clip: f64,
) -> Result<(GradientsParams, Tensor<1>), OptimError> {
  let squared = squared_norm(&grads, module, None).ok_or(OptimError::Empty)?;
  let norm = squared.sqrt();

  if clip <= 0.0 {
    return Ok((grads, norm));
  }

  let factor = coefficient(norm.clone(), clip);

  Ok((scaled(grads, module, Factor::Device(&factor)), norm))
}

/// `min(1, clip / (norm + 1e-6))` as a device scalar.
pub(super) fn coefficient(norm: Tensor<1>, clip: f64) -> Tensor<1> {
  norm.add_scalar(CLIP_EPSILON).recip().mul_scalar(clip).clamp_max(1.0)
}

/// `running` plus the sum of the squares of `grads` over `module`'s parameters, in module order; `None` when neither
/// holds anything.
pub(super) fn squared_norm<M: Module>(
  grads: &GradientsParams,
  module: &M,
  running: Option<Tensor<1>>,
) -> Option<Tensor<1>> {
  let mut visitor = SquaredNorm { grads, sum: running };

  module.visit(&mut visitor);

  visitor.sum
}

/// What a gradient is multiplied by.
#[derive(Clone, Copy, Debug)]
pub(super) enum Factor<'a> {
  /// A host number.
  Host(f64),
  /// A device scalar, `[1]`.
  Device(&'a Tensor<1>),
}

/// `grads` of `module`, each multiplied by `factor`.
pub(super) fn scaled<M: Module>(mut grads: GradientsParams, module: &M, factor: Factor<'_>) -> GradientsParams {
  module.visit(&mut Scale {
    grads: &mut grads,
    factor,
  });

  grads
}

/// Sums the squares of a module's gradients.
struct SquaredNorm<'a> {
  /// The gradients.
  grads: &'a GradientsParams,
  /// The sum so far.
  sum: Option<Tensor<1>>,
}

impl ModuleVisitor for SquaredNorm<'_> {
  fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
    if let Some(grad) = self.grads.get::<D>(param.id) {
      let squares = sum_all(grad.square());

      self.sum = Some(match self.sum.take() {
        Some(sum) => sum + squares,
        None => squares,
      });
    }
  }
}

/// Multiplies a module's gradients by one factor.
struct Scale<'a> {
  /// The gradients, scaled in place.
  grads: &'a mut GradientsParams,
  /// The factor.
  factor: Factor<'a>,
}

impl ModuleVisitor for Scale<'_> {
  fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
    if let Some(grad) = self.grads.remove::<D>(param.id) {
      let scaled = match self.factor {
        Factor::Host(factor) => grad.mul_scalar(factor),
        Factor::Device(factor) => {
          let shape = grad.dims();
          let factor: Tensor<D> = factor.clone().unsqueeze();

          grad * factor.expand(shape)
        }
      };

      self.grads.register::<D>(param.id, scaled);
    }
  }
}

/// Adds `more` into `sum`, parameter by parameter in module order, and returns the sum.
pub(super) fn add<M: Module>(mut sum: GradientsParams, mut more: GradientsParams, module: &M) -> GradientsParams {
  module.visit(&mut Add {
    sum: &mut sum,
    more: &mut more,
  });

  sum
}

/// Adds one module's gradients into another set.
struct Add<'a> {
  /// The running sum.
  sum: &'a mut GradientsParams,
  /// The gradients added.
  more: &'a mut GradientsParams,
}

impl ModuleVisitor for Add<'_> {
  fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
    let total = match (self.sum.remove::<D>(param.id), self.more.remove::<D>(param.id)) {
      (Some(sum), Some(more)) => sum + more,
      (Some(only), None) | (None, Some(only)) => only,
      (None, None) => return,
    };

    self.sum.register::<D>(param.id, total);
  }
}
