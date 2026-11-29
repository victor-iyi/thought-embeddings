//! The training loss: a symmetric multi-positive InfoNCE against the step's unique texts, each anchor's negatives in
//! its length band and task, plus the variance and covariance terms.
//!
//! ```text
//! L_e2t = - 1/|V| sum_{i in V} log [ sum_{j in P(i)} exp(s z_i . t_j) / sum_{k in K(i)} exp(s z_i . t_k) ]
//! L_t2e = the same with the roles of z and t exchanged
//! L     = (L_e2t + L_t2e) / 2 + lambda_v L_var + lambda_c L_cov
//! ```
//!
//! The logits are `[B, U]` against the `U` unique texts, with `ln c[i, u]` (the readings of text `u` among anchor
//! `i`'s candidates) added to each column: duplicated columns of the `[B, B]` form are equal, so this is the same
//! value at `1 / P` of the logits. A masked logit is the most negative finite f32. An anchor with fewer candidates
//! than the loss asks for stays in and is counted ([`Terms::short_band`]); its band is never widened.

mod loss;
mod masks;

use burn::module::{Module, Param};
use burn::tensor::{Tensor, TensorData};
use the_compute::Compute;

pub use loss::VARIANCE_EPSILON;
pub use masks::StepMasks;
pub(crate) use masks::{MaskTables, MaskTensors};

use crate::parts::{InfoNce, LossPart};

/// The errors of the `objective` module.
///
/// # Examples
///
/// ```
/// use the_train::objective::ObjectiveError;
///
/// let error = ObjectiveError::Plan("a step with no real reading".into());
///
/// assert_eq!(error.to_string(), "the step's loss masks do not read: a step with no real reading");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum ObjectiveError {
  /// A loss setting no objective can be built from.
  #[error("the loss settings cannot run: {0}")]
  Config(String),

  /// A step plan whose loss masks cannot be read.
  #[error("the step's loss masks do not read: {0}")]
  Plan(String),
}

/// The path of the learned logit scale: its parameter id is derived from it, as every model parameter's is.
pub const LOGIT_SCALE: &str = "logit_scale";

/// The loss's learned part, the log of the logit scale `theta`, and its fixed settings.
#[derive(Module, Debug)]
pub struct Objective {
  /// `[1]`: `theta`; the scale is `min(exp(theta), max_scale)`.
  pub logit_scale: Param<Tensor<1>>,
  /// The largest logit scale.
  pub max_scale: f64,
  /// The weight of the variance term, `lambda_v`.
  pub variance: f64,
  /// The weight of the covariance term, `lambda_c`.
  pub covariance: f64,
}

/// One step's loss and each of its terms, as device scalars, and the step's anchor counts.
#[derive(Clone, Debug)]
pub struct Terms {
  /// `L`: what the step minimises.
  pub total: Tensor<1>,
  /// EEG to text.
  pub e2t: Tensor<1>,
  /// Text to EEG.
  pub t2e: Tensor<1>,
  /// The variance term, unweighted.
  pub var: Tensor<1>,
  /// The covariance term, unweighted.
  pub cov: Tensor<1>,
  /// The logit scale `s` the step used.
  pub scale: Tensor<1>,
  /// Real readings, `|V|`.
  pub anchors: u32,
  /// Anchors whose band held fewer candidates than the loss asks for.
  pub short_band: u32,
}

impl Objective {
  /// The objective `loss` describes, its scale started at `1 / temperature`, on the training device of `compute`.
  ///
  /// # Errors
  ///
  /// [`ObjectiveError::Config`] for a temperature or largest scale that is not positive and finite, or a term weight
  /// that is negative or not finite.
  pub fn new(loss: &LossPart, compute: &Compute) -> Result<Self, ObjectiveError> {
    let LossPart::InfoNce(info_nce) = loss;

    check(info_nce)?;

    let theta = (1.0 / info_nce.temperature).ln();
    #[expect(
      clippy::cast_possible_truncation,
      reason = "the parameter is f32, as every weight is"
    )]
    let value = Tensor::<1>::from_data(TensorData::new(vec![theta as f32], [1]), &compute.training());

    Ok(Self {
      logit_scale: Param::initialized(the_nn::init::param_id(LOGIT_SCALE), value.require_grad()),
      max_scale: info_nce.max_scale,
      variance: info_nce.vicreg.variance,
      covariance: info_nce.vicreg.covariance,
    })
  }

  /// The logit scale, `min(exp(theta), max_scale)`, as a device scalar.
  #[must_use]
  pub fn scale(&self) -> Tensor<1> {
    self.logit_scale.val().exp().clamp_max(self.max_scale)
  }

  /// The loss of sentence vectors `z` (`[B, d_e]`, not normalised) against the step's unique texts `texts`
  /// (`[U, d_e]`, unit rows, in column order: [`StepMasks::texts`]) under `masks`.
  ///
  /// # Panics
  ///
  /// When `z` is not `[B, d_e]` or `texts` not `[U, d_e]` for the masks' `B` and `U`.
  #[must_use]
  pub fn forward(&self, z: Tensor<2>, texts: Tensor<2>, masks: &StepMasks) -> Terms {
    let [rows, width] = z.dims();
    let [texts_rows, text_width] = texts.dims();

    assert_eq!(rows, masks.rows, "sentence vectors against the step's readings");
    assert_eq!(texts_rows, masks.texts, "texts against the step's unique texts");
    assert_eq!(width, text_width, "the sentence width against the text width");

    let scale = self.scale();
    let logits = loss::unit_rows(z.clone())
      .matmul(texts.transpose())
      .mul(scale.clone().unsqueeze::<2>().expand([rows, texts_rows]));

    let (e2t, t2e) = loss::info_nce(logits, masks);
    let (var, cov) = loss::vicreg(z, masks);
    let total = (e2t.clone() + t2e.clone()).div_scalar(2.0)
      + var.clone().mul_scalar(self.variance)
      + cov.clone().mul_scalar(self.covariance);

    Terms {
      total,
      e2t,
      t2e,
      var,
      cov,
      scale,
      anchors: masks.anchors,
      short_band: masks.short_band,
    }
  }
}

/// Checks the settings of an InfoNCE loss.
fn check(loss: &InfoNce) -> Result<(), ObjectiveError> {
  let positive = |value: f64| value.is_finite() && value > 0.0;
  let weight = |value: f64| value.is_finite() && value >= 0.0;

  if !positive(loss.temperature) {
    return Err(ObjectiveError::Config(format!(
      "the temperature {} is not positive and finite",
      loss.temperature
    )));
  }

  if !positive(loss.max_scale) {
    return Err(ObjectiveError::Config(format!(
      "the largest scale {} is not positive and finite",
      loss.max_scale
    )));
  }

  if !weight(loss.vicreg.variance) || !weight(loss.vicreg.covariance) {
    return Err(ObjectiveError::Config(format!(
      "the variance and covariance weights {} and {} are not both at least 0 and finite",
      loss.vicreg.variance, loss.vicreg.covariance
    )));
  }

  Ok(())
}
