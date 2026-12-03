//! The training loss against the step's unique texts, each anchor's candidates in its length band and task: a
//! symmetric multi-positive InfoNCE, or D-SigLIP; plus the variance and covariance terms.
//!
//! D-SigLIP (d'Ascoli et al., 2025) scores every pair of a real reading and a candidate text with a sigmoid, its own
//! text the one positive, under a learned scale and bias:
//!
//! ```text
//! L_sig = - 1/|V| sum_{i in V} sum_{u in K(i)} log sigmoid(y_iu (s z_i . t_u + b))      y_iu = +1 own, -1 other
//! ```
//!
//! A word read several times in a step is one column, so no reading of it is ever another's negative: the repeats
//! are dropped from the negatives, as the D in D-SigLIP asks. Its terms report `L_sig` as `e2t` and zero as `t2e`.
//!
//! The InfoNCE:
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

use crate::parts::{DSiglip, LossPart, Vicreg};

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

/// The path of D-SigLIP's learned logit bias.
pub const LOGIT_BIAS: &str = "logit_bias";

/// Which loss an [`Objective`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
  /// Symmetric multi-positive InfoNCE.
  InfoNce,
  /// D-SigLIP.
  DSiglip,
}

/// The loss's learned part, the log of the logit scale `theta` (and D-SigLIP's bias), and its fixed settings.
#[derive(Module, Debug)]
pub struct Objective {
  /// `[1]`: `theta`; the scale is `min(exp(theta), max_scale)`.
  pub logit_scale: Param<Tensor<1>>,
  /// `[1]`: D-SigLIP's logit bias `b`; none under InfoNCE, whose state holds no bias.
  pub logit_bias: Option<Param<Tensor<1>>>,
  /// Which loss.
  #[module(skip)]
  pub form: Form,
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
    let (form, temperature, max_scale, vicreg, bias) = match loss {
      LossPart::InfoNce(info_nce) => (
        Form::InfoNce,
        info_nce.temperature,
        info_nce.max_scale,
        info_nce.vicreg.clone(),
        None,
      ),
      LossPart::DSiglip(siglip) => {
        check_bias(siglip)?;

        (
          Form::DSiglip,
          siglip.temperature,
          siglip.max_scale,
          siglip.vicreg.clone(),
          Some(siglip.bias),
        )
      }
    };

    check(temperature, max_scale, &vicreg)?;

    Ok(Self {
      logit_scale: scalar(LOGIT_SCALE, (1.0 / temperature).ln(), compute),
      logit_bias: bias.map(|bias| scalar(LOGIT_BIAS, bias, compute)),
      form,
      max_scale,
      variance: vicreg.variance,
      covariance: vicreg.covariance,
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

    let (e2t, t2e) = match (&self.form, &self.logit_bias) {
      (Form::DSiglip, Some(bias)) => {
        let logits = logits + bias.val().unsqueeze::<2>().expand([rows, texts_rows]);
        let sigmoid = loss::d_siglip(logits, masks);
        let device = sigmoid.device();

        (sigmoid, Tensor::zeros([1], &device))
      }
      _ => loss::info_nce(logits, masks),
    };
    let (var, cov) = loss::vicreg(z, masks);
    // The sigmoid loss has one direction: it is the whole contrastive term, not half of it.
    let contrastive = match self.form {
      Form::DSiglip => e2t.clone(),
      Form::InfoNce => (e2t.clone() + t2e.clone()).div_scalar(2.0),
    };
    let total = contrastive + var.clone().mul_scalar(self.variance) + cov.clone().mul_scalar(self.covariance);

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

/// `[1]`: a learned scalar at `path`, started at `value`, on the training device of `compute`.
fn scalar(path: &str, value: f64, compute: &Compute) -> Param<Tensor<1>> {
  #[expect(
    clippy::cast_possible_truncation,
    reason = "the parameter is f32, as every weight is"
  )]
  let value = Tensor::<1>::from_data(TensorData::new(vec![value as f32], [1]), &compute.training());

  Param::initialized(the_nn::init::param_id(path), value.require_grad())
}

/// Checks the settings every loss shares: its temperature, its largest scale and its term weights.
fn check(temperature: f64, max_scale: f64, vicreg: &Vicreg) -> Result<(), ObjectiveError> {
  let positive = |value: f64| value.is_finite() && value > 0.0;
  let weight = |value: f64| value.is_finite() && value >= 0.0;

  if !positive(temperature) {
    return Err(ObjectiveError::Config(format!(
      "the temperature {temperature} is not positive and finite"
    )));
  }

  if !positive(max_scale) {
    return Err(ObjectiveError::Config(format!(
      "the largest scale {max_scale} is not positive and finite"
    )));
  }

  if !weight(vicreg.variance) || !weight(vicreg.covariance) {
    return Err(ObjectiveError::Config(format!(
      "the variance and covariance weights {} and {} are not both at least 0 and finite",
      vicreg.variance, vicreg.covariance
    )));
  }

  Ok(())
}

/// Checks D-SigLIP's starting bias.
fn check_bias(loss: &DSiglip) -> Result<(), ObjectiveError> {
  if loss.bias.is_finite() {
    return Ok(());
  }

  Err(ObjectiveError::Config(format!(
    "the starting bias {} is not finite",
    loss.bias
  )))
}
