//! Initial weights made on the host, the same bytes in every process and on every machine, and parameter ids derived
//! from each parameter's path.
//!
//! Every value is a uniform draw from the counter-based [`draw`], scaled with `sqrt` alone: no logarithm, cosine or
//! exponential is called, so the bytes do not depend on a machine's maths library. Burn's generator is never used.
//! A parameter's id is a function of its path, so a weight file's bytes are a function of the weights, and an
//! optimiser state keyed by id follows the weights through any container.

mod skeleton;

use burn::module::{Module, ParamId};
use burn::store::{ModuleSnapshot, bridge};
use burn::tensor::{DType, TensorData};
use the_compute::counter::{draw, stream};
use the_formats::{Dtype, TensorView, digest};
use the_store::Key;

pub use self::skeleton::skeleton;
use crate::config::ParamShape;
use crate::error::NnError;

/// The errors of the `init` module.
///
/// # Examples
///
/// ```
/// use the_nn::init::InitError;
///
/// let error = InitError::FanIn { path: "f.weight".to_owned(), shape: vec![5] };
///
/// assert!(error.to_string().starts_with("`f.weight` of shape [5] has no fan-in"));
/// ```
#[derive(Debug, thiserror::Error)]
pub enum InitError {
  /// A fan-in scheme asked of a tensor whose fan-in its shape does not give.
  #[error(
    "`{path}` of shape {shape:?} has no fan-in: the fan-in scheme takes a map `[in, out]` or a convolution `[out, in, kernel]`"
  )]
  FanIn {
    /// The parameter's path.
    path: String,
    /// Its shape.
    shape: Vec<usize>,
  },

  /// A parameter that is not a float tensor.
  #[error("`{path}` is a {dtype:?} tensor; initial weights are drawn for float parameters only")]
  NotFloat {
    /// The parameter's path.
    path: String,
    /// Its Burn element type.
    dtype: DType,
  },

  /// The module did not take every initial tensor, or took one with an error.
  #[error("the module did not take its initial weights: {0}")]
  Apply(String),
}

/// The version of the initial weights: bumped by hand when a scheme, the draw or the path hash changes.
pub const INIT_VERSION: u32 = 1;

/// How a parameter's initial values are drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scheme {
  /// All zeros: biases, norm shifts, log-gains.
  Zeros,
  /// All ones: norm scales.
  Ones,
  /// Uniform in `(-1 / sqrt(fan_in), 1 / sqrt(fan_in))`: maps `[in, out]` (fan-in `in`) and convolutions
  /// `[out, in, kernel]` (fan-in `in * kernel`).
  FanIn,
  /// Uniform in `(-bound, bound)`.
  Uniform {
    /// The half-width of the interval.
    bound: f64,
  },
}

/// The scheme a parameter's role names, read from the last segment of its path: `gamma` -> [`Scheme::Ones`];
/// `beta`, `bias` and `log_gain` -> [`Scheme::Zeros`]; anything else -> [`Scheme::FanIn`].
///
/// # Examples
///
/// ```
/// use the_nn::init::{Scheme, by_role};
///
/// assert_eq!(by_role("temporal.blocks.0.norm1.gamma"), Scheme::Ones);
/// assert_eq!(by_role("head.fc1.bias"), Scheme::Zeros);
/// assert_eq!(by_role("head.fc1.weight"), Scheme::FanIn);
/// ```
#[must_use]
pub fn by_role(path: &str) -> Scheme {
  match path.rsplit('.').next().unwrap_or(path) {
    "gamma" => Scheme::Ones,
    "beta" | "bias" | "log_gain" => Scheme::Zeros,
    _ => Scheme::FanIn,
  }
}

/// The 64-bit hash of a parameter path: the first 8 bytes, little-endian, of a BLAKE3 digest of the path.
///
/// The digest is the workspace's tensor digest of an empty tensor named by the path, which hashes the path's bytes
/// under a fixed domain prefix, so the value is the same in every process and on every machine.
#[must_use]
pub fn path_hash(path: &str) -> u64 {
  let key = digest::tensors([TensorView {
    name: path,
    dtype: Dtype::U8,
    shape: &[0],
    bytes: &[],
  }]);
  let mut first = [0_u8; 8];
  first.copy_from_slice(&key.as_bytes()[..8]);

  u64::from_le_bytes(first)
}

/// The parameter id of `path`: [`path_hash`] as a Burn [`ParamId`].
///
/// # Examples
///
/// ```
/// use the_nn::init::param_id;
///
/// assert_eq!(param_id("head.fc1.weight"), param_id("head.fc1.weight"));
/// assert_ne!(param_id("head.fc1.weight"), param_id("head.fc2.weight"));
/// ```
#[must_use]
pub fn param_id(path: &str) -> ParamId {
  ParamId::from(path_hash(path))
}

/// One parameter's initial values.
#[derive(Clone, Debug, PartialEq)]
pub struct Initial {
  /// The parameter's path.
  pub path: String,
  /// Its shape, outermost first.
  pub shape: Vec<usize>,
  /// Its values, row-major.
  pub values: Vec<f32>,
}

/// The initial values of one parameter at `path` of `shape` under `seed`.
///
/// Element `e` is drawn from `draw(draw(seed, INIT, path_hash(path)), INIT, e)`: one stream per tensor, so a tensor's
/// values depend on nothing but the seed, its path and its shape.
///
/// # Errors
///
/// [`InitError::FanIn`] when `scheme` is [`Scheme::FanIn`] and the shape gives no fan-in.
pub fn values(seed: u64, path: &str, shape: &[usize], scheme: Scheme) -> Result<Vec<f32>, NnError> {
  let count: usize = shape.iter().product();
  let bound = match scheme {
    Scheme::Zeros => return Ok(vec![0.0; count]),
    Scheme::Ones => return Ok(vec![1.0; count]),
    Scheme::Uniform { bound } => bound,
    Scheme::FanIn => {
      let fan_in = match shape {
        [inputs, _] => *inputs,
        [_, inputs, kernel] => inputs * kernel,
        _ => 0,
      };

      if fan_in == 0 {
        return Err(
          InitError::FanIn {
            path: path.to_owned(),
            shape: shape.to_vec(),
          }
          .into(),
        );
      }

      #[expect(
        clippy::cast_precision_loss,
        reason = "a fan-in is far below 2^53, where f64 is exact"
      )]
      let fan_in = fan_in as f64;

      1.0 / fan_in.sqrt()
    }
  };
  let tensor = draw(seed, stream::INIT, path_hash(path));

  // Sequential: the crate does not depend on rayon, and a model is initialised once per run.
  Ok(
    (0..count as u64)
      .map(|element| {
        // The top 53 bits as a uniform value in [0, 1): exact in f64, so every operation below is correctly rounded.
        #[expect(clippy::cast_precision_loss, reason = "53 bits convert to f64 exactly")]
        let unit = (draw(tensor, stream::INIT, element) >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);

        #[expect(
          clippy::cast_possible_truncation,
          reason = "the master weights are f32, rounded once to nearest"
        )]
        let value = (bound * (2.0 * unit - 1.0)) as f32;

        value
      })
      .collect(),
  )
}

/// The initial values of every parameter in `shapes` under `seed`, each drawn by the scheme `scheme` names for its
/// path.
///
/// # Errors
///
/// The errors of [`values`].
pub fn initial(seed: u64, shapes: &[ParamShape], scheme: &dyn Fn(&str) -> Scheme) -> Result<Vec<Initial>, NnError> {
  shapes
    .iter()
    .map(|param| {
      Ok(Initial {
        path: param.path.clone(),
        shape: param.shape.clone(),
        values: values(seed, &param.path, &param.shape, scheme(&param.path))?,
      })
    })
    .collect()
}

/// The tensor digest of initial weights: each path, `f32`, shape and little-endian bytes, sorted by path.
#[must_use]
pub fn digest(weights: &[Initial]) -> Key {
  let bytes: Vec<Vec<u8>> = weights
    .iter()
    .map(|weight| weight.values.iter().flat_map(|value| value.to_le_bytes()).collect())
    .collect();
  let shapes: Vec<Vec<u64>> = weights
    .iter()
    .map(|weight| weight.shape.iter().map(|dim| *dim as u64).collect())
    .collect();

  digest::tensors(
    weights
      .iter()
      .zip(&bytes)
      .zip(&shapes)
      .map(|((weight, bytes), shape)| TensorView {
        name: &weight.path,
        dtype: Dtype::F32,
        shape,
        bytes,
      }),
  )
}

/// Every float parameter of `module`, by path and shape, read without touching a value.
///
/// # Errors
///
/// [`InitError::NotFloat`] for a parameter that is not a float tensor.
pub fn shapes<M: Module>(module: &M) -> Result<Vec<ParamShape>, NnError> {
  module
    .collect(None, None, false)
    .into_iter()
    .map(|tensor| {
      if !tensor.dtype.is_float() {
        return Err(
          InitError::NotFloat {
            path: tensor.name.clone(),
            dtype: tensor.dtype,
          }
          .into(),
        );
      }

      Ok(ParamShape::new(tensor.name.clone(), tensor.shape.as_slice()))
    })
    .collect()
}

/// `model` with every float parameter set to its initial values under `seed` and its id set to [`param_id`] of its
/// path.
///
/// The values are made on the host by [`initial`] and applied as snapshots that carry the ids, so the module's own
/// values (Burn's zeros or ones) are never read.
///
/// # Errors
///
/// [`InitError::NotFloat`] for a parameter that is not a float tensor, the errors of [`values`], and
/// [`InitError::Apply`] when the module does not take every tensor.
pub fn fill<M: Module>(mut model: M, seed: u64, scheme: &dyn Fn(&str) -> Scheme) -> Result<M, NnError> {
  let weights = initial(seed, &shapes(&model)?, scheme)?;
  let count = weights.len();
  let snapshots = weights
    .into_iter()
    .map(|weight| {
      let id = path_hash(&weight.path);

      bridge::from_data(TensorData::new(weight.values, weight.shape), weight.path, Some(id))
    })
    .collect();
  let result = model.apply(snapshots, None, None, false);

  if !result.errors.is_empty()
    || !result.missing.is_empty()
    || !result.unused.is_empty()
    || result.applied.len() != count
  {
    let missing: Vec<&str> = result.missing.iter().map(|(path, _)| path.as_str()).collect();
    let errors: Vec<String> = result.errors.iter().map(ToString::to_string).collect();

    return Err(
      InitError::Apply(format!(
        "{} of {count} applied; missing: [{}]; unused: [{}]; errors: [{}]",
        result.applied.len(),
        missing.join(", "),
        result.unused.join(", "),
        errors.join("; ")
      ))
      .into(),
    );
  }

  Ok(model)
}
