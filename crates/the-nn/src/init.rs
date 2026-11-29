//! Initial weights made on the host, the same bytes in every process and on every machine, and parameter ids derived
//! from each parameter's path.
//!
//! Every value is a uniform draw from the counter-based [`draw`], scaled with `sqrt` alone: no logarithm, cosine or
//! exponential is called, so the bytes do not depend on a machine's maths library. Burn's generator is never used.
//! A parameter's id is a function of its path, so a weight file's bytes are a function of the weights, and an
//! optimiser state keyed by id follows the weights through any container.

use burn::module::{Module, ParamId};
use burn::store::{ModuleSnapshot, bridge};
use burn::tensor::{DType, TensorData};
use the_compute::Compute;
use the_compute::counter::{draw, stream};
use the_formats::{Dtype, TensorView, digest};
use the_store::Key;

use crate::config::{ModelConfig, ParamShape};
use crate::encoder::Encoder;
use crate::error::NnError;
use crate::harmonics::MontageBasis;
use crate::model::Model;
use crate::weights::named;
use crate::windowed::WindowedEncoder;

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

/// A model of `config` to load a record into: built on `compute`'s training device with its paths' ids, and no
/// initial value drawn or uploaded.
///
/// For loading a record only: every parameter keeps Burn's zeros or ones until the record replaces it, so a model
/// trained from scratch is [`Model::build`], whose initial weights the run's results depend on. The windowed model's
/// harmonics come from `montage`, as [`Model::build`] sets them.
///
/// # Errors
///
/// The errors of [`ModelConfig::validate`], [`Encoder::new`] and [`WindowedEncoder::new`].
///
/// # Examples
///
/// ```
/// use std::collections::BTreeMap;
///
/// use burn::module::{Module, ModuleVisitor, Param};
/// use burn::tensor::{Bool, Int, Tensor, TensorData};
/// use the_compute::{Compute, DeviceSpec, Settings};
/// use the_nn::batch::{FitOp, FitScale, FitTables};
/// use the_nn::config::{EncoderConfig, HeadConfig, ModelConfig, StackConfig, WindowedConfig};
/// use the_nn::dropout::{DropCx, Group, MaskSource, Mode};
/// use the_nn::harmonics::MontageBasis;
/// use the_nn::init::skeleton;
/// use the_nn::model::Model;
/// use the_nn::weights::{from_bpk, named, tensors, to_bpk};
/// use the_nn::windowed::WindowedBatch;
///
/// # /// Each float parameter by path: its id, whether it trains, its device and whether that is the autodiff twin.
/// # #[derive(Default)]
/// # struct Params(Vec<String>, BTreeMap<String, (u64, bool, String, bool)>);
/// #
/// # impl ModuleVisitor for Params {
/// #   fn enter_module(&mut self, name: &str, _: &str) {
/// #     self.0.push(name.to_owned());
/// #   }
/// #
/// #   fn exit_module(&mut self, _: &str, _: &str) {
/// #     self.0.pop();
/// #   }
/// #
/// #   fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
/// #     let device = param.device();
/// #     let seen = (param.id.val(), param.is_require_grad(), format!("{device:?}"), device.is_autodiff());
/// #
/// #     self.1.insert(self.0.join("."), seen);
/// #   }
/// # }
/// #
/// # fn params(model: &Model) -> BTreeMap<String, (u64, bool, String, bool)> {
/// #   let mut params = Params::default();
/// #   model.visit(&mut params);
/// #
/// #   params.1
/// # }
/// #
/// # fn values(model: &Model) -> Result<Vec<(String, Option<u64>, Vec<u8>)>, Box<dyn std::error::Error>> {
/// #   Ok(tensors(model)?.into_iter().map(|t| (t.path, t.param_id, t.bytes.to_vec())).collect())
/// # }
/// #
/// # /// The bits of one evaluating forward over a small batch of two readings of three slots.
/// # fn bits(model: &Model, compute: &Compute) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
/// #   let device = compute.device();
/// #   let ints = |values: Vec<i32>| Tensor::<1, Int>::from_data(TensorData::new(values.clone(), [values.len()]), device);
/// #   let flags = |values: Vec<bool>, shape: [usize; 2]| Tensor::<2, Bool>::from_data(TensorData::new(values, shape), device);
/// #   let floats = |count: usize| -> Vec<f32> { (0..count).map(|at| ((at * 37) % 101) as f32 / 50.0 - 1.0).collect() };
/// #   let slots = flags(vec![true, true, false, true, true, true], [2, 3]);
/// #   let fit = identity(6, compute)?;
/// #   let out = match model.valid() {
/// #     Model::Encoder(encoder) => {
/// #       let (windows, samples) = (5, encoder.stem.rows_for(3));
/// #       let x = Tensor::<3>::from_data(TensorData::new(floats(windows * samples * 6), [windows, samples, 6]), device);
/// #       let valid = flags(vec![true; windows * samples], [windows, samples]);
/// #       let gain = Tensor::<1>::ones([windows], device);
/// #       let (keys, readings) = (ints((0..5).collect()), ints(vec![0, 1]));
/// #       let source = MaskSource::Device;
/// #       let cx = |keys| DropCx { mode: Mode::Evaluate, seed: 3, update: 0, keys, source: &source, group: Group::Readings };
/// #       let words = encoder.windows(x, valid, gain, &encoder.filters(burn::tensor::FloatDType::F32), &cx(&keys));
/// #
/// #       encoder.sentences(encoder.table(vec![words]), &ints(vec![0, 1, 5, 2, 3, 4]), &slots, 2, 3, &cx(&readings))
/// #     }
/// #     Model::Windowed(windowed) => {
/// #       let batch = WindowedBatch {
/// #         samples: Tensor::from_data(TensorData::new(floats(6 * 21 * 6), [6, 21, 6]), device),
/// #         valid: Tensor::<2, Bool>::from_data(TensorData::new(vec![true; 6 * 21], [6, 21]), device),
/// #         class: ints(vec![0; 6]),
/// #         window_keys: ints((0..6).collect()),
/// #         slots: slots.clone(),
/// #         fixated: slots,
/// #         keys: ints(vec![0, 1]),
/// #         rows: 2,
/// #         words: 3,
/// #         update: 0,
/// #         seed: 3,
/// #         masks: MaskSource::Device,
/// #       };
/// #
/// #       windowed.encode(&batch, &fit, Mode::Evaluate)
/// #     }
/// #   };
/// #
/// #   Ok(out.into_data().try_to_vec::<f32>()?.into_iter().map(f32::to_bits).collect())
/// # }
/// #
/// # fn identity(channels: usize, compute: &Compute) -> Result<FitOp, Box<dyn std::error::Error>> {
/// #   let tables = FitTables {
/// #     shift: vec![0.0; channels],
/// #     scale: FitScale::Diagonal(vec![1.0; channels]),
/// #     good: vec![1; channels],
/// #     class_group: vec![0],
/// #     class_recording: vec![0],
/// #     channels,
/// #   };
/// #
/// #   Ok(FitOp::new(&tables, compute)?)
/// # }
/// #
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let tuning = tempfile::tempdir()?;
/// let compute = Compute::resolve(Some(DeviceSpec::FLEX), &Settings::in_dir(tuning.path()))?;
/// let names: Vec<String> = (0..6).map(|channel| format!("E{channel}")).collect();
/// let xyz: Vec<[f64; 3]> = (0..6_u32)
///   .map(|channel| {
///     let angle = f64::from(channel);
///     [9.0 * angle.cos(), 9.0 * angle.sin(), 3.0 + angle / 2.0]
///   })
///   .collect();
/// let montage = MontageBasis::from_positions(&names, &xyz, 2)?;
/// let stack = |stack: StackConfig| StackConfig { width: 8, heads: 2, layers: 1, ..stack };
/// let encoder = ModelConfig::Encoder(EncoderConfig {
///   degree: 2,
///   filters: 4,
///   temporal: stack(StackConfig::temporal()),
///   words: stack(StackConfig::words()),
///   head: HeadConfig::Plain { hidden: 6 },
///   ..EncoderConfig::default()
/// });
/// let windowed = ModelConfig::Windowed(WindowedConfig {
///   channels: 6,
///   window: 21,
///   degree: 2,
///   mixer_heads: 4,
///   filters: 8,
///   kernel: 5,
///   conformer_heads: 4,
///   conformer_layers: 1,
///   words: StackConfig { width: 8, heads: 2, layers: 1, kernel: None, stride: None },
///   head: HeadConfig::Plain { hidden: 6 },
///   dropout: 0.1,
/// });
///
/// for config in [encoder, windowed] {
///   let trained = named(Model::build(&config, &montage, 500.0, 12, 7, &compute)?, &compute);
///   let bytes = to_bpk(&trained)?;
///
///   let (filled, _) = from_bpk(Model::build(&config, &montage, 500.0, 12, 99, &compute)?, &bytes, &compute)?;
///   let (loaded, _) = from_bpk(skeleton(&config, &montage, 500.0, 12, &compute)?, &bytes, &compute)?;
///
///   assert_eq!(params(&loaded), params(&filled), "ids, training and devices by path");
///   assert_eq!(values(&loaded)?, values(&filled)?, "paths, ids and value bytes");
///   assert_eq!(to_bpk(&loaded)?, to_bpk(&filled)?);
///
///   assert_eq!(bits(&loaded, &compute)?, bits(&filled, &compute)?, "one forward's bits");
///
///   if let Model::Windowed(model) = &loaded {
///     assert!(!model.harmonics().is_require_grad(), "the harmonics stay constant");
///   }
/// }
/// # Ok(())
/// # }
/// ```
pub fn skeleton(
  config: &ModelConfig,
  montage: &MontageBasis,
  rate_hz: f64,
  text_dim: usize,
  compute: &Compute,
) -> Result<Model, NnError> {
  config.validate()?;

  let training = compute.training();
  let model = match config {
    ModelConfig::Encoder(config) => Model::Encoder(Encoder::new(config, montage, rate_hz, text_dim, &training)?),
    ModelConfig::Windowed(config) => Model::Windowed(WindowedEncoder::new(config, montage, text_dim, &training)?),
  };

  Ok(named(model, compute))
}
