//! [`skeleton`]: a model to load a record into, built with its paths' ids and no initial value drawn.

use the_compute::Compute;

use crate::config::ModelConfig;
use crate::encoder::Encoder;
use crate::error::NnError;
use crate::harmonics::MontageBasis;
use crate::model::Model;
use crate::weights::named;
use crate::windowed::WindowedEncoder;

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
/// #     clamp: None,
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
///   brain: None,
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
