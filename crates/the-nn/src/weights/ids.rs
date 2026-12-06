//! Parameter ids that are a function of the path: what a module carries after any load, and what every `.bpk` it
//! writes holds.

use burn::module::{Module, ModuleMapper, Param, ParamId};
use burn::tensor::{Bool, Int, Tensor};
use the_compute::Compute;

use super::read::place;
use crate::init::param_id;

/// `model` with each parameter's id its path's and on `compute`'s device: what [`from_bpk`](super::from_bpk) ends
/// with, with no tensor read back and none uploaded.
///
/// Name the [`Model`](crate::model::Model), not the encoder inside it: the model's paths begin with its variant, which
/// [`init::fill`](crate::init::fill) on the encoder alone does not see.
///
/// # Examples
///
/// ```
/// use std::collections::BTreeMap;
///
/// use burn::module::{Module, ModuleVisitor, Param};
/// use burn::tensor::Tensor;
/// use the_compute::{Compute, DeviceSpec, Settings};
/// use the_nn::config::{EncoderConfig, HeadConfig, ModelConfig, StackConfig, WindowedConfig};
/// use the_nn::harmonics::MontageBasis;
/// use the_nn::model::Model;
/// use the_nn::weights::{from_bpk, named, tensors, to_bpk};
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
///   let built = Model::build(&config, &montage, 500.0, 12, 7, &compute)?;
///   let renamed = named(built.clone(), &compute);
///   let (loaded, _) = from_bpk(built.clone(), &to_bpk(&built)?, &compute)?;
///
///   assert_eq!(params(&renamed), params(&loaded), "ids, training and devices by path");
///   assert_eq!(values(&renamed)?, values(&loaded)?, "paths, ids and value bytes");
///   assert_eq!(to_bpk(&renamed)?, to_bpk(&loaded)?);
/// }
/// # Ok(())
/// # }
/// ```
#[must_use]
pub fn named<M: Module>(model: M, compute: &Compute) -> M {
  place(path_ids(model), compute)
}

/// `model` with each parameter's id set to [`param_id`] of its path; values and devices are left alone.
///
/// Burn gives a fresh module random ids; a safetensors or `.pt` load keeps them, since those files store none, and a
/// `.bpk` Burn wrote elsewhere brings its own random ones. Without this pass two loads of one file would write
/// different `.bpk` bytes and key their optimiser records differently.
pub(super) fn path_ids<M: Module>(model: M) -> M {
  model.map(&mut PathIds::default())
}

/// The mapper behind [`path_ids`]: it tracks the path as Burn's collector and applier build it.
#[derive(Debug, Default)]
struct PathIds {
  /// The names entered so far, enum variants included, as `collect` names a tensor without its adapter.
  path: Vec<String>,
}

impl PathIds {
  /// The id of the parameter at the current path.
  fn id(&self) -> ParamId {
    param_id(&self.path.join("."))
  }
}

impl ModuleMapper for PathIds {
  fn enter_module(&mut self, name: &str, _container_type: &str) {
    self.path.push(name.to_owned());
  }

  fn exit_module(&mut self, _name: &str, _container_type: &str) {
    self.path.pop();
  }

  fn map_float<const D: usize>(&mut self, mut param: Param<Tensor<D>>) -> Param<Tensor<D>> {
    param.id = self.id();

    param
  }

  fn map_int<const D: usize>(&mut self, mut param: Param<Tensor<D, Int>>) -> Param<Tensor<D, Int>> {
    param.id = self.id();

    param
  }

  fn map_bool<const D: usize>(&mut self, mut param: Param<Tensor<D, Bool>>) -> Param<Tensor<D, Bool>> {
    param.id = self.id();

    param
  }
}
