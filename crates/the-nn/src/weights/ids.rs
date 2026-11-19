//! Parameter ids that are a function of the path: what a module carries after any load, and what every `.bpk` it
//! writes holds.

use burn::module::{Module, ModuleMapper, Param, ParamId};
use burn::tensor::{Bool, Int, Tensor};

use crate::init::param_id;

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
