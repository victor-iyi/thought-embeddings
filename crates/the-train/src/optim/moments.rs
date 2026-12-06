//! [`Moments`]: Burn's `AdamW` applied parameter by parameter, its state kept where the run can see it.
//!
//! This is what Burn's `ModuleOptimizer` does for one optimiser and no clipping: the same per-parameter step, the
//! same state moved to the gradient's device before it, and the same record layout (tensors `<id>.<field>` carrying
//! the parameter id, a `<id>.__rank` scalar, the parameter's path as metadata under its id), so either reads the
//! other's record. It is not `ModuleOptimizer` itself because that one rebuilds a record's state on the process's
//! default device, which a stray `BURN_DEVICE` turns into a panic and which this workspace never uses, and because it
//! keeps its state where nobody can check which device holds it.

use std::collections::{BTreeMap, BTreeSet};

use burn::module::{Module, ModuleMapper, Param};
use burn::optim::{AdamW, AdamWState, DynOptimizer, DynState, GradientsParams, StateSink, StateSource, join_path};
use burn::store::burn_pack::{Reader, Scalar, Tensor as PackTensor, Writer};
use burn::tensor::{Bytes, Device, Tensor, TensorData};
use the_nn::weights::{OneRead, ReadBack};

use super::OptimError;

/// The scalar under which a parameter's state records its rank, as Burn's own record names it.
const RANK_KEY: &str = "__rank";

/// State tensors `AdamW` keeps per parameter: the first and second moments.
pub const STATE_TENSORS: usize = 2;

/// One parameter's optimiser state and its path.
#[derive(Clone)]
struct Slot {
  /// The state, its rank inside.
  state: DynState,
  /// The parameter's module path, kept in the record.
  path: String,
}

/// `AdamW`'s per-parameter state, keyed by parameter id in rising order.
#[derive(Clone)]
pub(super) struct Moments {
  /// The optimiser.
  optimizer: AdamW,
  /// Each parameter's state.
  slots: BTreeMap<u64, Slot>,
}

impl Moments {
  /// No state yet.
  pub(super) const fn new(optimizer: AdamW) -> Self {
    Self {
      optimizer,
      slots: BTreeMap::new(),
    }
  }

  /// Parameters holding a state.
  pub(super) fn len(&self) -> usize {
    self.slots.len()
  }

  /// One `AdamW` step at rate `lr` of every parameter of `module` with a gradient in `grads`; the others are left.
  pub(super) fn step<M: Module>(&mut self, lr: f64, module: M, grads: &mut GradientsParams) -> M {
    module.map(&mut StepMapper {
      moments: self,
      grads,
      lr,
      path: Vec::new(),
    })
  }

  /// The state as burnpack bytes in Burn's optimiser record layout. Reads every state tensor back to the host.
  pub(super) fn record(&self) -> Result<Vec<u8>, OptimError> {
    let mut tensors = Vec::new();
    let mut writer_scalars: BTreeMap<String, Scalar> = BTreeMap::new();
    let mut paths: Vec<(String, String)> = Vec::with_capacity(self.slots.len());

    for (id, slot) in &self.slots {
      let prefix = id.to_string();
      let mut sink = StateSink::default();

      self.optimizer.state_flatten(&prefix, &slot.state, &mut sink);
      writer_scalars.insert(join_path(&prefix, RANK_KEY), Scalar::from(slot.state.rank()));

      for (name, data) in sink.tensors {
        let (bytes, shape, dtype) = data.into_parts();

        tensors.push(PackTensor::new(name, dtype, shape, Some(*id), bytes));
      }

      writer_scalars.extend(sink.scalars);
      paths.push((prefix, slot.path.clone()));
    }

    let mut writer = Writer::new(tensors);

    for (key, value) in &writer_scalars {
      writer = writer.with_scalar(key, *value);
    }

    for (key, path) in &paths {
      writer = writer.with_metadata(key, path);
    }

    let bytes = writer
      .into_bytes()
      .map_err(|error| OptimError::Record(error.to_string()))?;

    Ok(bytes.to_vec())
  }

  /// The state of the record `bytes`, every tensor made on `device`, replacing what is held. Returns the record's
  /// tensor count.
  pub(super) fn restore(&mut self, bytes: &[u8], device: &Device) -> Result<usize, OptimError> {
    let record = |error: &dyn std::fmt::Display| OptimError::Record(error.to_string());
    let reader = Reader::from_bytes(Bytes::from_bytes_vec(bytes.to_vec())).map_err(|error| record(&error))?;
    let scalars = reader.scalars().clone();
    let paths = reader.metadata().clone();
    let tensors = reader.into_tensors().map_err(|error| record(&error))?;
    let count = tensors.len();

    let suffix = format!(".{RANK_KEY}");
    let mut ranks: BTreeMap<u64, usize> = BTreeMap::new();

    for (name, value) in &scalars {
      if let Some(id) = name.strip_suffix(&suffix) {
        let id = id
          .parse::<u64>()
          .map_err(|_| record(&format!("`{name}` names no parameter id")))?;
        let rank = usize::try_from(*value).map_err(|_| record(&format!("`{name}` is not a rank")))?;

        ranks.insert(id, rank);
      }
    }

    let mut source = StateSource::new(scalars);

    for tensor in tensors {
      let (name, dtype, shape, id, data) = tensor.into_parts().map_err(|error| record(&error))?;
      let id = id.ok_or_else(|| record(&format!("`{name}` carries no parameter id")))?;

      ranks.entry(id).or_insert(shape.len());
      source.insert_tensor(name, TensorData::from_bytes(data, shape, dtype));
    }

    let mut slots = BTreeMap::new();

    for (id, rank) in ranks {
      let prefix = id.to_string();
      let state = self
        .optimizer
        .state_unflatten(rank, &prefix, &mut source, device)
        .ok_or_else(|| record(&format!("parameter {id}'s state is incomplete")))?;
      let path = paths.get(&prefix).cloned().unwrap_or_default();

      slots.insert(id, Slot { state, path });
    }

    self.slots = slots;

    Ok(count)
  }

  /// The device of every state tensor, in parameter order.
  ///
  /// # Errors
  ///
  /// [`OptimError::Record`] for a state of a rank no parameter here has (above 4).
  pub(super) fn devices(&self) -> Result<Vec<Device>, OptimError> {
    let mut devices = Vec::with_capacity(self.slots.len() * STATE_TENSORS);

    for (id, slot) in &self.slots {
      match slot.state.rank() {
        1 => push_devices::<1>(&slot.state, &mut devices),
        2 => push_devices::<2>(&slot.state, &mut devices),
        3 => push_devices::<3>(&slot.state, &mut devices),
        4 => push_devices::<4>(&slot.state, &mut devices),
        rank => {
          return Err(OptimError::Record(format!("parameter {id} has a state of rank {rank}")));
        }
      }
    }

    Ok(devices)
  }
}

/// One parameter's moments registered in a [`OneRead`]: its id, rank, step count, path and the indices of its
/// tensors, each with the leaf name its record gives it.
#[derive(Clone, Debug)]
pub(super) struct Registered {
  /// The parameter id.
  id: u64,
  /// The state's rank.
  rank: usize,
  /// Updates the moments aggregate.
  time: usize,
  /// The parameter's module path.
  path: String,
  /// Each moment: its leaf name and its index in the read.
  tensors: Vec<(&'static str, usize)>,
}

impl Moments {
  /// Registers every state tensor in `read`, in rising parameter order, as [`record`](Self::record) writes them.
  ///
  /// # Errors
  ///
  /// [`OptimError::Record`] for a state of a rank no parameter here has (above 4).
  pub(super) fn register(&self, read: &mut OneRead) -> Result<Vec<Registered>, OptimError> {
    let mut registered = Vec::with_capacity(self.slots.len());

    for (id, slot) in &self.slots {
      let rank = slot.state.rank();
      let (time, tensors) = match rank {
        1 => register_moments::<1>(&slot.state, read),
        2 => register_moments::<2>(&slot.state, read),
        3 => register_moments::<3>(&slot.state, read),
        4 => register_moments::<4>(&slot.state, read),
        rank => return Err(OptimError::Record(format!("parameter {id} has a state of rank {rank}"))),
      };

      registered.push(Registered {
        id: *id,
        rank,
        time,
        path: slot.path.clone(),
        tensors,
      });
    }

    Ok(registered)
  }
}

/// The record [`Moments::record`] writes, from the moments `registered` and the host data `back` read for them.
///
/// # Errors
///
/// [`OptimError::Record`] when a registered tensor was not read back or the record cannot be written.
pub(super) fn record_from(registered: &[Registered], back: &ReadBack) -> Result<Vec<u8>, OptimError> {
  let mut tensors = Vec::new();
  let mut writer_scalars: BTreeMap<String, Scalar> = BTreeMap::new();

  // `AdamW`'s state flattens as `<id>.momentum.time` (a scalar), then each moment as `<id>.momentum.<leaf>`.
  for moments in registered {
    let prefix = moments.id.to_string();
    let momentum = join_path(&prefix, MOMENTUM);

    writer_scalars.insert(join_path(&momentum, TIME), Scalar::from(moments.time));
    writer_scalars.insert(join_path(&prefix, RANK_KEY), Scalar::from(moments.rank));

    for &(leaf, index) in &moments.tensors {
      let data = back
        .tensor(index)
        .ok_or_else(|| OptimError::Record(format!("parameter {}'s `{leaf}` was not read back", moments.id)))?;
      let (bytes, shape, dtype) = data.clone().into_parts();

      tensors.push(PackTensor::new(
        join_path(&momentum, leaf),
        dtype,
        shape,
        Some(moments.id),
        bytes,
      ));
    }
  }

  let mut writer = Writer::new(tensors);

  for (key, value) in &writer_scalars {
    writer = writer.with_scalar(key, *value);
  }

  for moments in registered {
    writer = writer.with_metadata(&moments.id.to_string(), &moments.path);
  }

  let bytes = writer
    .into_bytes()
    .map_err(|error| OptimError::Record(error.to_string()))?;

  Ok(bytes.to_vec())
}

/// The field of `AdamW`'s state that holds its moments.
const MOMENTUM: &str = "momentum";

/// The scalar of the moments that counts the updates they aggregate.
const TIME: &str = "time";

/// Registers the moments of an `AdamW` state of rank `D` in `read`: their step count and each moment's leaf and index.
fn register_moments<const D: usize>(state: &DynState, read: &mut OneRead) -> (usize, Vec<(&'static str, usize)>) {
  let momentum = &state.downcast_ref::<AdamWState<D>>().momentum;
  let mut tensors = vec![
    ("moment_1", read.tensor(momentum.moment_1.clone())),
    ("moment_2", read.tensor(momentum.moment_2.clone())),
  ];

  if let Some(max) = &momentum.max_moment_2 {
    tensors.push(("max_moment_2", read.tensor(max.clone())));
  }

  (momentum.time, tensors)
}

/// The optimiser record `bytes` narrowed to the parameters whose id `keep` holds: their tensors, their scalars and
/// their paths, in the same layout.
///
/// # Errors
///
/// [`OptimError::Record`] when the record does not read or cannot be written again.
pub(crate) fn record_for(bytes: &[u8], keep: &BTreeSet<u64>) -> Result<Vec<u8>, OptimError> {
  let record = |error: &dyn std::fmt::Display| OptimError::Record(error.to_string());
  let reader = Reader::from_bytes(Bytes::from_bytes_vec(bytes.to_vec())).map_err(|error| record(&error))?;
  let scalars = reader.scalars().clone();
  let metadata = reader.metadata().clone();
  let kept = |key: &str| {
    key
      .split('.')
      .next()
      .and_then(|id| id.parse::<u64>().ok())
      .is_none_or(|id| keep.contains(&id))
  };

  let mut tensors = Vec::new();

  for tensor in reader.into_tensors().map_err(|error| record(&error))? {
    let (name, dtype, shape, id, data) = tensor.into_parts().map_err(|error| record(&error))?;

    if id.is_some_and(|id| keep.contains(&id)) {
      tensors.push(PackTensor::new(name, dtype, shape, id, data));
    }
  }

  let mut writer = Writer::new(tensors);

  for (key, value) in scalars.iter().filter(|(key, _)| kept(key)) {
    writer = writer.with_scalar(key, *value);
  }

  for (key, value) in metadata.iter().filter(|(key, _)| kept(key)) {
    writer = writer.with_metadata(key, value);
  }

  let bytes = writer.into_bytes().map_err(|error| record(&error))?;

  Ok(bytes.to_vec())
}

/// Appends the devices of the moments in an `AdamW` state of rank `D`.
fn push_devices<const D: usize>(state: &DynState, devices: &mut Vec<Device>) {
  let momentum = &state.downcast_ref::<AdamWState<D>>().momentum;

  devices.push(momentum.moment_1.device());
  devices.push(momentum.moment_2.device());
  devices.extend(momentum.max_moment_2.as_ref().map(Tensor::device));
}

/// Steps each parameter of a module, as Burn's module optimiser maps it.
struct StepMapper<'a> {
  /// The optimiser and its state.
  moments: &'a mut Moments,
  /// The gradients, taken one by one.
  grads: &'a mut GradientsParams,
  /// The learning rate.
  lr: f64,
  /// The module path so far.
  path: Vec<String>,
}

impl ModuleMapper for StepMapper<'_> {
  fn enter_module(&mut self, name: &str, _container_type: &str) {
    self.path.push(name.to_owned());
  }

  fn exit_module(&mut self, _name: &str, _container_type: &str) {
    self.path.pop();
  }

  fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
    let (id, tensor, mapper) = param.consume();

    let Some(grad) = self.grads.remove::<D>(id) else {
      return Param::from_mapped_value(id, tensor, mapper);
    };

    // What the parameter carries through autodiff, put back on the updated value: retained gradients and the
    // checkpointing strategy. Distributed training is not used here.
    let require_grad = tensor.is_require_grad();
    let checkpointing = tensor.gradient_checkpointing_strategy();

    let device = grad.device();
    let tensor = if tensor.device() == device {
      tensor
    } else {
      tensor.to_device(&device)
    };

    let optimizer = &self.moments.optimizer;
    let previous = self
      .moments
      .slots
      .remove(&id.val())
      .map(|slot| optimizer.to_device_dyn(slot.state, &device));
    let (updated, state) = optimizer.step_dyn(D, self.lr, tensor.inner().into_bridge(), grad.into_bridge(), previous);

    if let Some(state) = state {
      self.moments.slots.insert(
        id.val(),
        Slot {
          state,
          path: self.path.join("."),
        },
      );
    }

    let mut updated = Tensor::from_inner(Tensor::<D>::from_bridge(updated));

    if let Some(strategy) = checkpointing {
      updated = updated.with_gradient_checkpointing_strategy(strategy);
    }

    if require_grad {
      updated = updated.require_grad();
    }

    Param::from_mapped_value(id, updated, mapper)
  }
}
