//! [`OneRead`]: whole modules and loose tensors read back from the device in one transaction, then written as the
//! `.bpk` bytes [`to_bpk`](super::to_bpk) would write, from the host copy.

use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::store::burn_pack::{Tensor as PackTensor, Writer};
use burn::store::{BurnpackStore, IdentityAdapter, ModuleSnapshot};
use burn::tensor::{Bool, DType, Int, Shape, Tensor, TensorData, Transaction};
use the_store::Key;
use the_store::wait::park_on;

use super::WeightsError;
use super::bpk::{digest_of, store_error};
use super::ids::path_ids;
use crate::error::NnError;

/// One read of many tensors: every tensor of each module registered, and loose tensors beside them, read back from
/// the device in one transaction by [`execute`](Self::execute).
pub struct OneRead {
  /// The transaction, every tensor registered in order.
  transaction: Transaction,
  /// The tensors registered so far.
  registered: usize,
  /// Each module registered: its tensors' names, types, shapes and ids, in [`to_bpk`](super::to_bpk)'s order, and
  /// the index of its first tensor in the read.
  modules: Vec<Layout>,
}

/// A module registered in a [`OneRead`]: which of its slots the [`ReadBack`] holds it in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModuleSlot(usize);

/// What a [`OneRead`] read: every tensor's host data, in registration order.
pub struct ReadBack {
  /// The data, in registration order.
  data: Vec<TensorData>,
  /// The modules registered.
  modules: Vec<Layout>,
}

/// A module's tensors as a burnpack names them, and where they start in the read.
#[derive(Clone, Debug)]
struct Layout {
  /// The index of the module's first tensor in the read.
  first: usize,
  /// Each tensor's name, type, shape and parameter id, in the writer's order.
  tensors: Vec<(String, DType, Shape, Option<u64>)>,
}

impl Default for OneRead {
  fn default() -> Self {
    Self::new()
  }
}

impl std::fmt::Debug for OneRead {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("OneRead")
      .field("registered", &self.registered)
      .field("modules", &self.modules.len())
      .finish_non_exhaustive()
  }
}

impl std::fmt::Debug for ReadBack {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("ReadBack")
      .field("tensors", &self.data.len())
      .field("modules", &self.modules.len())
      .finish()
  }
}

impl OneRead {
  /// Nothing registered yet.
  #[must_use]
  pub fn new() -> Self {
    Self {
      transaction: Transaction::default(),
      registered: 0,
      modules: Vec::new(),
    }
  }

  /// Registers every tensor of `module`, in the order [`to_bpk`](super::to_bpk) writes them, under the ids it
  /// writes; nothing is read yet.
  pub fn module<M: Module>(&mut self, module: &M) -> ModuleSlot {
    let named = path_ids(module.clone());
    let tensors = named
      .collect(None, Some(Box::new(IdentityAdapter)), false)
      .into_iter()
      .map(|tensor| (tensor.name, tensor.dtype, tensor.shape, tensor.param_id))
      .collect();

    let mut register = Register {
      transaction: Some(std::mem::take(&mut self.transaction)),
      count: 0,
    };
    named.visit(&mut register);

    let first = self.registered;
    self.transaction = register.transaction.take().unwrap_or_default();
    self.registered += register.count;
    self.modules.push(Layout { first, tensors });

    ModuleSlot(self.modules.len() - 1)
  }

  /// Registers one more tensor (an optimiser moment, say); returns its index in [`ReadBack::tensor`].
  pub fn tensor<const D: usize>(&mut self, tensor: Tensor<D>) -> usize {
    let transaction = std::mem::take(&mut self.transaction);

    self.transaction = transaction.register(tensor.inner());
    self.registered += 1;

    self.registered - 1
  }

  /// The one device read: every registered tensor back on the host, in registration order.
  ///
  /// # Errors
  ///
  /// [`WeightsError::Tensor`] when the device read fails, and [`WeightsError::Store`] when it hands back another
  /// count of tensors than were registered, or a module's tensors that do not fit what it registered.
  pub fn execute(self) -> Result<ReadBack, NnError> {
    let data = park_on(self.transaction.execute_async()).map_err(|error| WeightsError::Tensor {
      path: "<one read>".to_owned(),
      reason: error.to_string(),
    })?;

    if data.len() != self.registered {
      return Err(store_error(format!(
        "one read registered {} tensors and read back {}",
        self.registered,
        data.len()
      )));
    }

    for layout in &self.modules {
      for (offset, (name, dtype, shape, _)) in layout.tensors.iter().enumerate() {
        let read = data
          .get(layout.first + offset)
          .ok_or_else(|| store_error(format!("`{name}` was not read back")))?;

        if read.dtype() != *dtype || read.shape() != shape {
          return Err(store_error(format!(
            "`{name}` read back as {:?} {:?}, registered as {dtype:?} {shape:?}",
            read.dtype(),
            read.shape()
          )));
        }
      }
    }

    Ok(ReadBack {
      data,
      modules: self.modules,
    })
  }
}

impl ReadBack {
  /// The module of `slot` as the bytes [`to_bpk`](super::to_bpk) writes for it.
  ///
  /// # Errors
  ///
  /// [`WeightsError::Store`] for a slot this read does not hold, or when Burn's writer fails.
  pub fn to_bpk(&self, slot: ModuleSlot) -> Result<Vec<u8>, NnError> {
    let layout = self
      .modules
      .get(slot.0)
      .ok_or_else(|| store_error(format!("the read holds no module slot {}", slot.0)))?;

    let tensors = layout
      .tensors
      .iter()
      .zip(&self.data[layout.first..])
      .map(|((name, dtype, shape, id), data)| {
        PackTensor::new(name.clone(), *dtype, shape.clone(), *id, data.clone().into_bytes())
      })
      .collect();

    let mut writer = Writer::new(tensors);

    for (key, value) in &BurnpackStore::default_metadata() {
      writer = writer.with_metadata(key, value);
    }

    let bytes = writer.into_bytes().map_err(store_error)?;

    Ok(bytes.to_vec())
  }

  /// The module of `slot` as [`to_bpk_with_digest`](super::to_bpk_with_digest) writes it: the bytes and the weights
  /// digest.
  ///
  /// # Errors
  ///
  /// The errors of [`to_bpk`](Self::to_bpk), and the formats crate's for a tensor of a type no container holds.
  pub fn to_bpk_with_digest(&self, slot: ModuleSlot) -> Result<(Vec<u8>, Key), NnError> {
    let bytes = self.to_bpk(slot)?;
    let (digest, _) = digest_of(&bytes)?;

    Ok((bytes, digest))
  }

  /// The host data of the tensor registered at `index`, a module's tensors included.
  #[must_use]
  pub fn tensor(&self, index: usize) -> Option<&TensorData> {
    self.data.get(index)
  }
}

/// A tensor kind a transaction reads and autodiff can be taken off.
trait Kind: burn::tensor::kind::Transaction + burn::tensor::kind::Autodiff {}

impl<K: burn::tensor::kind::Transaction + burn::tensor::kind::Autodiff> Kind for K {}

/// Registers each parameter of a module in a transaction, in the order Burn's collector visits them.
struct Register {
  /// The transaction; out only while a tensor is registered.
  transaction: Option<Transaction>,
  /// Tensors registered.
  count: usize,
}

impl Register {
  /// Registers `tensor`, without its autodiff association: one transaction reads one backend's tensors.
  fn add<const D: usize, K: Kind>(&mut self, tensor: Tensor<D, K>) {
    let transaction = self.transaction.take().unwrap_or_default();

    self.transaction = Some(transaction.register(tensor.inner()));
    self.count += 1;
  }
}

// The collector saves each parameter's save form (`transform_for_save`), so the same form is read here.
impl ModuleVisitor for Register {
  fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
    self.add(param.transform_for_save().val());
  }

  fn visit_int<const D: usize>(&mut self, param: &Param<Tensor<D, Int>>) {
    self.add(param.transform_for_save().val());
  }

  fn visit_bool<const D: usize>(&mut self, param: &Param<Tensor<D, Bool>>) {
    self.add(param.transform_for_save().val());
  }

  fn visit_float_with_path<const D: usize>(&mut self, _path: &[String], _id: ParamId, tensor: &Tensor<D>) {
    self.add(tensor.clone());
  }

  fn visit_int_with_path<const D: usize>(&mut self, _path: &[String], _id: ParamId, tensor: &Tensor<D, Int>) {
    self.add(tensor.clone());
  }

  fn visit_bool_with_path<const D: usize>(&mut self, _path: &[String], _id: ParamId, tensor: &Tensor<D, Bool>) {
    self.add(tensor.clone());
  }
}

#[cfg(test)]
mod tests;
