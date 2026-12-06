//! Burn's native burnpack in memory: a module's tensors with their parameter ids.

use std::collections::BTreeMap;

use burn::module::Module;
use burn::store::{BurnpackStore, ModuleSnapshot};
use burn::tensor::Bytes;
use the_compute::Compute;
use the_store::Key;

use super::ids::path_ids;
use super::read::{finish, place};
use super::{Format, LoadReport, WeightsError};
use crate::error::NnError;

/// The container's name in errors.
const FORMAT: Format = Format::Bpk;

/// The module as `.bpk` bytes, each parameter keyed by [`init::param_id`](crate::init::param_id) of its path.
///
/// The ids written are the paths' whatever ids the module carries, so the bytes are a function of the weights: two
/// calls, two modules or two processes with the same weights give the same bytes. This is what a train state stores.
///
/// # Errors
///
/// [`WeightsError::Store`] when Burn's writer fails, for one when a tensor cannot be read back from its device.
pub fn to_bpk<M: Module>(model: &M) -> Result<Vec<u8>, NnError> {
  // The one copy of Burn's buffer: this function returns a plain `Vec`.
  Ok(bytes(model, &BTreeMap::new())?.to_vec())
}

/// The module as [`to_bpk`] bytes and its weights [`digest`](super::digest), from one read of its tensors.
///
/// # Errors
///
/// The errors of [`to_bpk`], and [`FormatsError`](the_formats::error::FormatsError) for a tensor of a type no
/// container holds.
pub fn to_bpk_with_digest<M: Module>(model: &M) -> Result<(Vec<u8>, Key), NnError> {
  let bytes = to_bpk(model)?;
  let (digest, _) = digest_of(&bytes)?;

  Ok((bytes, digest))
}

/// The weights digest of `.bpk` bytes and their tensor count, read from the bytes rather than the device.
pub(super) fn digest_of(bytes: &[u8]) -> Result<(Key, usize), NnError> {
  let header = the_formats::bpk::header(bytes)?;
  let views = header.views(bytes)?;

  Ok((the_formats::digest::tensors(views), header.tensors.len()))
}

/// Loads `.bpk` bytes into `model`, on `compute`'s device, with each parameter id the
/// [`init::param_id`](crate::init::param_id) of its path.
///
/// Every tensor of the module must be in the bytes. Bytes this module wrote already carry those ids; bytes Burn wrote
/// elsewhere carry random ones, which are replaced, so an optimiser record keyed by the loaded module is keyed by its
/// paths.
///
/// # Errors
///
/// [`WeightsError::Missing`] when the bytes lack a tensor of the module, [`WeightsError::Apply`] for one whose shape
/// or type does not fit, and [`WeightsError::Store`] when the bytes are not burnpack.
pub fn from_bpk<M: Module>(mut model: M, bytes: &[u8], compute: &Compute) -> Result<(M, LoadReport), NnError> {
  // Burn's store owns its buffer; a borrowed slice is copied into one once.
  let mut store = BurnpackStore::from_bytes(Some(Bytes::from_bytes_vec(bytes.to_vec())))
    .allow_partial(true)
    .validate(false);
  let result = model.load_from(&mut store).map_err(store_error)?;
  let report = finish(result, std::path::Path::new("<bytes>"), false, false)?;

  Ok((place(path_ids(model), compute), report))
}

/// The module as `.bpk` bytes with Burn's own metadata and `metadata`, in Burn's own buffer.
pub(super) fn bytes<M: Module>(model: &M, metadata: &BTreeMap<String, String>) -> Result<Bytes, NnError> {
  let mut store = BurnpackStore::from_bytes(None);
  for (key, value) in metadata {
    store = store.metadata(key.as_str(), value.as_str());
  }

  // A clone shares the module's tensors; only its ids change.
  path_ids(model.clone()).save_into(&mut store).map_err(store_error)?;

  // Handed back as Burn's buffer: a save writes and digests it in place; only `to_bpk`, which returns a `Vec`, copies.
  store.get_bytes().map_err(store_error)
}

/// The file beside a `.bpk` export that holds its optimiser's record: `<stem>.optim.bpk`.
pub(super) fn optimizer_name(name: &str) -> String {
  let stem = name.strip_suffix(".bpk").unwrap_or(name);

  format!("{stem}.optim.bpk")
}

/// A burnpack store's error as this module's.
pub(super) fn store_error(error: impl std::fmt::Display) -> NnError {
  WeightsError::Store {
    format: FORMAT,
    reason: error.to_string(),
  }
  .into()
}
