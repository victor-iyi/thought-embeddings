//! The optimiser's state by tensor path, so it rides in a container that stores no parameter ids.
//!
//! Burn's optimiser record names each tensor `<param id>.<field>` and each scalar the same way, and maps a parameter
//! id to its group path in its metadata. Written into safetensors, a tensor becomes `optim/<path>/<field>`, and the
//! scalars and group paths go into the metadata entry `the.optim`, keyed by path. Read back, the record is rebuilt for
//! the ids of the module it is loaded into, found by path: ids are a function of the path, and the module's own ids
//! win wherever they came from.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use burn::module::Module;
use burn::store::ModuleSnapshot;
use burn::store::burn_pack::{Reader, Scalar, Tensor as PackTensor, Writer};
use burn::tensor::Bytes;
use serde::{Deserialize, Serialize};
use the_formats::{Contents, Dtype, FormatKind};

use super::host::{self, OwnedTensor};
use super::{CURSOR_KEY, OPTIM_DIGEST_KEY, OPTIM_KEY, OPTIM_PREFIX, WeightsError, bpk};
use crate::error::NnError;
use crate::init::path_hash;

/// The schema of the `the.optim` metadata entry.
const SCHEMA: &str = "the.optim/1";

/// A train state read back from a weight file.
#[derive(Clone, Debug)]
pub struct LoadedState {
  /// The optimiser's record as burnpack bytes, keyed by the ids of the module it was loaded for: what
  /// `ModuleOptimizer::from_bytes` takes.
  pub optimizer: Bytes,
  /// The program's cursor.
  pub cursor: serde_json::Value,
}

/// The `the.optim` entry: every parameter's scalars and group path, by tensor path.
#[derive(Debug, Default, Serialize, Deserialize)]
struct Paths {
  /// Always [`SCHEMA`].
  schema: String,
  /// Each parameter's entry, by its path in the module.
  params: BTreeMap<String, Entry>,
}

/// One parameter's scalars and group path.
#[derive(Debug, Default, Serialize, Deserialize)]
struct Entry {
  /// The path the optimiser routes the parameter's group by, when it recorded one.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  group: Option<String>,
  /// Each scalar field, encoded by [`encode`].
  scalars: BTreeMap<String, String>,
}

/// The train state in `path`, rebuilt for `model`'s ids; `None` when the file carries no state.
///
/// A safetensors file's optimiser tensors are read alone, by their byte ranges. A `.bpk` export's record is read
/// from `<stem>.optim.bpk` beside it as it is: its save checked that it is keyed by the paths' ids, which a module
/// loaded from any container carries, and recorded its digest in the `.bpk`, so a record that is not the one saved
/// with these weights and this cursor is refused.
///
/// The record is not handed to an optimiser here: `ModuleOptimizer::from_bytes` builds its tensors on Burn's default
/// device, and the caller moves them to the run's device.
///
/// # Errors
///
/// [`WeightsError::State`] for a state that names a path the module lacks or is malformed, and for a `.bpk` whose
/// record beside it is not the one it was saved with; [`WeightsError::Read`]
/// when the file cannot be read, and the errors of [`the_formats::inspect()`].
pub fn load_state<M: Module>(model: &M, path: &Path) -> Result<Option<LoadedState>, NnError> {
  let contents = the_formats::inspect(path)?;
  let Some(cursor) = contents.metadata.get(CURSOR_KEY) else {
    return Ok(None);
  };

  let cursor: serde_json::Value =
    serde_json::from_str(cursor).map_err(|error| state(format!("the cursor: {error}")))?;

  let optimizer = match contents.format {
    FormatKind::Bpk => {
      let (dir, name) = super::split(path)?;
      let beside = dir.join(bpk::optimizer_name(&name));
      let bytes = std::fs::read(&beside).map_err(|source| WeightsError::Read { path: beside, source })?;
      let recorded = contents.metadata.get(OPTIM_DIGEST_KEY).ok_or_else(|| {
        state(format!(
          "{} names no digest of its optimiser record (`{OPTIM_DIGEST_KEY}`), so the record beside it cannot be \
           told apart from another save's",
          path.display()
        ))
      })?;
      let found = record_digest(&bytes).to_hex();

      if found != *recorded {
        return Err(state(format!(
          "{} was saved with the optimiser record {recorded}, but the one beside it is {found}: the weights, the \
           cursor and the record are not one save's",
          path.display()
        )));
      }

      Bytes::from_bytes_vec(bytes)
    }
    FormatKind::Safetensors => from_paths(model, path, &contents)?,
    FormatKind::Torch | FormatKind::Onnx => return Ok(None),
  };

  Ok(Some(LoadedState { optimizer, cursor }))
}

/// The digest of an optimiser record's bytes, which a `.bpk` saved with it records: the formats crate's BLAKE3
/// tensor digest of the whole record taken as one byte tensor, so every byte counts, scalars and metadata too.
pub(super) fn record_digest(optimizer: &[u8]) -> the_store::Key {
  let shape = [optimizer.len() as u64];

  the_formats::digest::tensors([the_formats::TensorView {
    name: "optimizer",
    dtype: Dtype::U8,
    shape: &shape,
    bytes: optimizer,
  }])
}

/// The optimiser record `optimizer` keyed by `model`'s paths: its tensors as `optim/<path>/<field>`, sorted, and the
/// text of the `the.optim` entry.
pub(super) fn to_paths<M: Module>(model: &M, optimizer: &[u8]) -> Result<(Vec<OwnedTensor>, String), NnError> {
  let paths = ids_to_paths(model)?;
  let reader = reader(optimizer)?;
  let scalars = reader.scalars().clone();
  let groups = reader.metadata().clone();
  let tensors = reader.into_tensors().map_err(|error| state(error.to_string()))?;

  let mut entries: BTreeMap<String, Entry> = BTreeMap::new();
  let mut moments = Vec::with_capacity(tensors.len());

  for tensor in tensors {
    let (id, field) = split_key(&tensor.name)?;
    let (path, field) = (path_of(&paths, id)?, field.to_owned());
    let owned = host::owned(tensor)?;

    moments.push(OwnedTensor {
      path: format!("{OPTIM_PREFIX}{path}/{field}"),
      param_id: None,
      ..owned
    });
    entries.entry(path.to_owned()).or_default();
  }

  for (key, value) in scalars {
    let (id, field) = split_key(&key)?;
    let path = path_of(&paths, id)?;

    entries
      .entry(path.to_owned())
      .or_default()
      .scalars
      .insert(field.to_owned(), encode(value));
  }

  // The record's metadata is its map of id -> group path; any other key is ignored by Burn's loader too.
  for (key, group) in groups {
    if let Ok(id) = key.parse::<u64>() {
      entries.entry(path_of(&paths, id)?.to_owned()).or_default().group = Some(group);
    }
  }

  moments.sort_unstable_by(|a, b| a.path.cmp(&b.path));
  let text = serde_json::to_string(&Paths {
    schema: SCHEMA.to_owned(),
    params: entries,
  })
  .map_err(|error| state(error.to_string()))?;

  Ok((moments, text))
}

/// The tensor count of the optimiser record `optimizer`, read from its header alone, once every key of it is checked
/// to be the path-derived id of one of `model`'s parameters: the ids a `.bpk` export holds.
pub(super) fn count<M: Module>(model: &M, optimizer: &[u8]) -> Result<usize, NnError> {
  let header = the_formats::bpk::header(optimizer)
    .map_err(|error| state(format!("the optimiser record is not burnpack: {error}")))?;
  let paths: BTreeMap<u64, String> = model
    .collect(None, None, false)
    .into_iter()
    .map(|tensor| (path_hash(&tensor.name), tensor.name))
    .collect();

  let keyed = header.tensors.iter().map(|tensor| tensor.name.as_str());
  for key in keyed.chain(header.scalars.keys().map(String::as_str)) {
    let (id, _) = split_key(key)?;

    if !paths.contains_key(&id) {
      return Err(state(format!(
        "the record holds parameter id {id}, which is no path-derived id of the module; fill the module or load its \
         weights before it trains"
      )));
    }
  }

  Ok(header.tensors.len())
}

/// The optimiser record of a safetensors file, rebuilt as burnpack bytes for `model`'s ids.
fn from_paths<M: Module>(model: &M, path: &Path, contents: &Contents) -> Result<Bytes, NnError> {
  let text = contents
    .metadata
    .get(OPTIM_KEY)
    .ok_or_else(|| state(format!("the file has `{CURSOR_KEY}` but no `{OPTIM_KEY}`")))?;
  let entries: Paths = serde_json::from_str(text).map_err(|error| state(format!("`{OPTIM_KEY}`: {error}")))?;
  if entries.schema != SCHEMA {
    return Err(state(format!(
      "`{OPTIM_KEY}` has schema `{}`, not `{SCHEMA}`",
      entries.schema
    )));
  }

  let ids = paths_to_ids(model)?;
  let read_error = |source| WeightsError::Read {
    path: path.to_owned(),
    source,
  };
  let mut file = File::open(path).map_err(read_error)?;
  let mut tensors = Vec::new();

  for info in contents
    .tensors
    .iter()
    .filter(|info| info.name.starts_with(OPTIM_PREFIX))
  {
    let (param, field) = info.name[OPTIM_PREFIX.len()..]
      .rsplit_once('/')
      .ok_or_else(|| state(format!("`{}` is not `{OPTIM_PREFIX}<path>/<field>`", info.name)))?;
    let id = id_of(&ids, param)?;
    let dtype = Dtype::from_name(&info.dtype).ok_or_else(|| {
      state(format!(
        "`{}` is {}, not a type an optimiser keeps",
        info.name, info.dtype
      ))
    })?;
    let shape = info
      .shape
      .iter()
      .map(|&dim| usize::try_from(dim))
      .collect::<Result<Vec<usize>, _>>()
      .map_err(|_| {
        state(format!(
          "`{}` has a dimension above this machine's address space",
          info.name
        ))
      })?;
    let len = usize::try_from(info.len).map_err(|_| state(format!("`{}` is too large to read", info.name)))?;

    // The range was checked against the file's length when its header was read.
    let mut bytes = vec![0_u8; len];
    file.seek(SeekFrom::Start(info.offset)).map_err(read_error)?;
    file.read_exact(&mut bytes).map_err(read_error)?;

    tensors.push(PackTensor::new(
      format!("{id}.{field}"),
      host::to_burn(dtype),
      shape,
      Some(id),
      Bytes::from_bytes_vec(bytes),
    ));
  }

  tensors.sort_unstable_by(|a, b| a.name.cmp(&b.name));
  let mut writer = Writer::new(tensors);

  for (param, entry) in &entries.params {
    let id = id_of(&ids, param)?;

    for (field, value) in &entry.scalars {
      writer = writer.with_scalar(&format!("{id}.{field}"), decode(value)?);
    }

    if let Some(group) = &entry.group {
      writer = writer.with_metadata(&id.to_string(), group);
    }
  }

  writer.into_bytes().map_err(|error| state(error.to_string()))
}

/// A reader over an optimiser record's bytes.
fn reader(optimizer: &[u8]) -> Result<Reader, NnError> {
  // Burn's reader owns its buffer; the record is borrowed, so it is copied once.
  Reader::from_bytes(Bytes::from_bytes_vec(optimizer.to_vec()))
    .map_err(|error| state(format!("the optimiser record is not burnpack: {error}")))
}

/// Each parameter id of `model` and its path.
fn ids_to_paths<M: Module>(model: &M) -> Result<BTreeMap<u64, String>, NnError> {
  let mut paths = BTreeMap::new();

  for tensor in model.collect(None, None, false) {
    if let Some(id) = tensor.param_id
      && let Some(other) = paths.insert(id, tensor.name.clone())
    {
      return Err(state(format!(
        "`{other}` and `{}` share the parameter id {id}",
        tensor.name
      )));
    }
  }

  Ok(paths)
}

/// Each path of `model` and its parameter id.
fn paths_to_ids<M: Module>(model: &M) -> Result<BTreeMap<String, u64>, NnError> {
  model
    .collect(None, None, false)
    .into_iter()
    .map(|tensor| {
      tensor
        .param_id
        .map(|id| (tensor.name.clone(), id))
        .ok_or_else(|| state(format!("`{}` has no parameter id", tensor.name)))
    })
    .collect()
}

/// The path of parameter `id`.
fn path_of(paths: &BTreeMap<u64, String>, id: u64) -> Result<&str, NnError> {
  paths.get(&id).map(String::as_str).ok_or_else(|| {
    state(format!(
      "the record holds parameter id {id}, which the module does not have"
    ))
  })
}

/// The parameter id of `path`.
fn id_of(ids: &BTreeMap<String, u64>, path: &str) -> Result<u64, NnError> {
  ids
    .get(path)
    .copied()
    .ok_or_else(|| state(format!("the state holds `{path}`, which the module does not have")))
}

/// `<id>.<field>` split into the id and the field.
fn split_key(key: &str) -> Result<(u64, &str), NnError> {
  key
    .split_once('.')
    .and_then(|(id, field)| Some((id.parse().ok()?, field)))
    .ok_or_else(|| state(format!("the record's key `{key}` is not `<param id>.<field>`")))
}

/// A scalar as text that reads back to the same value: `int:-3`, `uint:3`, `f64:<16 hex digits of its bits>`,
/// `bool:true`.
fn encode(scalar: Scalar) -> String {
  match scalar {
    Scalar::Int(value) => format!("int:{value}"),
    Scalar::UInt(value) => format!("uint:{value}"),
    Scalar::Float(value) => format!("f64:{:016x}", value.to_bits()),
    Scalar::Bool(value) => format!("bool:{value}"),
  }
}

/// The scalar [`encode`] wrote as `text`.
fn decode(text: &str) -> Result<Scalar, NnError> {
  let bad = || state(format!("the scalar `{text}` is not one this module wrote"));
  let (kind, value) = text.split_once(':').ok_or_else(bad)?;

  match kind {
    "int" => value.parse().map(Scalar::Int).map_err(|_| bad()),
    "uint" => value.parse().map(Scalar::UInt).map_err(|_| bad()),
    "f64" => u64::from_str_radix(value, 16)
      .map(|bits| Scalar::Float(f64::from_bits(bits)))
      .map_err(|_| bad()),
    "bool" => value.parse().map(Scalar::Bool).map_err(|_| bad()),
    _ => Err(bad()),
  }
}

/// A [`WeightsError::State`].
fn state(reason: impl Into<String>) -> NnError {
  WeightsError::State { reason: reason.into() }.into()
}

#[cfg(test)]
mod tests {
  use super::{Scalar, decode, encode};

  #[test]
  fn every_scalar_reads_back_as_the_same_value() {
    let scalars = [
      Scalar::Int(-3),
      Scalar::UInt(u64::MAX),
      Scalar::Float(0.1),
      Scalar::Float(-0.0),
      Scalar::Bool(true),
    ];

    for scalar in scalars {
      let back = decode(&encode(scalar)).expect("a scalar this module wrote");

      assert_eq!(format!("{back:?}"), format!("{scalar:?}"));
    }

    assert!(decode("f64:nothex").is_err());
    assert!(decode("u8:1").is_err());
  }
}
