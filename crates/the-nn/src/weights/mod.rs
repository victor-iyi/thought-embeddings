//! Weight files at module level: native `.bpk`, safetensors with Burn or `PyTorch` names, and `PyTorch` state dicts.
//!
//! Reads go through Burn's stores (`BurnpackStore`, `SafetensorsStore`, `PytorchStore`) with their adapters, which
//! transpose linear weights and rename norm `gamma`/`beta` against `weight`/`bias`. Safetensors and `PyTorch` files
//! are written by `the_formats`, so their bytes depend only on the weights. Every save writes its card beside the
//! file, named after it (`<file name>.export.json`), and every load returns a [`LoadReport`]. [`save`] writes in
//! place; [`save_staged`] writes into a folder beside the file and puts the whole set in place, or none of it.
//!
//! A parameter's id is a function of its path, so an optimiser state follows the weights through a container that
//! stores no ids: with a [`TrainState`], a safetensors file gains the optimiser's tensors under `optim/<path>/<field>`
//! and the cursor under the metadata key `the.cursor`, and [`load_state`] rebuilds the optimiser's record for the
//! ids of the module it is loaded into.

mod batch;
mod bpk;
mod describe;
mod error;
mod host;
mod ids;
mod read;
mod sidecar;
mod staged;
mod state;

use std::collections::BTreeMap;
use std::path::Path;

use burn::module::Module;
use burn::store::{BurnToPyTorchAdapter, ModuleSnapshot};
use serde::{Deserialize, Serialize};
use the_compute::Compute;
use the_formats::{TensorView, safetensors, torch};
use the_store::{FileEntry, FileWriter, Key, write_file};

use crate::error::NnError;

pub use batch::{ModuleSlot, OneRead, ReadBack};
pub use bpk::{from_bpk, to_bpk, to_bpk_with_digest};
pub use describe::describe;
pub use error::WeightsError;
pub use host::{OwnedTensor, tensors};
pub use ids::named;
pub(crate) use sidecar::write_card;
pub use sidecar::{EXPORT_SCHEMA, Export, sidecar_name};
pub use staged::save_staged;
pub use state::{LoadedState, load_state};

/// A weight container.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
  /// Burn's native burnpack: tensors with their parameter ids.
  Bpk,
  /// safetensors: tensors and a string metadata map.
  Safetensors,
  /// A `PyTorch` state dict (`.pt`).
  Torch,
  /// ONNX: written by [`onnx::export`](crate::onnx) for the encoder only, and never read as a module.
  Onnx,
}

impl Format {
  /// Every container, in declaration order.
  pub const ALL: [Self; 4] = [Self::Bpk, Self::Safetensors, Self::Torch, Self::Onnx];

  /// The container's lowercase name, as the export card writes it.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Bpk => "bpk",
      Self::Safetensors => "safetensors",
      Self::Torch => "torch",
      Self::Onnx => "onnx",
    }
  }

  /// The file extension, without the dot.
  #[must_use]
  pub const fn extension(self) -> &'static str {
    match self {
      Self::Bpk => "bpk",
      Self::Safetensors => "safetensors",
      Self::Torch => "pt",
      Self::Onnx => "onnx",
    }
  }

  /// What the container cannot carry, in one sentence, to state before a write.
  #[must_use]
  pub const fn limits(self) -> &'static str {
    match self {
      Self::Bpk => "Burn names only; written from memory, not streamed.",
      Self::Safetensors => {
        "No graph and no parameter ids; the optimiser state rides along keyed by tensor path only with a train state."
      }
      Self::Torch => {
        "A state dict with PyTorch names: no optimiser state, no graph, little-endian, at most 4 GiB (no zip64)."
      }
      Self::Onnx => "The encoder's inference graph only, written by `onnx::export`; never read back as a module.",
    }
  }
}

/// Which names a file's tensors carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Naming {
  /// Burn's paths and layouts: linear weights `[in, out]`, norms `gamma`/`beta`, enum variants in the path.
  #[default]
  Burn,
  /// `PyTorch`'s: linear weights `[out, in]`, norms `weight`/`bias`, no enum variants.
  Torch,
}

impl Naming {
  /// Every naming, Burn's first.
  pub const ALL: [Self; 2] = [Self::Burn, Self::Torch];

  /// The naming's lowercase name.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Burn => "burn",
      Self::Torch => "torch",
    }
  }

  /// The naming a [`name`](Self::name) names; `None` for any other text.
  #[must_use]
  pub fn from_name(name: &str) -> Option<Self> {
    Self::ALL.into_iter().find(|naming| naming.name() == name)
  }
}

/// How [`save`] writes a file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SaveOptions {
  /// The names the tensors carry: [`Naming::Burn`] for `.bpk`, [`Naming::Torch`] for `.pt`, either for
  /// safetensors.
  pub naming: Naming,
  /// Whether the optimiser state rides along; [`save`] refuses a [`TrainState`] when this is false, and asks for
  /// one when it is true.
  pub state: bool,
  /// String metadata written into the container's own map (none for `.pt`) and into the export card.
  pub metadata: BTreeMap<String, String>,
}

/// How [`load`] reads a file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadOptions {
  /// The names the file carries; `None` reads what the file says (`the.naming`), else Burn's, and always
  /// `PyTorch`'s for a `.pt`.
  pub naming: Option<Naming>,
  /// The key of the state dict inside a `PyTorch` checkpoint (`"model"`, `"state_dict"`).
  pub top_level_key: Option<String>,
  /// Whether a file that lacks some of the module's tensors loads; the module keeps its own values for those.
  pub partial: bool,
  /// Key remaps applied to the file's names before they meet the module's: (regular expression, replacement).
  pub remap: Vec<(String, String)>,
}

/// What a load did.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadReport {
  /// The module's paths that took a tensor from the file.
  pub applied: Vec<String>,
  /// The module's paths the file lacks.
  pub missing: Vec<String>,
  /// The file's tensors no path of the module took (the optimiser state of a train state is not counted).
  pub unused: Vec<String>,
}

/// The training state that rides along with the weights.
#[derive(Clone, Copy, Debug)]
pub struct TrainState<'a> {
  /// The optimiser's record as burnpack bytes (`ModuleOptimizer::into_bytes`), keyed by parameter id.
  pub optimizer: &'a [u8],
  /// The program's cursor (`cursor.json`).
  pub cursor: &'a serde_json::Value,
}

/// What [`save`] wrote.
#[derive(Clone, Debug, PartialEq)]
pub struct Saved {
  /// Every file written, relative to the folder of the weight file: the weight file, the optimiser's file of a
  /// `.bpk` with state, and the export card.
  pub files: Vec<FileEntry>,
  /// The weights digest of the module.
  pub digest: Key,
  /// The content of the export card.
  pub sidecar: serde_json::Value,
}

/// The metadata key of the naming a safetensors file carries.
pub const NAMING_KEY: &str = "the.naming";

/// The metadata key of the cursor of a train state.
pub const CURSOR_KEY: &str = "the.cursor";

/// The metadata key of the optimiser state's scalars and groups, by tensor path.
pub const OPTIM_KEY: &str = "the.optim";

/// The prefix of the optimiser state's tensors in a safetensors file: `optim/<path>/<field>`.
pub const OPTIM_PREFIX: &str = "optim/";

/// The metadata key of a `.bpk`'s digest of the optimiser record it was saved with, in `<stem>.optim.bpk`.
pub const OPTIM_DIGEST_KEY: &str = "the.optim_digest";

/// The suffix of the export card every save writes beside the weight file: the card of `model.bpk` is
/// `model.bpk.export.json` ([`sidecar_name`]).
pub const SIDECAR: &str = ".export.json";

/// The weights digest of `model`: BLAKE3 over its tensors' sorted (Burn path, type, shape, bytes).
///
/// It names the weights whatever container holds them: a module saved in any format and loaded back has the same
/// digest.
///
/// # Errors
///
/// [`WeightsError::Tensor`] when a tensor cannot be read back from its device, and [`WeightsError::Dtype`] for an
/// element type no container holds.
pub fn digest<M: Module>(model: &M) -> Result<Key, NnError> {
  Ok(host::digest(&tensors(model)?))
}

/// Writes `model` to `path` as `format`, with its export card beside it ([`sidecar_name`]).
///
/// The files are written in place: a file already at `path` is truncated first, so a failure can leave it partial.
/// [`save_staged`] around this call writes them whole or not at all.
///
/// A `.bpk` keeps parameter ids, each the [`init::param_id`](crate::init::param_id) of its path; with a
/// [`TrainState`] its cursor and the digest of the optimiser's record go into the file's metadata, and the record
/// into `<stem>.optim.bpk` beside it. A safetensors file with a [`TrainState`] holds the optimiser
/// state by tensor path. A `.pt` is a state dict with `PyTorch` names that `torch.load(weights_only=True)` reads.
/// The bytes of a safetensors file and of a `.pt` depend only on the weights and the options.
///
/// # Errors
///
/// [`WeightsError::Unsupported`] for ONNX (written by [`onnx::export`](crate::onnx)), for a state in a `.pt`, and
/// for a state that disagrees with [`SaveOptions::state`]; [`WeightsError::Naming`] for `PyTorch` names in a `.bpk`
/// or Burn names in a `.pt`; [`WeightsError::Reserved`] for a metadata key this module writes;
/// [`WeightsError::Path`] for a path with no file name; [`WeightsError::State`] for an optimiser record that names
/// a parameter the module lacks (for a `.bpk`, one not keyed by the paths' ids); and the errors of reading the
/// module's tensors and of writing the files.
pub fn save<M: Module>(
  model: &M,
  state: Option<&TrainState<'_>>,
  path: &Path,
  format: Format,
  options: &SaveOptions,
) -> Result<Saved, NnError> {
  check_save(state, format, options)?;
  let (dir, name) = split(path)?;

  let mut metadata = options.metadata.clone();

  if let Some(state) = state {
    metadata.insert(CURSOR_KEY.to_owned(), state.cursor.to_string());
  }

  let mut files = Vec::new();
  let mut optimizer_tensors = 0;

  // A `.bpk`'s digest is read from the bytes it writes; the other containers read the module's tensors for it.
  let (digest, count) = match format {
    Format::Bpk => {
      // The record is checked first, so a refused state leaves no weight file behind; its digest ties the record
      // beside the file to the weights and cursor inside it.
      if let Some(state) = state {
        optimizer_tensors = state::count(model, state.optimizer)?;
        metadata.insert(
          OPTIM_DIGEST_KEY.to_owned(),
          state::record_digest(state.optimizer).to_hex(),
        );
      }

      let bytes = bpk::bytes(model, &metadata)?;
      let read = bpk::digest_of(&bytes)?;
      files.push(write_file(dir, &name, &bytes)?);

      // Written as it was given: burnpack keeps the ids, and they are the paths' ones the weights carry.
      if let Some(state) = state {
        files.push(write_file(dir, &bpk::optimizer_name(&name), state.optimizer)?);
      }

      read
    }
    Format::Safetensors => {
      let weights = tensors(model)?;
      let read = (host::digest(&weights), weights.len());
      metadata.insert(NAMING_KEY.to_owned(), options.naming.name().to_owned());

      let mut all = match options.naming {
        Naming::Burn => weights,
        Naming::Torch => host::collected(model.collect(None, Some(Box::new(BurnToPyTorchAdapter)), true))?,
      };

      if let Some(state) = state {
        let (moments, optim) = state::to_paths(model, state.optimizer)?;
        optimizer_tensors = moments.len();
        metadata.insert(OPTIM_KEY.to_owned(), optim);
        all.extend(moments);
      }

      let views: Vec<TensorView<'_>> = all.iter().map(OwnedTensor::view).collect();
      let mut out = FileWriter::create(dir, &name)?;
      safetensors::write(&mut out, &views, &metadata)?;
      files.push(out.finish()?);

      read
    }
    Format::Torch => {
      // The digest names Burn's paths and layouts, which the adapted tensors no longer carry: two reads.
      let read = {
        let weights = tensors(model)?;

        (host::digest(&weights), weights.len())
      };
      let named = host::collected(model.collect(None, Some(Box::new(BurnToPyTorchAdapter)), true))?;
      let views: Vec<TensorView<'_>> = named.iter().map(OwnedTensor::view).collect();
      let mut out = FileWriter::create(dir, &name)?;
      torch::write_state_dict(&mut out, &views, None)?;
      files.push(out.finish()?);

      read
    }
    Format::Onnx => return unreachable_onnx(),
  };

  let (entry, sidecar) = Export {
    file: &name,
    format,
    naming: options.naming,
    digest: &digest,
    tensors: count,
    state: state.map(|state| (state.cursor, optimizer_tensors)),
    metadata: &options.metadata,
  }
  .write(dir)?;
  files.push(entry);

  Ok(Saved { files, digest, sidecar })
}

/// Loads the weights in `path` into `model`, on `compute`'s device, and reports what applied.
///
/// The container is told by its first bytes. A `.pt` is read by Burn's parser, which runs no pickle code; its
/// tensors are adapted from `PyTorch`'s names and layouts. A safetensors file with `PyTorch` names (its `the.naming`
/// or [`LoadOptions::naming`]) is adapted the same way. A module not on `compute`'s device (with or without autodiff)
/// is moved there.
///
/// Every parameter of the loaded module carries the [`init::param_id`](crate::init::param_id) of its path, whatever
/// the container: safetensors and `.pt` store no ids, and the random ids of a `.bpk` Burn wrote elsewhere are
/// replaced. So an optimiser record of the loaded module is keyed by its paths and follows it into any container.
///
/// # Errors
///
/// [`WeightsError::Missing`] when the file lacks a tensor of the module and the load is not partial;
/// [`WeightsError::Apply`] for a tensor whose shape or type does not fit; [`WeightsError::Unsupported`] for ONNX
/// and for a top-level key outside a `.pt`; [`WeightsError::Naming`] for a naming the container does not hold;
/// [`WeightsError::Remap`] for a pattern that is not a regular expression; [`WeightsError::Store`] when Burn's
/// store fails; and the errors of [`the_formats::inspect()`].
pub fn load<M: Module>(
  model: M,
  path: &Path,
  options: &LoadOptions,
  compute: &Compute,
) -> Result<(M, LoadReport), NnError> {
  read::load(model, path, options, compute)
}

/// Checks a save's arguments before anything is read or written.
fn check_save(state: Option<&TrainState<'_>>, format: Format, options: &SaveOptions) -> Result<(), NnError> {
  if let Some(key) = options
    .metadata
    .keys()
    .find(|key| [NAMING_KEY, CURSOR_KEY, OPTIM_KEY, OPTIM_DIGEST_KEY].contains(&key.as_str()))
  {
    return Err(WeightsError::Reserved { key: key.clone() }.into());
  }

  match (format, options.naming) {
    (Format::Onnx, _) => return unreachable_onnx(),
    (Format::Bpk, Naming::Torch) | (Format::Torch, Naming::Burn) => {
      let holds = if format == Format::Bpk {
        Naming::Burn
      } else {
        Naming::Torch
      };

      return Err(
        WeightsError::Naming {
          format: format.name(),
          holds: holds.name(),
          asked: options.naming.name(),
        }
        .into(),
      );
    }
    _ => {}
  }

  match (state.is_some(), options.state, format) {
    (true, true, Format::Torch) => Err(
      WeightsError::Unsupported {
        format: format.name(),
        reason: "a state dict never holds an optimiser state; save safetensors or .bpk with the state",
      }
      .into(),
    ),
    (true, false, _) => Err(
      WeightsError::Unsupported {
        format: format.name(),
        reason: "a train state was given but the options do not ask for one",
      }
      .into(),
    ),
    (false, true, _) => Err(
      WeightsError::Unsupported {
        format: format.name(),
        reason: "the options ask for the optimiser state but no train state was given",
      }
      .into(),
    ),
    _ => Ok(()),
  }
}

/// The error for ONNX, which this module neither writes nor reads.
fn unreachable_onnx<T>() -> Result<T, NnError> {
  Err(
    WeightsError::Unsupported {
      format: Format::Onnx.name(),
      reason: "the encoder's graph is written by `onnx::export`, and a graph is never read back as a module",
    }
    .into(),
  )
}

/// The folder of `path` and its file name.
fn split(path: &Path) -> Result<(&Path, String), NnError> {
  match (path.parent(), path.file_name().and_then(|name| name.to_str())) {
    (Some(dir), Some(name)) => Ok((dir, name.to_owned())),
    _ => Err(WeightsError::Path { path: path.to_owned() }.into()),
  }
}
