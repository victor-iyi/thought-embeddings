//! Loading a weight file into a module through Burn's stores, and the report of what applied.

use std::path::Path;

use burn::module::Module;
use burn::store::{
  ApplyResult, BurnpackStore, KeyRemapper, ModuleSnapshot, PyTorchToBurnAdapter, PytorchStore, SafetensorsStore,
};
use the_compute::Compute;
use the_formats::FormatKind;

use super::bpk::store_error as bpk_error;
use super::ids::path_ids;
use super::{Format, LoadOptions, LoadReport, NAMING_KEY, Naming, OPTIM_KEY, OPTIM_PREFIX, WeightsError};
use crate::error::NnError;

/// Loads `path` into `model`: the body of [`load`](super::load).
pub(super) fn load<M: Module>(
  mut model: M,
  path: &Path,
  options: &LoadOptions,
  compute: &Compute,
) -> Result<(M, LoadReport), NnError> {
  // A graph is never read as a module: refuse an ONNX file by its name before reading all of it.
  if path
    .extension()
    .is_some_and(|extension| extension.eq_ignore_ascii_case(Format::Onnx.extension()))
  {
    return Err(onnx());
  }

  let contents = the_formats::inspect(path)?;
  let remapper = remapper(&options.remap)?;

  if options.top_level_key.is_some() && contents.format != FormatKind::Torch {
    return Err(
      WeightsError::Unsupported {
        format: contents.format.name(),
        reason: "a top-level key names the state dict inside a PyTorch checkpoint; this file is not one",
      }
      .into(),
    );
  }

  let result = match contents.format {
    FormatKind::Bpk => {
      expect_naming(options.naming, Naming::Burn, "bpk")?;

      let mut store = BurnpackStore::from_file(path)
        .auto_extension(false)
        .allow_partial(true)
        .validate(false)
        .remap(remapper);

      model.load_from(&mut store).map_err(bpk_error)?
    }
    FormatKind::Safetensors => {
      let naming = match options.naming {
        Some(naming) => naming,
        None => file_naming(contents.metadata.get(NAMING_KEY))?,
      };
      let mut store = SafetensorsStore::from_file(path)
        .allow_partial(true)
        .validate(false)
        .remap(remapper);

      if naming == Naming::Torch {
        store = store.with_from_adapter(PyTorchToBurnAdapter).skip_enum_variants(true);
      }

      model.load_from(&mut store).map_err(|error| WeightsError::Store {
        format: "safetensors",
        reason: error.to_string(),
      })?
    }
    FormatKind::Torch => {
      expect_naming(options.naming, Naming::Torch, "torch")?;

      let mut store = PytorchStore::from_file(path)
        .allow_partial(true)
        .validate(false)
        .remap(remapper);

      if let Some(key) = &options.top_level_key {
        store = store.with_top_level_key(key.as_str());
      }

      model.load_from(&mut store).map_err(|error| WeightsError::Store {
        format: "torch",
        reason: error.to_string(),
      })?
    }
    FormatKind::Onnx => return Err(onnx()),
  };

  let has_state = contents.metadata.contains_key(OPTIM_KEY);
  let report = finish(result, path, options.partial, has_state)?;

  // Safetensors and `.pt` store no ids, and a `.bpk` Burn wrote elsewhere holds random ones: every module loaded is
  // given its paths' ids, which a `.bpk` this module wrote already holds.
  Ok((place(path_ids(model), compute), report))
}

/// The report of an apply, or the error it amounts to: tensors that did not fit, or tensors missing from a load
/// that is not partial. The optimiser state of a train state is not counted as unused.
pub(super) fn finish(result: ApplyResult, path: &Path, partial: bool, has_state: bool) -> Result<LoadReport, NnError> {
  if !result.errors.is_empty() {
    return Err(
      WeightsError::Apply {
        path: path.to_owned(),
        errors: result.errors.iter().map(ToString::to_string).collect(),
      }
      .into(),
    );
  }

  let missing: Vec<String> = result.missing.into_iter().map(|(path, _)| path).collect();
  if !missing.is_empty() && !partial {
    return Err(
      WeightsError::Missing {
        path: path.to_owned(),
        missing,
      }
      .into(),
    );
  }

  let unused = result
    .unused
    .into_iter()
    .filter(|name| !(has_state && name.starts_with(OPTIM_PREFIX)))
    .collect();

  Ok(LoadReport {
    applied: result.applied,
    missing,
    unused,
  })
}

/// `model` on `compute`'s device: moved there unless every tensor already lives on it, with or without autodiff.
pub(crate) fn place<M: Module>(model: M, compute: &Compute) -> M {
  let training = compute.training();
  let there = model
    .devices()
    .iter()
    .all(|device| device == compute.device() || *device == training);

  if there {
    model
  } else {
    model.to_device(compute.device())
  }
}

/// A key remapper from (pattern, replacement) pairs.
fn remapper(pairs: &[(String, String)]) -> Result<KeyRemapper, NnError> {
  pairs
    .iter()
    .try_fold(KeyRemapper::new(), |remapper, (pattern, replacement)| {
      remapper
        .add_pattern(pattern.as_str(), replacement.as_str())
        .map_err(|error| {
          WeightsError::Remap {
            pattern: pattern.clone(),
            reason: error.to_string(),
          }
          .into()
        })
    })
}

/// The naming a safetensors file declares; Burn's when it declares none.
fn file_naming(declared: Option<&String>) -> Result<Naming, NnError> {
  match declared {
    None => Ok(Naming::Burn),
    Some(name) => Naming::from_name(name).ok_or_else(|| {
      WeightsError::Store {
        format: "safetensors",
        reason: format!("`{NAMING_KEY}` is `{name}`, which is neither `burn` nor `torch`"),
      }
      .into()
    }),
  }
}

/// Checks that a naming asked for is the one a container holds.
fn expect_naming(asked: Option<Naming>, holds: Naming, format: &'static str) -> Result<(), NnError> {
  match asked {
    Some(asked) if asked != holds => Err(
      WeightsError::Naming {
        format,
        holds: holds.name(),
        asked: asked.name(),
      }
      .into(),
    ),
    _ => Ok(()),
  }
}

/// The error for an ONNX file.
fn onnx() -> NnError {
  WeightsError::Unsupported {
    format: Format::Onnx.name(),
    reason: "running a graph as a module is not built; load the weights from .bpk, safetensors or .pt",
  }
  .into()
}
