//! Loading a checkpoint of the Python system into the arm: its state dict under `model`, its keys renamed, every fused
//! attention projection split into queries, keys and values, and its configuration checked against the arm's.

use std::path::Path;

use burn::store::burn_pack::Tensor as PackTensor;
use burn::store::pytorch_reader::PytorchReader;
use burn::store::{KeyRemapper, ModuleSnapshot, ModuleStore, PyTorchToBurnAdapter, PytorchStore, bridge};
use burn::tensor::TensorData;
use serde::Deserialize;
use the_compute::Compute;

use super::{LegacyEncoder, LegacyError, largest_divisor};
use crate::error::NnError;
use crate::weights::{LoadReport, place};

/// The checkpoint's buffers no tensor of the arm takes: the degree of each harmonic column, which the arm derives
/// from its own degree, and whether Python's montage was a placeholder, which the import reads into
/// [`LegacyEncoder::placeholder_montage`].
pub const UNUSED_BUFFERS: [&str; 2] = ["frontend.spatial_mixer.pos.degrees", APPROXIMATE];

/// The checkpoint's flag that its electrode positions were Python's coordinate-free placeholder.
const APPROXIMATE: &str = "frontend.spatial_mixer.pos.approximate";

/// The renames from the Python model's keys to the arm's paths, as (regular expression, replacement), in order.
///
/// Each applies to the result of the ones before it. A fused projection becomes `<attention>.in_proj.{weight,bias}`
/// here and is split into `q`, `k` and `v` after.
const RENAMES: [(&str, &str); 9] = [
  (r"^_orig_mod\.", ""),
  (r"\.temporal_scales\.0\.", ".temporal."),
  (r"\.in_proj_(weight|bias)$", ".in_proj.${1}"),
  (r"\.attn\.qkv\.", ".attn.in_proj."),
  (r"\.out_proj\.", ".out."),
  (r"\.mlp\.0\.", ".mlp.fc1."),
  (r"\.mlp\.3\.", ".mlp.fc2."),
  (r"^projection\.net\.0\.", "projection.fc1."),
  (r"^projection\.net\.3\.", "projection.fc2."),
];

/// The fields of the checkpoint's `config` the arm checks; every other field is left unread.
#[derive(Debug, Deserialize)]
struct Config {
  /// The model section.
  model: ModelSection,
  /// The dataset section.
  dataset: DatasetSection,
}

/// The fields of `config.model` that decide the architecture.
#[derive(Debug, Deserialize)]
#[expect(
  clippy::struct_excessive_bools,
  reason = "the checkpoint's own switches, read as it writes them"
)]
struct ModelSection {
  /// The per-word frontend.
  frontend: String,
  /// The word width.
  hidden_dim: u64,
  /// The word layers; the conformer has half as many, at least one.
  n_layers: u64,
  /// The heads every attention asks for.
  n_heads: u64,
  /// The conformer's filters.
  conformer_filters: u64,
  /// The conformer's temporal kernel.
  conformer_temporal_kernel: u64,
  /// More temporal kernels; the arm takes none.
  conformer_multiscale_kernels: Vec<u64>,
  /// How the conformer pools time.
  conformer_temporal_pool: String,
  /// The word positions.
  pos_encoding: String,
  /// The electrodes' code.
  spatial_encoding: String,
  /// Its harmonic degree.
  spatial_harmonic_degree: u64,
  /// Whether attention runs across the electrodes.
  spatial_mix: bool,
  /// How the words are pooled.
  pool: String,
  /// The head's hidden width.
  projection_hidden: u64,
  /// The predictive residual, which the arm does not have.
  residual_coding: bool,
  /// A subject embedding, which the arm does not have.
  subject_conditioning: bool,
  /// A subject affine table, which the arm does not have.
  subject_film: bool,
  /// A subject adapter, which the arm does not have.
  subject_adapter: bool,
  /// Whether each degree's gain was trained; the arm trains it, so a checkpoint that froze it is refused.
  #[serde(default = "trained_gains")]
  spatial_encoding_learnable: bool,
}

/// Python's default for `spatial_encoding_learnable`, for a checkpoint written before the field existed.
const fn trained_gains() -> bool {
  true
}

/// The fields of `config.dataset` the arm checks.
#[derive(Debug, Deserialize)]
struct DatasetSection {
  /// The samples of every word's window.
  raw_window: u64,
}

/// Loads the `zte` checkpoint at `path` (a pickled dict whose `model` key holds the state dict) into `model`, then
/// places it on `compute`'s device.
///
/// The checkpoint's configuration is read into typed fields only and must describe this arm at `model`'s sizes; its
/// harmonics replace `model`'s. Nothing of the checkpoint may be missing, and nothing may be left over but
/// [`UNUSED_BUFFERS`]. The parameters keep the ids `model` carries; whether the checkpoint's montage was a placeholder
/// is kept as [`LegacyEncoder::placeholder_montage`].
///
/// # Errors
///
/// [`LegacyError::Checkpoint`] for a file that cannot be read or tensors that do not apply;
/// [`LegacyError::Architecture`] for a configuration of another architecture or other sizes, or one whose per-degree
/// gains were frozen; and
/// [`LegacyError::Channels`] for a checkpoint of another channel count than `model`'s.
pub fn import_zte(
  mut model: LegacyEncoder,
  path: &Path,
  compute: &Compute,
) -> Result<(LegacyEncoder, LoadReport), NnError> {
  let failed = |reason: String| LegacyError::Checkpoint {
    path: path.to_owned(),
    reason,
  };
  let config: Config = PytorchReader::load_config(path, Some("config"))
    .map_err(|error| failed(format!("cannot read `config`: {error}")))?;

  check(&model, &config, path)?;

  let remapper = RENAMES
    .iter()
    .try_fold(KeyRemapper::new(), |remapper, (pattern, replacement)| {
      remapper.add_pattern(*pattern, *replacement)
    })
    .map_err(|error| failed(format!("a key rename does not compile: {error}")))?;
  let mut store = PytorchStore::from_file(path)
    .with_top_level_key("model")
    .remap(remapper);
  let tensors = store
    .get_all_tensors()
    .map_err(|error| failed(format!("cannot read `model`: {error}")))?;

  let placeholder = match tensors.get(APPROXIMATE) {
    Some(flag) => Some(
      bridge::to_data(flag)
        .map_err(|error| failed(format!("cannot read `{APPROXIMATE}`: {error}")))?
        .as_bytes()
        .iter()
        .any(|byte| *byte != 0),
    ),
    None => None,
  };

  if let Some(harmonics) = tensors.get(super::encoder::HARMONICS) {
    let found = harmonics.shape.to_vec().first().copied().unwrap_or(0);

    if found != model.channels() {
      return Err(
        LegacyError::Channels {
          what: "the checkpoint",
          expected: model.channels(),
          found,
        }
        .into(),
      );
    }
  }

  let snapshots = tensors.values().cloned().flat_map(split).collect();
  let result = model.apply(snapshots, None, Some(Box::new(PyTorchToBurnAdapter)), false);

  if !result.errors.is_empty() {
    let errors: Vec<String> = result.errors.iter().map(ToString::to_string).collect();

    return Err(failed(format!("tensors that do not fit the arm: {}", errors.join("; "))).into());
  }

  let missing: Vec<String> = result.missing.into_iter().map(|(path, _)| path).collect();
  if !missing.is_empty() {
    return Err(failed(format!("the arm's tensors it lacks: {}", missing.join(", "))).into());
  }

  let extra: Vec<&String> = result
    .unused
    .iter()
    .filter(|name| !UNUSED_BUFFERS.contains(&name.as_str()))
    .collect();
  if !extra.is_empty() {
    let extra: Vec<&str> = extra.into_iter().map(String::as_str).collect();

    return Err(failed(format!("tensors the arm has no place for: {}", extra.join(", "))).into());
  }

  model.frontend.spatial_mixer.pos.placeholder = placeholder;

  Ok((
    place(model, compute),
    LoadReport {
      applied: result.applied,
      missing,
      unused: result.unused,
    },
  ))
}

/// `tensor`, or for a fused projection `<attention>.in_proj.{weight,bias}` the three tensors its thirds make, rows
/// `q | k | v` in PyTorch's layout, each read only when it is applied.
fn split(tensor: PackTensor) -> Vec<PackTensor> {
  let Some((attention, field)) = tensor
    .name
    .rsplit_once(".in_proj.")
    .map(|(attention, field)| (attention.to_owned(), field.to_owned()))
  else {
    return vec![tensor];
  };
  let mut shape = tensor.shape.to_vec();
  let rows = shape.first().copied().unwrap_or(0) / 3;
  let bytes = rows * shape.iter().skip(1).product::<usize>() * tensor.dtype.size();
  let dtype = tensor.dtype;

  if let Some(first) = shape.first_mut() {
    *first = rows;
  }

  ["q", "k", "v"]
    .into_iter()
    .enumerate()
    .map(|(third, part)| {
      let shape = shape.clone();

      bridge::map_data(
        tensor.clone(),
        format!("{attention}.{part}.{field}"),
        dtype,
        shape.clone().into(),
        move |data| {
          let piece = data
            .as_bytes()
            .get(third * bytes..(third + 1) * bytes)
            .map_or_else(Vec::new, <[u8]>::to_vec);

          TensorData::from_bytes_vec(piece, shape.clone(), dtype)
        },
      )
    })
    .collect()
}

/// Checks the checkpoint's configuration against the arm: the same architecture, and the sizes `model` was built at.
fn check(model: &LegacyEncoder, config: &Config, path: &Path) -> Result<(), NnError> {
  let section = &config.model;
  let refuse = |field: &'static str, found: String, expected: String| -> Result<(), NnError> {
    Err(
      LegacyError::Architecture {
        path: path.to_owned(),
        field,
        found,
        expected,
      }
      .into(),
    )
  };

  for (field, found, expected) in [
    ("model.frontend", section.frontend.as_str(), "raw_conformer"),
    (
      "model.conformer_temporal_pool",
      section.conformer_temporal_pool.as_str(),
      "mean",
    ),
    ("model.pos_encoding", section.pos_encoding.as_str(), "rope"),
    (
      "model.spatial_encoding",
      section.spatial_encoding.as_str(),
      "spherical_harmonics",
    ),
    ("model.pool", section.pool.as_str(), "attention"),
  ] {
    if found != expected {
      return refuse(field, format!("`{found}`"), format!("`{expected}`"));
    }
  }

  for (field, found, expected) in [
    ("model.spatial_mix", section.spatial_mix, true),
    ("model.residual_coding", section.residual_coding, false),
    ("model.subject_conditioning", section.subject_conditioning, false),
    ("model.subject_film", section.subject_film, false),
    ("model.subject_adapter", section.subject_adapter, false),
    (
      "model.spatial_encoding_learnable",
      section.spatial_encoding_learnable,
      true,
    ),
    (
      "model.conformer_multiscale_kernels is empty",
      section.conformer_multiscale_kernels.is_empty(),
      true,
    ),
  ] {
    if found != expected {
      return refuse(field, found.to_string(), expected.to_string());
    }
  }

  let arm = Sizes::of(model);
  let heads = usize::try_from(section.n_heads).unwrap_or(usize::MAX);
  let layers = section.n_layers.max(1);
  let checkpoint = Sizes {
    window: section_size(config.dataset.raw_window),
    degree: section_size(section.spatial_harmonic_degree),
    mixer_heads: largest_divisor(arm.window, heads),
    filters: section_size(section.conformer_filters),
    kernel: section_size(section.conformer_temporal_kernel),
    conformer_layers: section_size((section.n_layers / 2).max(1)),
    conformer_heads: largest_divisor(arm.filters, heads),
    width: section_size(section.hidden_dim),
    word_layers: section_size(layers),
    word_heads: largest_divisor(arm.width, heads),
    hidden: section_size(section.projection_hidden),
  };

  for ((field, found), (_, expected)) in checkpoint.named().into_iter().zip(arm.named()) {
    if found != expected {
      return refuse(field, found.to_string(), expected.to_string());
    }
  }

  Ok(())
}

/// The sizes a checkpoint and an arm must share.
#[derive(Clone, Copy, Debug)]
struct Sizes {
  /// Samples per window.
  window: usize,
  /// The harmonic degree.
  degree: usize,
  /// The mixer's heads.
  mixer_heads: usize,
  /// The conformer's filters.
  filters: usize,
  /// The conformer's kernel.
  kernel: usize,
  /// The conformer's layers.
  conformer_layers: usize,
  /// The conformer's heads.
  conformer_heads: usize,
  /// The word width.
  width: usize,
  /// The word layers.
  word_layers: usize,
  /// The word heads.
  word_heads: usize,
  /// The head's hidden width.
  hidden: usize,
}

impl Sizes {
  /// The sizes `model` was built at, read from its modules.
  fn of(model: &LegacyEncoder) -> Self {
    let frontend = &model.frontend;
    let mixer = &frontend.spatial_mixer;
    let width = model.context_encoder.norm.gamma.lazy_shape()[0];

    Self {
      window: model.window(),
      degree: mixer.pos.degree,
      mixer_heads: mixer.attn.heads,
      filters: frontend.norm.gamma.lazy_shape()[0],
      kernel: frontend.kernel,
      conformer_layers: frontend.transformer.layers.len(),
      conformer_heads: frontend
        .transformer
        .layers
        .first()
        .map_or(0, |layer| layer.self_attn.heads),
      width,
      word_layers: model.context_encoder.layers.len(),
      word_heads: model.context_encoder.layers.first().map_or(0, |layer| layer.attn.heads),
      hidden: model.projection.fc1.weight.lazy_shape()[1],
    }
  }

  /// Each size with the configuration field it comes from.
  const fn named(self) -> [(&'static str, usize); 11] {
    [
      ("dataset.raw_window", self.window),
      ("model.spatial_harmonic_degree", self.degree),
      ("model.n_heads (the mixer's)", self.mixer_heads),
      ("model.conformer_filters", self.filters),
      ("model.conformer_temporal_kernel", self.kernel),
      ("model.n_layers (the conformer's half)", self.conformer_layers),
      ("model.n_heads (the conformer's)", self.conformer_heads),
      ("model.hidden_dim", self.width),
      ("model.n_layers", self.word_layers),
      ("model.n_heads (the words')", self.word_heads),
      ("model.projection_hidden", self.hidden),
    ]
  }
}

/// A configuration size as a `usize`; one too large for it cannot match any arm.
fn section_size(value: u64) -> usize {
  usize::try_from(value).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests;
