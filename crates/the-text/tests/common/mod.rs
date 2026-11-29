//! Helpers the test binaries share: the fixtures, one device per process, the tiny BERT (from the crate's `testing`), and the
//! readers and writers of the reference arrays.

// Each test binary compiles this module and uses part of it, so `expect` cannot hold in every one of them.
#![allow(
  dead_code,
  unused_imports,
  reason = "each test binary uses part of the shared helpers"
)]

pub mod npz;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use the_compute::{Compute, DeviceSpec, Settings};
use the_store::Npy;

pub use the_text::testing::{TestResult, store_with_tiny_bert, tiny_bert};

/// The prefix the reference outputs were made with.
pub const PREFIX: &str = "query: ";

/// The sentences of the reference batches.
pub const SENTS: [&str; 4] = [
  "how do brains read sentences?",
  "Café naïve résumé",
  "the quick brown fox jumps over the lazy dog and keeps running far away from here",
  "emoji 🍕",
];

/// The fixtures folder.
#[must_use]
pub fn fixtures() -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// One Flex device for the process: the runtime takes one set of settings per process.
///
/// # Panics
///
/// If the scratch folder cannot be made or the device does not resolve.
#[must_use]
pub fn compute() -> Compute {
  // One folder per test binary, as the binaries of a crate run side by side. Fixed, since a static TempDir is never
  // dropped and would leak; a GPU run reuses its warm tuning cache on purpose.
  static TUNING: OnceLock<PathBuf> = OnceLock::new();

  let tuning = TUNING.get_or_init(|| {
    the_store::scratch_root()
      .unwrap_or_else(|error| panic!("a scratch folder: {error}"))
      .join(concat!(
        env!("CARGO_PKG_NAME"),
        "-",
        env!("CARGO_CRATE_NAME"),
        "-tuning"
      ))
  });

  Compute::resolve(Some(DeviceSpec::FLEX), &Settings::in_dir(tuning.as_path()))
    .unwrap_or_else(|error| panic!("flex resolves: {error}"))
}

/// The values of a float reference array, widened to f64, and its shape.
///
/// # Errors
///
/// When the file does not read or is not f32 or f64.
pub fn floats(path: &Path) -> TestResult<(Vec<usize>, Vec<f64>)> {
  let npy = Npy::open(path)?;
  let shape = npy
    .shape()
    .iter()
    .map(|&size| usize::try_from(size))
    .collect::<Result<Vec<_>, _>>()?;
  let values = match npy.as_slice::<f64>() {
    Ok(values) => values.to_vec(),
    Err(_) => npy.as_slice::<f32>()?.iter().map(|&value| f64::from(value)).collect(),
  };

  Ok((shape, values))
}

/// The values of an i64 reference array.
///
/// # Errors
///
/// When the file does not read or is not i64.
pub fn ints(path: &Path) -> TestResult<Vec<i64>> {
  Ok(Npy::open(path)?.as_slice::<i64>()?.to_vec())
}

/// A reference array of the fixtures, by name (`bert_b0_ids`).
#[must_use]
pub fn reference(name: &str) -> PathBuf {
  fixtures().join("reference").join(format!("{name}.npy"))
}

/// The largest absolute difference of two equally long sequences.
///
/// # Panics
///
/// If their lengths differ.
#[must_use]
pub fn max_abs(left: &[f64], right: &[f64]) -> f64 {
  assert_eq!(left.len(), right.len(), "the two sequences have one length");

  left.iter().zip(right).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

/// Writes `model.safetensors` under `out` with `weights`' tensors renamed to carry the `bert.` prefix a `BertFor*`
/// checkpoint has: the header is rewritten and the data section is copied as it is.
///
/// # Errors
///
/// When the weights do not read, their header is not a JSON object, or the file cannot be written.
pub fn prefixed_weights(weights: &Path, out: &Path) -> TestResult<PathBuf> {
  let bytes = std::fs::read(weights)?;
  let (length, rest) = bytes
    .split_first_chunk::<8>()
    .ok_or("a safetensors file starts with its header length")?;
  let length = usize::try_from(u64::from_le_bytes(*length))?;
  let (header, data) = rest.split_at_checked(length).ok_or("the header lies inside the file")?;

  let serde_json::Value::Object(tensors) = serde_json::from_slice(header)? else {
    return Err("the header is a JSON object".into());
  };

  // The metadata entry keeps its name; every tensor gains the prefix. The offsets are relative to the data section,
  // which does not move.
  let renamed: serde_json::Map<String, serde_json::Value> = tensors
    .into_iter()
    .map(|(name, value)| match name.as_str() {
      "__metadata__" => (name, value),
      _ => (format!("bert.{name}"), value),
    })
    .collect();

  // Padded with spaces to a multiple of eight so the data section stays aligned, as the writers do.
  let mut json = serde_json::to_vec(&renamed)?;
  json.resize(json.len().next_multiple_of(8), b' ');

  let mut file = Vec::with_capacity(8 + json.len() + data.len());
  file.extend_from_slice(&(json.len() as u64).to_le_bytes());
  file.extend_from_slice(&json);
  file.extend_from_slice(data);

  let path = out.join("model.safetensors");
  std::fs::write(&path, file)?;

  Ok(path)
}
