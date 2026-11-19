//! The `weights` suite: the cost of an export: every weight format, written and read, and the digest.
//!
//! | Benchmarks | What one iteration does | The rate counts |
//! |---|---|---|
//! | `bpk/write` | saves the thought encoder as a burnpack file with its sidecar, into an empty folder | bytes of the weight file |
//! | `bpk/read` | loads that file into a fresh encoder | bytes of the weight file |
//! | `safetensors/write` | saves it as safetensors with Burn's names | bytes of the weight file |
//! | `safetensors/read` | loads that file into a fresh encoder | bytes of the weight file |
//! | `torch/write` | saves it as a PyTorch state dict with PyTorch's names and layouts | bytes of the weight file |
//! | `torch/read` | loads that file into a fresh encoder | bytes of the weight file |
//! | `digest/model` | reads every tensor back from the device and hashes them | bytes of weights |
//!
//! The model is the default thought encoder in a full run, and a few-parameter one in a quick run. Before a write
//! is timed it is checked: the digest the save reports is the model's. Before a read is timed the file is loaded once
//! and its digest checked against the model's, so no format is measured on a file that loses a weight. A fresh
//! encoder for each read is made before the clock starts. The ONNX export is not here: it writes a graph of the
//! encoder, which no weight file is read back from.

use std::path::Path;

use the::compute::Compute;
use the::nn::config::ModelConfig;
use the::nn::model::Model;
use the::nn::weights::{self, Format, LoadOptions, Naming, SaveOptions};
use the::store::Key;

use super::compute::device;
use super::lazily;
use super::nn::step::{SEED, Sizes};
use crate::error::{BenchError, check};
use crate::suite::Suite;

/// The formats, each with the names its files carry.
const FORMATS: [(&str, Format, Naming); 3] = [
  ("bpk", Format::Bpk, Naming::Burn),
  ("safetensors", Format::Safetensors, Naming::Burn),
  ("torch", Format::Torch, Naming::Torch),
];

/// A model, and the digest of its weights.
struct Subject {
  /// The sizes it was built at.
  sizes: Sizes,
  /// The model.
  model: Model,
  /// Its weights digest.
  digest: Key,
}

impl Subject {
  /// The model of `sizes` on `compute`, with its weights as `SEED` makes them.
  fn build(compute: &Compute, sizes: &Sizes) -> Result<Model, BenchError> {
    let config = ModelConfig::Encoder(sizes.config.clone());

    Model::build(&config, &sizes.montage()?, sizes.rate_hz, sizes.text_dim, SEED, compute).map_err(BenchError::other)
  }

  /// The subject of `sizes` on `compute`.
  fn make(compute: &Compute, sizes: &Sizes) -> Result<Self, BenchError> {
    let model = Self::build(compute, sizes)?;
    let digest = weights::digest(&model).map_err(BenchError::other)?;

    Ok(Self {
      sizes: sizes.clone(),
      model,
      digest,
    })
  }
}

/// The options a save of `naming` takes.
fn options(naming: Naming) -> SaveOptions {
  SaveOptions {
    naming,
    ..SaveOptions::default()
  }
}

/// The size of the file at `path`, in bytes.
fn size(path: &Path) -> Result<u64, BenchError> {
  std::fs::metadata(path)
    .map(|meta| meta.len())
    .map_err(BenchError::other)
}

/// Runs the weights suite.
///
/// # Errors
///
/// [`BenchError::Other`] when the device does not resolve or a model cannot be made, [`BenchError::Check`] when a
/// file does not hold the weights it was written from, and [`BenchError::Benchmark`] if a benchmark fails.
///
/// # Examples
///
/// ```
/// use the_bench::{BenchError, Options};
///
/// // Only the digest, on the quick encoder.
/// let options = Options { filters: vec!["digest/".to_owned()], ..Options::quick() };
/// let run = the_bench::run("weights", the_bench::suites::weights, &options)?;
///
/// let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();
/// assert_eq!(names, ["digest/model"]);
/// # Ok::<(), BenchError>(())
/// ```
pub fn weights(suite: &mut Suite) -> Result<(), BenchError> {
  let compute = device::shared(suite)?;
  let sizes = Sizes::of(suite.quick());
  let mut subject = None;

  for (name, format, naming) in FORMATS {
    let file = format!("model.{}", format.extension());

    suite.bench(&format!("{name}/write"), |b| {
      let subject = lazily(&mut subject, || Subject::make(compute, &sizes))?;
      let scratch = b.scratch().clone();

      // One write first, for the size of the file and the digest the save reports.
      let folder = scratch.dir()?;
      let saved = weights::save(
        &subject.model,
        None,
        &folder.path().join(&file),
        format,
        &options(naming),
      )
      .map_err(BenchError::other)?;

      check(
        saved.digest == subject.digest,
        "a save reports the digest of the model's weights",
      )?;
      b.throughput_bytes(size(&folder.path().join(&file))?);

      b.try_iter_with_setup(
        || scratch.dir(),
        |folder| {
          weights::save(
            &subject.model,
            None,
            &folder.path().join(&file),
            format,
            &options(naming),
          )
          .map_err(BenchError::other)?;

          Ok(folder)
        },
      )
    })?;

    suite.bench(&format!("{name}/read"), |b| {
      let subject = lazily(&mut subject, || Subject::make(compute, &sizes))?;
      let folder = b.scratch_dir()?;
      let path = folder.path().join(&file);

      weights::save(&subject.model, None, &path, format, &options(naming)).map_err(BenchError::other)?;
      b.throughput_bytes(size(&path)?);

      // The file, read once, must hold what was written.
      let (loaded, report) = weights::load(
        Subject::build(compute, &subject.sizes)?,
        &path,
        &LoadOptions::default(),
        compute,
      )
      .map_err(BenchError::other)?;

      check(report.missing.is_empty(), "every tensor of the model is in the file")?;
      check(
        weights::digest(&loaded).map_err(BenchError::other)? == subject.digest,
        "the file holds the weights it was written from",
      )?;

      b.try_iter_with_setup(
        || Subject::build(compute, &subject.sizes),
        |model| {
          let (loaded, _) = weights::load(model, &path, &LoadOptions::default(), compute).map_err(BenchError::other)?;

          Ok(loaded)
        },
      )
    })?;
  }

  suite.bench("digest/model", |b| {
    let subject = lazily(&mut subject, || Subject::make(compute, &sizes))?;
    let parameters = subject.sizes.config.with_text(subject.sizes.text_dim as u64);

    b.throughput_bytes(the::nn::cost::ClosedForm::params(&parameters) * 4);

    b.try_iter(|| {
      let digest = weights::digest(&subject.model).map_err(BenchError::other)?;

      check(digest == subject.digest, "the digest of a model does not change")?;

      Ok(digest)
    })
  })?;

  if subject.is_some() {
    suite.note(device::describe(compute));
  }

  Ok(())
}

#[cfg(test)]
mod tests;
