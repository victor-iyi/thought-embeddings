//! Writes one module's weights in every container (`.bpk`, safetensors with Burn and `PyTorch` names, `.pt`) into a
//! temporary folder, reads each back into a fresh module, and prints its size, what applied and whether the weights
//! digest survived; then each container's limits.

use burn::module::Module;
use the_compute::{Compute, DeviceSpec, Settings};
use the_nn::blocks::{AttentivePool, RotaryStack};
use the_nn::config::StackConfig;
use the_nn::init::{by_role, fill};
use the_nn::weights::{Format, LoadOptions, Naming, SaveOptions, digest, load, save};

/// The default temporal stack and a pool over it: the shared blocks of the encoder.
#[derive(Module, Debug)]
struct Net {
  /// The stack.
  temporal: RotaryStack,
  /// The pool over its tokens.
  pool: AttentivePool,
}

/// The module at Burn's zeros and ones, ready to take weights.
fn net(device: &burn::tensor::Device) -> Result<Net, the_nn::error::NnError> {
  let config = StackConfig::temporal();

  Ok(Net {
    temporal: RotaryStack::new(&config, 0.1, 0, device)?,
    pool: AttentivePool::new(config.width as usize, device),
  })
}

/// Saves and loads the module in every container and prints one row each.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let tuning = tempfile::tempdir()?;
  let compute = Compute::resolve(Some(DeviceSpec::FLEX), &Settings::in_dir(tuning.path()))?;
  let scratch = tempfile::tempdir()?;
  let model = fill(net(compute.device())?, 0, &by_role)?;
  let want = digest(&model)?;

  println!("weights digest: {}", want.to_hex());
  println!(
    "{:<12} {:<7} {:<18} {:>9} {:>8} {:>8} {:>7}  digest",
    "format", "naming", "file", "bytes", "applied", "missing", "unused"
  );

  let cases = [
    (Format::Bpk, Naming::Burn),
    (Format::Safetensors, Naming::Burn),
    (Format::Safetensors, Naming::Torch),
    (Format::Torch, Naming::Torch),
  ];

  for (format, naming) in cases {
    let folder = scratch.path().join(format!("{}-{}", format.name(), naming.name()));
    let file = format!("net.{}", format.extension());
    let options = SaveOptions {
      naming,
      ..SaveOptions::default()
    };
    let saved = save(&model, None, &folder.join(&file), format, &options)?;
    let (loaded, report) = load(
      net(compute.device())?,
      &folder.join(&file),
      &LoadOptions::default(),
      &compute,
    )?;
    let same = if digest(&loaded)? == want { "same" } else { "DIFFERS" };

    println!(
      "{:<12} {:<7} {:<18} {:>9} {:>8} {:>8} {:>7}  {same}",
      format.name(),
      naming.name(),
      file,
      saved.files[0].bytes,
      report.applied.len(),
      report.missing.len(),
      report.unused.len(),
    );
  }

  println!();
  for format in Format::ALL {
    println!("{:<12} {}", format.name(), format.limits());
  }

  Ok(())
}
