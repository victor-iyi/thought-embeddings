//! `the weights export`: a finished run's weights written to a file, in any of the four containers.
//!
//! What a container cannot hold is refused before the store is opened. The model is rebuilt from the run's record
//! on the device named (Flex unless `--device` says), its weights are written whole or not at all, and its card
//! (`<file name>.export.json`) goes beside the file.

use std::path::PathBuf;
use std::process::ExitCode;

use color_eyre::eyre::{Result, eyre};
use serde::Serialize;
use the::compute::DeviceSpec;
use the::nn::weights::{Format, Naming};
use the::store::{Cancel, Key};
use the::train::ExportOptions;

use crate::Cli;
use crate::closed::{closed, device};
use crate::host::open_store;
use crate::output::{emit, human_bytes, unfinished};
use crate::report::Hint as _;
use crate::train::compute;

/// `the weights export RUN --format bpk|safetensors|torch|onnx [--naming burn|torch] [--state] --out PATH`.
#[derive(Debug, clap::Args)]
pub struct ExportArgs {
  /// The run: a key, a unique prefix, a name, `PLAN#index` or a `keep.<name>` pin. It must be finished.
  run: String,
  /// The container: burnpack, safetensors, a `PyTorch` state dict or an ONNX graph (the thought encoder only).
  #[arg(long, value_parser = closed::<Format>())]
  format: Format,
  /// The tensor names, Burn's or `PyTorch`'s [default: `torch` for a `torch` file, else `burn`].
  #[arg(long, value_parser = closed::<Naming>())]
  naming: Option<Naming>,
  /// Also write the optimiser state; the weights are then those of the run's last state.
  #[arg(long)]
  state: bool,
  /// The file to write.
  #[arg(long, value_name = "FILE")]
  out: PathBuf,
  /// The device that rebuilds the model, as `the devices ls` names it [default: flex].
  #[arg(long, value_parser = device::<DeviceSpec>())]
  device: Option<DeviceSpec>,
}

/// What `export --json` prints.
#[derive(Debug, Serialize)]
struct Printed {
  /// The run's key.
  run: Key,
  /// The weight file.
  path: PathBuf,
  /// Its container.
  format: &'static str,
  /// The names its tensors carry.
  naming: &'static str,
  /// Which of the run's weights it holds: `selected` or `last`.
  weights: &'static str,
  /// The file's size in bytes.
  bytes: u64,
  /// The weights digest: the same for these weights in any container.
  digest: Key,
  /// Every file written, the weight file first.
  files: Vec<PathBuf>,
  /// What the file does not hold.
  left_out: Vec<String>,
}

/// Writes the weights of the run `args.run` names.
///
/// # Errors
///
/// A request the container cannot hold, a run that is unknown or not finished, a run with no last state for
/// `--state`, and the errors of rebuilding the model and writing the file.
pub fn export(cli: &Cli, args: &ExportArgs, cancel: &Cancel) -> Result<ExitCode> {
  let format = args.format;
  let naming = args.naming.unwrap_or(if format == Format::Torch {
    Naming::Torch
  } else {
    Naming::Burn
  });

  let options = ExportOptions {
    format,
    naming,
    state: args.state,
    ..ExportOptions::default()
  };

  // The container's limits first: a refused request opens no store.
  the::train::export::check(&options)?;

  let store = open_store(cli)?;
  let key = the::runs::list::resolve(&store, &args.run)?;
  let run = the::train::find_finished(&store, &key)?
    .ok_or_else(|| eyre!("run {key} is not finished: its record is not in the store, so it has no weights to export"))
    .hint(unfinished(&key))?;

  let compute = compute(&store, Some(args.device.unwrap_or(DeviceSpec::FLEX)))?;
  let report = the::train::export(&store, &run, &args.out, &options, &compute, cancel)?;

  let printed = Printed {
    run: key,
    path: report.path,
    format: report.format.name(),
    naming: report.naming.name(),
    weights: report.weights.name(),
    bytes: report.bytes,
    digest: report.digest,
    files: report.files,
    left_out: report.left_out,
  };

  if cli.json {
    emit(&printed)?;

    return Ok(ExitCode::SUCCESS);
  }

  anstream::println!(
    "wrote {} ({}, {} names, {} weights, {})",
    printed.path.display(),
    printed.format,
    printed.naming,
    printed.weights,
    human_bytes(printed.bytes)
  );
  anstream::println!("weights digest {}", printed.digest);

  for line in &printed.left_out {
    anstream::println!("not held: {line}");
  }

  Ok(ExitCode::SUCCESS)
}
