//! `the weights ...`: the weight containers, what a file holds, a finished run's weights written to a file, and a
//! file read into a model.
//!
//! - `formats` prints the four containers: what each reads and writes, which tensor names it holds and its limits.
//! - `inspect FILE` reads a header (never the tensors) and prints the container, tensors, metadata and graph.
//! - `export RUN` writes a finished run's selected weights, or with `--state` its last state's weights and the
//!   optimiser state that belongs to them. A file is written whole or not at all, with its card beside it.
//! - `import FILE` loads a `PyTorch` or safetensors checkpoint into the model a recipe builds over a dataset's
//!   montage, and reports what applied, what was missing and what was left over. With `--check FILE.npz --held-out
//!   SUBJECT` the model then embeds that fold and each unit is compared with the file's.
//!
//! ```sh
//! the weights formats
//! the weights inspect model.safetensors
//! the weights export demo/base/demo/loso/S1/1 --format safetensors --out base.safetensors
//! the weights import base.safetensors --from safetensors --model encoder --recipe RECIPE.toml --dataset zuco1 \
//!   --out base.bpk
//! ```

mod check;
mod export;
mod formats;
mod import;

use std::process::ExitCode;

use clap::Subcommand;
use color_eyre::eyre::Result;
use the::store::Cancel;

use crate::Cli;

/// The arguments of `the weights`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// What to do with weights.
  #[command(subcommand)]
  action: Action,
}

/// The `the weights` actions.
#[derive(Debug, Subcommand)]
enum Action {
  /// The four weight containers: what each can read and write, its tensor names and its limits.
  Formats,
  /// What a weight file holds: container, tensors, metadata, graph. Reads the header only.
  Inspect(formats::InspectArgs),
  /// Write a finished run's weights to a file.
  Export(export::ExportArgs),
  /// Load a checkpoint into the model a recipe builds, and report what applied.
  Import(import::ImportArgs),
}

/// Runs one `the weights` action and returns its exit status.
///
/// # Errors
///
/// The store, run, recipe or device cannot be opened, the container refuses what was asked, or a file does not read.
pub fn run(cli: &Cli, args: &Args, cancel: &Cancel) -> Result<ExitCode> {
  match &args.action {
    Action::Formats => formats::formats(cli.json),
    Action::Inspect(args) => formats::inspect(args, cli.json),
    Action::Export(args) => export::export(cli, args, cancel),
    Action::Import(args) => import::import(cli, args, cancel),
  }
}
