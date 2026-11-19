//! `the weights formats` and `the weights inspect`: what the containers can do, and what a file holds. No store.

use std::path::PathBuf;
use std::process::ExitCode;

use color_eyre::eyre::{Result, WrapErr as _};
use serde::Serialize;
use the::nn::weights::{Format, describe};

use crate::output::{emit, human_bytes};

/// `the weights inspect FILE`.
#[derive(Debug, clap::Args)]
pub struct InspectArgs {
  /// A weight file: burnpack, safetensors, a `PyTorch` archive or an ONNX graph.
  file: PathBuf,
}

/// One container, as `formats` prints it.
#[derive(Debug, Serialize)]
struct Row {
  /// Its name.
  name: &'static str,
  /// Its file extension.
  extension: &'static str,
  /// Whether a module's weights are read from it.
  read: bool,
  /// Whether a module's weights are written to it.
  write: bool,
  /// The tensor names it can carry.
  namings: Vec<&'static str>,
  /// What it cannot carry.
  limits: &'static str,
}

/// Prints the four containers.
///
/// # Errors
///
/// The output cannot be written.
pub fn formats(json: bool) -> Result<ExitCode> {
  let rows: Vec<Row> = Format::ALL
    .iter()
    .map(|&format| Row {
      name: format.name(),
      extension: format.extension(),
      read: format != Format::Onnx,
      write: true,
      namings: format.namings().iter().map(|naming| naming.name()).collect(),
      limits: format.limits(),
    })
    .collect();

  if json {
    emit(&rows)?;

    return Ok(ExitCode::SUCCESS);
  }

  anstream::println!(
    "{:<12} {:<12} {:<5} {:<6} {:<12} limits",
    "format",
    "ext",
    "read",
    "write",
    "names"
  );

  for row in &rows {
    anstream::println!(
      "{:<12} {:<12} {:<5} {:<6} {:<12} {}",
      row.name,
      row.extension,
      if row.read { "yes" } else { "no" },
      if row.write { "yes" } else { "no" },
      row.namings.join(","),
      row.limits
    );
  }

  Ok(ExitCode::SUCCESS)
}

/// Prints what the file at `args.file` holds.
///
/// # Errors
///
/// The file is unreadable, is none of the four containers, or is malformed.
pub fn inspect(args: &InspectArgs, json: bool) -> Result<ExitCode> {
  let contents =
    the::formats::inspect(&args.file).wrap_err_with(|| format!("cannot inspect {}", args.file.display()))?;

  if json {
    emit(&describe(&contents))?;

    return Ok(ExitCode::SUCCESS);
  }

  let bytes: u64 = contents.tensors.iter().map(|tensor| tensor.len).sum();

  anstream::println!(
    "{}: {}, {} tensor(s), {}",
    args.file.display(),
    Format::of(contents.format).name(),
    contents.tensors.len(),
    human_bytes(bytes)
  );

  for tensor in &contents.tensors {
    anstream::println!("  {:<56} {:<6} {:?}", tensor.name, tensor.dtype, tensor.shape);
  }

  for (key, value) in &contents.metadata {
    anstream::println!("  {key} = {value}");
  }

  if let Some(graph) = &contents.graph {
    anstream::println!(
      "  graph {}: opset {}, {} node(s), {} initializer(s)",
      graph.name,
      graph.opset,
      graph.nodes,
      graph.initializers
    );
  }

  for entry in &contents.entries {
    anstream::println!("  entry {} ({})", entry.name, human_bytes(entry.len));
  }

  Ok(ExitCode::SUCCESS)
}
