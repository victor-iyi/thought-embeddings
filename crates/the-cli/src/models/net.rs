//! `the models pin` and `the models fetch`: the two actions that use the network, both the owner's to run.
//!
//! `pin` makes a few small requests (the revision, the tree, the header of each weight file) and prints the
//! registry's table for the model, or writes it into the registry with `--write`. `fetch` is the only command that
//! downloads: ranged, resumable, checked against the registry's sizes and hashes as bytes arrive.

use std::process::ExitCode;

use color_eyre::eyre::{Result, WrapErr as _};
use serde::Serialize;
use the::hub::{HubOptions, ModelState};
use the::store::{Cancel, Store};
use the::text::Shapes;

use super::{missing_line, registry};
use crate::output::{emit, human_bytes};

/// `the models pin NAME [--revision main] [--write]`.
#[derive(Debug, clap::Args)]
pub struct PinArgs {
  /// The model, by its name in the registry.
  #[arg(value_name = "MODEL")]
  name: String,
  /// The branch, tag or commit to resolve.
  #[arg(long, default_value = "main")]
  revision: String,
  /// Write the table into the workspace's registry, replacing the model's own, instead of printing it.
  #[arg(long)]
  write: bool,
}

/// `the models fetch NAME...`.
#[derive(Debug, clap::Args)]
pub struct FetchArgs {
  /// The models to download, by their names in the registry.
  #[arg(required = true, value_name = "MODEL")]
  names: Vec<String>,
}

/// What `pin --json` prints.
#[derive(Debug, Serialize)]
struct Pinned<'a> {
  /// The model.
  name: &'a str,
  /// The revision that was asked.
  revision: &'a str,
  /// The registry table, with every size and checksum filled in.
  block: &'a str,
  /// The registry file the table was written to, with `--write`.
  written: Option<String>,
}

/// Resolves `args.revision` of the model and prints or writes its table.
///
/// # Errors
///
/// The model is not in the registry, the Hub does not answer as expected, a weight file's header does not fit the
/// architecture the entry names, or the registry cannot be written.
pub fn pin(store: &Store, args: &PinArgs, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let registry = registry()?;
  let entry = registry.get(&args.name)?;

  let block = the::hub::pin(
    store,
    entry,
    &args.revision,
    &HubOptions::from_env(),
    Some(&Shapes),
    cancel,
  )?;

  let written = if args.write {
    let workspace = the::hub::registry::workspace()?;

    Some(the::hub::registry::write_entry(&workspace, &args.name, &block)?)
  } else {
    None
  };

  if json {
    emit(&Pinned {
      name: &args.name,
      revision: &args.revision,
      block: &block,
      written: written.as_ref().map(|path| path.display().to_string()),
    })?;

    return Ok(ExitCode::SUCCESS);
  }

  match written {
    Some(path) => anstream::println!("wrote {} into {}", args.name, path.display()),
    None => anstream::print!("{block}"),
  }

  Ok(ExitCode::SUCCESS)
}

/// What `fetch --json` prints: one state per model, in the order asked.
#[derive(Debug, Serialize)]
struct Fetched {
  /// What the store holds of each model after the download.
  models: Vec<ModelState>,
}

/// Downloads the files the store lacks of every model named.
///
/// # Errors
///
/// A name that is not in the registry (nothing is downloaded then), a file the registry has no checksum for, a
/// download that fails its size or checksum, and an interrupt, which leaves the partial files for a rerun.
pub fn fetch(store: &Store, args: &FetchArgs, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let registry = registry()?;
  let entries = args
    .names
    .iter()
    .map(|name| registry.get(name))
    .collect::<Result<Vec<_>, _>>()
    .wrap_err("nothing was downloaded")?;

  // The store is asked once: the plan is printed, then handed to the download.
  let plan = the::hub::status_many(store, &entries)?;

  for (entry, before) in entries.iter().zip(&plan) {
    if !before.complete() {
      anstream::eprintln!("{}: downloading {}", entry.name, human_bytes(before.missing_bytes()));
    }
  }

  let models = the::hub::fetch_planned(store, &entries, plan, &HubOptions::from_env(), cancel)?;

  if json {
    emit(&Fetched { models })?;

    return Ok(ExitCode::SUCCESS);
  }

  print_states(&models);

  Ok(ExitCode::SUCCESS)
}

/// Prints one line per model: that every file is in the store, or what is still missing.
pub(crate) fn print_states(models: &[ModelState]) {
  for state in models {
    if state.complete() {
      anstream::println!("{}: every file is in the store", state.name);
    } else {
      anstream::println!("{}: {}", state.name, missing_line(state));
    }
  }
}
