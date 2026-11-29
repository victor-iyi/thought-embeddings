//! `the models ls` and `the models show`: the registry, and what the store holds of each entry. No network.

use std::process::ExitCode;

use color_eyre::eyre::Result;
use serde::Serialize;
use the::hub::source::{ModelEntry, Status};
use the::hub::{ModelState, fetch};
use the::store::Store;

use super::{missing_line, registry};
use crate::closed::closed;
use crate::output::{emit, human_bytes};

/// `the models ls [--status S]`.
#[derive(Debug, clap::Args)]
pub struct LsArgs {
  /// Only the models with this status: named and pinned to a commit (`candidate`), pinned file by file (`pinned`),
  /// or pinned with outputs that agree with the reference implementation (`verified`).
  #[arg(long, value_parser = closed::<Status>())]
  status: Option<Status>,
}

/// `the models show NAME`.
#[derive(Debug, clap::Args)]
pub struct ShowArgs {
  /// The model, by its name in the registry.
  #[arg(value_name = "MODEL")]
  name: String,
}

/// One registry entry and what the store holds of it, as `ls` prints it.
#[derive(Debug, Serialize)]
struct Row {
  /// The entry's name.
  name: String,
  /// How far the entry has been checked.
  status: Status,
  /// What it is used for.
  role: the::hub::source::Role,
  /// Its licence, as an SPDX identifier.
  license: String,
  /// Its size in bytes: every file the registry lists.
  bytes: u64,
  /// How many files it lists.
  files: usize,
  /// Whether every file is in the store.
  fetched: bool,
  /// How many files the store lacks.
  missing: usize,
  /// The size of what it lacks.
  missing_bytes: u64,
}

/// `entry`, with what `state` says the store holds.
fn row(entry: &ModelEntry, state: &ModelState) -> Row {
  Row {
    name: entry.name.clone(),
    status: entry.status,
    role: entry.role,
    license: entry.card.license.clone(),
    bytes: entry.source.total_bytes(),
    files: entry.source.files.len(),
    fetched: state.complete(),
    missing: state.missing(),
    missing_bytes: state.missing_bytes(),
  }
}

/// Prints the registry's entries, filtered by status.
///
/// # Errors
///
/// The registry does not read, or the store's keys cannot be made.
pub fn ls(store: &Store, args: &LsArgs, json: bool) -> Result<ExitCode> {
  let registry = registry()?;
  let wanted = args.status;
  let mut rows = Vec::new();

  for entry in registry
    .entries()
    .iter()
    .filter(|entry| wanted.is_none_or(|status| entry.status == status))
  {
    rows.push(row(entry, &fetch::status(store, entry)?));
  }

  if json {
    emit(&rows)?;

    return Ok(ExitCode::SUCCESS);
  }

  anstream::println!(
    "{:<22} {:<10} {:<16} {:<14} {:>10}  files",
    "model",
    "status",
    "role",
    "license",
    "size"
  );

  for row in &rows {
    let held = if row.fetched {
      "in the store".to_owned()
    } else {
      format!("{} of {} missing", row.missing, row.files)
    };

    anstream::println!(
      "{:<22} {:<10} {:<16} {:<14} {:>10}  {held}",
      row.name,
      row.status,
      row.role,
      row.license,
      human_bytes(row.bytes),
    );
  }

  Ok(ExitCode::SUCCESS)
}

/// What `show --json` prints: the entry, and what the store holds of it.
#[derive(Debug, Serialize)]
struct Shown<'a> {
  /// The registry's entry.
  entry: &'a ModelEntry,
  /// Its files, each with its key and whether the store holds it.
  state: ModelState,
}

/// Prints one entry in full.
///
/// # Errors
///
/// The registry does not read, or has no such model.
pub fn show(store: &Store, args: &ShowArgs, json: bool) -> Result<ExitCode> {
  let registry = registry()?;
  let entry = registry.get(&args.name)?;
  let state = fetch::status(store, entry)?;

  if json {
    emit(&Shown { entry, state })?;

    return Ok(ExitCode::SUCCESS);
  }

  let source = &entry.source;

  anstream::println!("{} ({:?}, {:?})", entry.name, entry.status, entry.role);
  anstream::println!("repository {} at {}", source.repo, source.revision);
  anstream::println!("endpoint {}", source.endpoint);
  anstream::println!(
    "licence {} ({}){}",
    entry.card.license,
    entry.card.license_class,
    if entry.card.gated { ", gated" } else { "" }
  );
  anstream::println!("spec {:?}", entry.spec);

  for file in &state.files {
    anstream::println!(
      "  {:<28} {:>10}  {}",
      file.path,
      human_bytes(file.bytes),
      if file.present { "in the store" } else { "missing" }
    );
  }

  if state.complete() {
    anstream::println!("every file is in the store");
  } else {
    anstream::println!("{}: {}", missing_line(&state), state.fetch_command());
  }

  Ok(ExitCode::SUCCESS)
}
