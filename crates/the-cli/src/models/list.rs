//! `the models ls` and `the models show`: the registry, and what the store holds of each entry. No network.

use std::process::ExitCode;

use clap::ValueEnum;
use color_eyre::eyre::Result;
use serde::Serialize;
use the::hub::source::{ModelEntry, Status};
use the::hub::{ModelState, fetch};
use the::store::Store;

use super::{missing_line, registry};
use crate::output::{emit, human_bytes};

/// The registry statuses `--status` filters on.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum StatusArg {
  /// Named and pinned to a commit, not yet pinned file by file.
  Candidate,
  /// Pinned, with the size and checksum of each file.
  Pinned,
  /// Pinned, and its outputs agree with the reference implementation.
  Verified,
}

impl From<StatusArg> for Status {
  fn from(status: StatusArg) -> Self {
    match status {
      StatusArg::Candidate => Self::Candidate,
      StatusArg::Pinned => Self::Pinned,
      StatusArg::Verified => Self::Verified,
    }
  }
}

/// `the models ls [--status S]`.
#[derive(Debug, clap::Args)]
pub struct LsArgs {
  /// Only the models with this status.
  #[arg(long, value_enum)]
  status: Option<StatusArg>,
}

/// `the models show NAME`.
#[derive(Debug, clap::Args)]
pub struct ShowArgs {
  /// The model, by its name in the registry.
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

/// The name `value` has in every document: its serialised form, such as `text-encoder`.
fn name_of<T: Serialize>(value: &T) -> String {
  serde_json::to_value(value)
    .ok()
    .and_then(|name| name.as_str().map(str::to_owned))
    .unwrap_or_default()
}

/// Prints the registry's entries, filtered by status.
///
/// # Errors
///
/// The registry does not read, or the store's keys cannot be made.
pub fn ls(store: &Store, args: &LsArgs, json: bool) -> Result<ExitCode> {
  let registry = registry()?;
  let wanted: Option<Status> = args.status.map(Status::from);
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
      name_of(&row.status),
      name_of(&row.role),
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

#[cfg(test)]
mod tests {
  use clap::ValueEnum as _;
  use the::hub::source::Status;

  use super::StatusArg;

  #[test]
  fn every_status_the_library_lists_is_one_the_flag_takes_by_its_name() {
    assert_eq!(StatusArg::value_variants().len(), Status::ALL.len());

    for status in Status::ALL {
      assert_eq!(StatusArg::from_str(status.name(), false).map(Status::from), Ok(status));
    }
  }
}
