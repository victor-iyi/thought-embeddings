//! `the models add` and `the models verify`: files already on disk become the same artifacts a download makes, and
//! stored files are hashed again. No network.

use std::path::PathBuf;
use std::process::ExitCode;

use color_eyre::eyre::Result;
use serde::Serialize;
use the::hub::ModelState;
use the::store::{Cancel, Key, Store};

use super::{missing_line, outcome, registry};
use crate::output::emit;

/// `the models add NAME (--from DIR | --glove FILE --license ID)`.
#[derive(Debug, clap::Args)]
#[command(group = clap::ArgGroup::new("source").required(true).args(["from", "glove"]))]
pub struct AddArgs {
  /// The model: a name in the registry with `--from`, the name of the new table with `--glove`.
  name: String,
  /// A folder that holds the files the registry lists, under the same relative paths.
  #[arg(long, value_name = "DIR", conflicts_with = "license")]
  from: Option<PathBuf>,
  /// A `GloVe` text file to convert once into a static table.
  #[arg(long, value_name = "FILE", requires = "license")]
  glove: Option<PathBuf>,
  /// The table's licence, as an SPDX identifier.
  #[arg(long, value_name = "ID", requires = "glove")]
  license: Option<String>,
}

/// `the models verify NAME`.
#[derive(Debug, clap::Args)]
pub struct VerifyArgs {
  /// The model, by its name in the registry.
  #[arg(value_name = "MODEL")]
  name: String,
}

/// What `add --glove --json` prints.
#[derive(Debug, Serialize)]
struct Converted {
  /// The table's name.
  name: String,
  /// The `text.static` artifact's key.
  key: Key,
  /// `created` when it was made now, `hit` when the store held it.
  outcome: String,
}

/// Imports the files of a registry entry from a folder, or converts a `GloVe` file.
///
/// # Errors
///
/// The model is not in the registry, a file is missing from the folder or is not the one the registry names, or the
/// `GloVe` file does not read.
pub fn add(store: &Store, args: &AddArgs, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  if let (Some(file), Some(license)) = (&args.glove, &args.license) {
    let stored = the::text::glove(store, &args.name, file, license, cancel)?;

    if json {
      emit(&Converted {
        name: args.name.clone(),
        key: stored.artifact.key(),
        outcome: outcome(stored.outcome),
      })?;
    } else {
      anstream::println!(
        "{}: static table {} ({})",
        args.name,
        stored.artifact.key(),
        outcome(stored.outcome)
      );
    }

    return Ok(ExitCode::SUCCESS);
  }

  let registry = registry()?;
  let entry = registry.get(&args.name)?;
  let folder = args.from.as_deref().unwrap_or_else(|| std::path::Path::new("."));

  let state = the::hub::add(store, entry, folder, cancel)?;

  report(&state, json)
}

/// Hashes every stored file of the model again and compares it with the registry.
///
/// # Errors
///
/// The model is not in the registry, a file of it is not in the store (the message names the fetch command), or a
/// stored file is not what the registry names.
pub fn verify(store: &Store, args: &VerifyArgs, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let registry = registry()?;
  let entry = registry.get(&args.name)?;

  let state = the::hub::verify(store, entry, cancel)?;

  state.require_complete()?;

  if json {
    emit(&state)?;

    return Ok(ExitCode::SUCCESS);
  }

  anstream::println!(
    "{}: {} file(s) hashed again and match the registry",
    state.name,
    state.files.len()
  );

  Ok(ExitCode::SUCCESS)
}

/// Prints what the store holds of a model after an import.
///
/// # Errors
///
/// The output cannot be written.
fn report(state: &ModelState, json: bool) -> Result<ExitCode> {
  if json {
    emit(state)?;

    return Ok(ExitCode::SUCCESS);
  }

  if state.complete() {
    anstream::println!("{}: every file is in the store", state.name);
  } else {
    anstream::println!("{}: {}", state.name, missing_line(state));
  }

  Ok(ExitCode::SUCCESS)
}
