//! `the parts ...`: the parts a recipe is made of, by slot and kind, as the library lists them.
//!
//! `ls` prints every part (or one slot's) with its version.
//! `show SLOT.KIND` prints one part with its fields, their defaults and what each means.
//!
//! ```sh
//! the parts ls --slot sampler
//! the parts show model.encoder
//! ```

use std::process::ExitCode;

use clap::Subcommand;
use color_eyre::eyre::{Result, bail};
use serde::Serialize;
use the::store::Cancel;
use the::train::parts::{PARTS, PartInfo, Slot};

use crate::Cli;
use crate::closed::closed;
use crate::output::emit;

/// The arguments of `the parts`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// What to read.
  #[command(subcommand)]
  action: Action,
}

/// The `the parts` actions.
#[derive(Debug, Subcommand)]
enum Action {
  /// List the parts, by slot and kind.
  #[command(after_long_help = examples!("the parts ls", "the parts ls --slot model"))]
  Ls {
    /// Only this slot's parts.
    #[arg(long, value_name = "SLOT", value_parser = closed::<Slot>())]
    slot: Option<Slot>,
  },
  /// Show one part: its fields with their defaults, and what it needs of the dataset.
  #[command(after_long_help = examples!("the parts show model.encoder", "the --json parts show model.encoder"))]
  Show {
    /// The part, as `SLOT.KIND`, such as `model.encoder`.
    part: String,
  },
}

/// What `ls --json` prints.
#[derive(Debug, Serialize)]
struct Listing {
  /// The slots, in the order the library lists them.
  slots: Vec<Slot>,
  /// The parts.
  parts: Vec<&'static PartInfo>,
}

/// Runs one `the parts` action and returns its exit status.
///
/// # Errors
///
/// A slot or part the library does not list, naming the ones it does.
pub fn run(cli: &Cli, args: &Args, _cancel: &Cancel) -> Result<ExitCode> {
  match &args.action {
    Action::Ls { slot } => ls(cli.json, *slot),
    Action::Show { part } => show(cli.json, part),
  }
}

/// The slot `name` names.
///
/// # Errors
///
/// A name that is not a slot, naming the slots.
fn slot_named(name: &str) -> Result<Slot> {
  Slot::from_name(name)
    .ok_or_else(|| color_eyre::eyre::eyre!("no slot is called `{name}` (the slots are {})", Slot::NAMES.join(", ")))
}

/// Prints the parts of `slot`, or of every slot.
///
/// # Errors
///
/// The JSON listing cannot be written.
fn ls(json: bool, slot: Option<Slot>) -> Result<ExitCode> {
  let wanted = |name: Slot| slot.is_none_or(|slot| slot == name);

  let listing = Listing {
    slots: Slot::ALL.into_iter().filter(|&name| wanted(name)).collect(),
    parts: PARTS.iter().filter(|part| wanted(part.slot)).collect(),
  };

  if json {
    emit(&listing)?;

    return Ok(ExitCode::SUCCESS);
  }

  anstream::println!("{:<10} {:<14} {:>3}  summary", "slot", "kind", "ver");

  for part in &listing.parts {
    anstream::println!(
      "{:<10} {:<14} {:>3}  {}",
      part.slot,
      part.kind,
      part.version,
      part.summary
    );
  }

  Ok(ExitCode::SUCCESS)
}

/// Prints the part `name` (`SLOT.KIND`) with its fields.
///
/// # Errors
///
/// A name that is not `SLOT.KIND`, and a slot or kind the library does not list.
fn show(json: bool, name: &str) -> Result<ExitCode> {
  let Some((slot, kind)) = name.split_once('.') else {
    bail!("write the part as SLOT.KIND, such as `model.encoder`");
  };

  let slot = slot_named(slot)?;

  let Some(part) = PARTS.iter().find(|part| part.slot == slot && part.kind == kind) else {
    let known: Vec<&str> = the::train::parts::of_slot(slot).iter().map(|part| part.kind).collect();

    bail!(
      "{slot}: no part is called `{kind}` (the parts are {})",
      known.join(", ")
    );
  };

  if json {
    emit(part)?;

    return Ok(ExitCode::SUCCESS);
  }

  anstream::println!("{}.{} (version {})", part.slot, part.kind, part.version);
  anstream::println!("{}", part.summary);

  if part.requires.is_empty() {
    anstream::println!("needs nothing of the dataset");
  } else {
    anstream::println!("needs: {}", part.requires);
  }

  for field in part.fields {
    anstream::println!(
      "  {:<22} {:<14} default {:<10} {}",
      field.name,
      field.kind,
      field.default,
      field.doc
    );
  }

  Ok(ExitCode::SUCCESS)
}
