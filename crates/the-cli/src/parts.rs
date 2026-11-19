//! `the parts ...`: the parts a recipe is made of, by slot and kind, as the library lists them.
//!
//! `ls` prints every part (or one slot's) with its version, and the kinds a slot reserves for a later phase.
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
use the::train::parts::{PARTS, PartInfo, RESERVED, Reserved, SLOTS};

use crate::Cli;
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
  /// List the parts, and the kinds each slot reserves for a later phase.
  Ls {
    /// Only this slot's parts.
    #[arg(long, value_name = "SLOT")]
    slot: Option<String>,
  },
  /// One part: its fields with their defaults, and what it needs of the dataset.
  Show {
    /// The part, as `SLOT.KIND`, such as `model.encoder`.
    part: String,
  },
}

/// What `ls --json` prints.
#[derive(Debug, Serialize)]
struct Listing {
  /// The slots, in the order the library lists them.
  slots: Vec<&'static str>,
  /// The parts that are built.
  parts: Vec<&'static PartInfo>,
  /// The kinds reserved for a later phase.
  reserved: Vec<&'static Reserved>,
}

/// Runs one `the parts` action and returns its exit status.
///
/// # Errors
///
/// A slot or part the library does not list, naming the ones it does.
pub fn run(cli: &Cli, args: &Args, _cancel: &Cancel) -> Result<ExitCode> {
  match &args.action {
    Action::Ls { slot } => ls(cli.json, slot.as_deref()),
    Action::Show { part } => show(cli.json, part),
  }
}

/// Prints the parts of `slot`, or of every slot.
///
/// # Errors
///
/// A slot name the library does not list.
fn ls(json: bool, slot: Option<&str>) -> Result<ExitCode> {
  if let Some(slot) = slot
    && !SLOTS.contains(&slot)
  {
    bail!("no slot is called `{slot}` (the slots are {})", SLOTS.join(", "));
  }

  let wanted = |name: &str| slot.is_none_or(|slot| slot == name);

  let listing = Listing {
    slots: SLOTS.iter().copied().filter(|name| wanted(name)).collect(),
    parts: PARTS.iter().filter(|part| wanted(part.slot)).collect(),
    reserved: RESERVED.iter().filter(|row| wanted(row.slot)).collect(),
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

  for row in &listing.reserved {
    anstream::println!("{:<10} {:<14} {:>3}  not built: {}", row.slot, row.kind, "-", row.phase);
  }

  Ok(ExitCode::SUCCESS)
}

/// Prints the part `name` (`SLOT.KIND`) with its fields.
///
/// # Errors
///
/// A name that is not `SLOT.KIND`, a slot or kind the library does not list, and a reserved kind, which names the
/// phase that builds it.
fn show(json: bool, name: &str) -> Result<ExitCode> {
  let Some((slot, kind)) = name.split_once('.') else {
    bail!("write the part as SLOT.KIND, such as `model.encoder`");
  };

  if !SLOTS.contains(&slot) {
    bail!("no slot is called `{slot}` (the slots are {})", SLOTS.join(", "));
  }

  let Some(part) = PARTS.iter().find(|part| part.slot == slot && part.kind == kind) else {
    if let Some(row) = RESERVED.iter().find(|row| row.slot == slot && row.kind == kind) {
      bail!("{slot}.{kind} is not built: {}", row.phase);
    }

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
    anstream::println!("needs: {}", part.requires.join(", "));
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
