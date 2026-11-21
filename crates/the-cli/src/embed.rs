//! `the embed RUN`: the thought embeddings of a finished run, for one role of its fold or all of them.
//!
//! The run's inputs are rebuilt from its record and checked to make its key, its selected weights embed every reading
//! of its fold, and the rows asked for are printed as a summary or written to an `.npz` with the columns Verdict
//! reads (`embeddings`, `subject`, `task`, `content_id`, `n_words`) beside the unit and role of each row. The
//! embeddings are stored as an artifact, so asking again finds them.
//!
//! ```sh
//! the embed demo/base/demo/loso/S1/1 --role test --out test.npz
//! the verdict score --embeddings test.npz
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::ValueEnum;
use color_eyre::eyre::{Result, WrapErr as _, ensure, eyre};
use serde::Serialize;
use the::store::{Cancel, Key};
use the::train::Embedded;
use the::verdict::{NpzReadings, NpzWriter};
use the::view::Role;

use crate::Cli;
use crate::host::open_store;
use crate::output::emit;
use crate::train::compute_beside;

/// Which readings of the run's fold to embed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum RoleArg {
  /// The readings the model trained on.
  Train,
  /// The readings that selected the model.
  Validation,
  /// The held-out subject's readings that are scored.
  Test,
  /// Every role of the fold.
  All,
}

impl RoleArg {
  /// The roles this choice stands for.
  pub(crate) fn roles(self) -> Vec<Role> {
    match self {
      Self::Train => vec![Role::Train],
      Self::Validation => vec![Role::Validation],
      Self::Test => vec![Role::Test],
      Self::All => Role::ALL.to_vec(),
    }
  }
}

/// `the embed RUN [--role train|validation|test|all] [--device D] [--out FILE.npz]`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// The run: a key, a unique prefix, a name, `PLAN#index` or a `keep.<name>` pin. It must be finished.
  run: String,
  /// Which readings of the run's fold to embed.
  #[arg(long, value_enum, default_value_t = RoleArg::All)]
  role: RoleArg,
  /// The device that embeds [default: `THE_DEVICE`, else the first that answers].
  #[arg(long)]
  device: Option<String>,
  /// Write the rows to this `.npz`.
  #[arg(long, value_name = "FILE.npz")]
  out: Option<PathBuf>,
}

/// What `embed --json` prints.
#[derive(Debug, Serialize)]
struct Printed {
  /// The run's key.
  run: Key,
  /// The `train.embeddings` artifact the rows were read from or made into.
  embeddings: Key,
  /// Rows: one per reading.
  rows: usize,
  /// Values per row.
  dim: usize,
  /// How many rows each role has.
  roles: BTreeMap<String, usize>,
  /// The `.npz` written with `--out`.
  out: Option<PathBuf>,
}

/// Embeds the readings `args.role` names of the run `args.run` names.
///
/// # Errors
///
/// A run that is unknown or not finished, inputs in the store that are not the run's, a device or registry that
/// cannot be opened, and the errors of the model and of writing the file.
pub fn run(cli: &Cli, args: &Args, cancel: &Cancel) -> Result<ExitCode> {
  let store = open_store(cli)?;
  let key = the::runs::list::resolve(&store, &args.run)?;

  // The run is looked up while the device opens: a missing run is reported whatever the device says.
  let (compute, run) = compute_beside(&store, args.device.as_deref(), || {
    the::train::find_finished(&store, &key)?.ok_or_else(|| {
      eyre!("run {key} is not finished: its record is not in the store, so it has no weights to embed with")
    })
  })?;

  let embedded = the::train::embed_with_readings(&store, &run, &args.role.roles(), &compute, cancel)?;

  if let Some(out) = &args.out {
    write(out, &embedded)?;
  }

  let mut roles = BTreeMap::new();

  for role in &embedded.embeddings.roles {
    let name = role.map_or_else(|| "none".to_owned(), |role| format!("{role:?}").to_lowercase());

    *roles.entry(name).or_insert(0) += 1;
  }

  let printed = Printed {
    run: key,
    embeddings: embedded.embeddings.key,
    rows: embedded.embeddings.units.len(),
    dim: embedded.embeddings.dim,
    roles,
    out: args.out.clone(),
  };

  if cli.json {
    emit(&printed)?;

    return Ok(ExitCode::SUCCESS);
  }

  let counts: Vec<String> = printed
    .roles
    .iter()
    .map(|(role, count)| format!("{count} {role}"))
    .collect();

  anstream::println!(
    "{} embeddings of width {} for run {} ({}), artifact {}",
    printed.rows,
    printed.dim,
    the::runs::pins::id(&key),
    counts.join(", "),
    printed.embeddings
  );

  if let Some(out) = &printed.out {
    anstream::println!("wrote {}", out.display());
  }

  Ok(ExitCode::SUCCESS)
}

/// Writes `embedded` to `path` as an `.npz`: `embeddings` (rows by width, `f32`), the readings' columns Verdict
/// reads, and one row per reading of `unit` and `role` (the role's number in a fold, 255 for none).
///
/// The file is staged beside its final name and renamed into place, so a reader sees all of it or none.
///
/// # Errors
///
/// Embeddings and readings that disagree on the number of rows, and the file's errors.
fn write(path: &Path, embedded: &Embedded) -> Result<()> {
  let stored = &embedded.embeddings;
  let rows = stored.units.len();

  ensure!(
    stored.vectors.len() == rows * stored.dim && embedded.readings.readings.len() == rows,
    "the embeddings and their readings disagree on the number of rows"
  );

  let units: Vec<i64> = stored.units.iter().map(|&unit| i64::from(unit)).collect();
  let roles: Vec<u8> = stored
    .roles
    .iter()
    .map(|role| role.map_or(u8::MAX, |role: Role| role as u8))
    .collect();
  let shape = [rows as u64];

  NpzWriter::new()
    .array(
      NpzReadings::EMBEDDINGS,
      &[rows as u64, stored.dim as u64],
      &stored.vectors,
    )?
    .readings(&embedded.readings.readings)?
    .array("unit", &shape, &units)?
    .array("role", &shape, &roles)?
    .write(path)
    .wrap_err_with(|| format!("cannot write {}", path.display()))
}
