//! `the store ...`: inspect and maintain the content-addressed store.
//!
//! Every action is a thin layer over one [`Store`] method. With `--json`, each prints one JSON document on stdout.
//!
//! - `verify` checks artifacts on every core. It checks every one, then exits with status 1 if any failed. An
//!   interrupt stops it starting more: the rows it finished are printed and it exits with status 130.
//! - `gc` only reports, unless `--apply` is given. An interrupt stops it before its next removal: what was removed
//!   stays removed, a rerun collects the rest, and it exits with status 130.
//! - Where a command takes a key, the first four or more characters of one do, as long as they name a single
//!   artifact ([`KeyArg`]).
//!
//! ```sh
//! the store status
//! the store verify --force            # hash every file, ignoring stamps
//! the store verify 5d32da198dc0       # one artifact, named by the start of its key
//! the store pin zuco1-l2 <key>        # keep an artifact (and its inputs) through gc
//! the store gc --apply                # remove what no pin reaches
//! the --remote /mnt/drive/the store push
//! ```

mod gc;
mod key;
mod verify;

use std::collections::BTreeMap;
use std::process::ExitCode;

use clap::Subcommand;
use color_eyre::eyre::{Result, ensure};
use serde::Serialize;
use the::store::{Cancel, Key, Store};

use self::gc::gc;
pub use self::key::KeyArg;
use self::verify::verify_all;
use crate::host::INTERRUPTED;
use crate::output::{emit, human_bytes};

// `Duration::from_hours` panics past this; a bound in the parser turns a typo into a usage error instead of a crash.
/// The largest `--staging-hours` accepted: the most hours a [`Duration`] can hold.
///
/// [`Duration`]: std::time::Duration
const MAX_STAGING_HOURS: u64 = u64::MAX / 3600;

/// The `the store` actions and their options.
#[derive(Debug, Subcommand)]
pub enum Action {
  /// Count the artifacts, bytes, pins, stale staging, quarantine and the remote tier.
  #[command(after_long_help = examples!("the store status", "the --remote /mnt/tier store status"))]
  Status,
  /// List every artifact with its kind, size and key.
  #[command(after_long_help = examples!("the store ls", "the --json store ls"))]
  Ls,
  /// Verify one artifact (or all) against its manifest; exits non-zero if any failed, after checking the rest.
  #[command(after_long_help = examples!("the store verify", "the store verify 3f2a9c1e --force"))]
  Verify {
    /// The artifact's key, or the first characters of it; all artifacts when omitted.
    key: Option<KeyArg>,
    /// Hash every file even when its stamp says it is unchanged.
    #[arg(long)]
    force: bool,
  },
  /// Pin an artifact so garbage collection keeps it and its inputs.
  #[command(after_long_help = examples!("the store pin keep.zuco1 3f2a9c1e"))]
  Pin {
    /// The pin's name: letters, digits, '-', '_' and '.'.
    name: String,
    /// The artifact's key, or the first characters of it.
    key: KeyArg,
  },
  /// Remove a pin.
  #[command(after_long_help = examples!("the store unpin keep.zuco1"))]
  Unpin {
    /// The pin's name.
    name: String,
  },
  /// List the pins.
  #[command(after_long_help = examples!("the store pins", "the --json store pins"))]
  Pins,
  /// Remove the artifacts no pin reaches, and stale staging; reports only, unless --apply.
  #[command(after_long_help = examples!("the store gc", "the store gc --apply --staging-hours 0"))]
  Gc {
    /// Delete for real; without it, only report what would go.
    #[arg(long)]
    apply: bool,
    /// Staging directories and quarantined artifacts older than this many hours are stale (0: all of them).
    #[arg(long, value_name = "HOURS", default_value_t = 24, value_parser = clap::value_parser!(u64).range(..=MAX_STAGING_HOURS))]
    staging_hours: u64,
  },
  /// Upload every local artifact the remote tier lacks, then every dataset pin whose artifact the tier holds.
  #[command(after_long_help = examples!("the --remote /mnt/tier store push"))]
  Push,
}

/// What `the store pin` did, as `--json` prints it.
#[derive(Debug, Serialize)]
struct Pinned<'a> {
  /// The pin's name.
  pinned: &'a str,
  /// The artifact it now names.
  key: Key,
}

/// What `the store unpin` did, as `--json` prints it.
#[derive(Debug, Serialize)]
struct Unpinned<'a> {
  /// The pin removed.
  unpinned: &'a str,
}

/// What `the store push` did, as `--json` prints it.
#[derive(Debug, Serialize)]
struct Pushed {
  /// Artifacts uploaded to the remote tier.
  uploaded: usize,
  /// Dataset pins written to the remote tier.
  pins: usize,
  /// Dataset pins left alone because the tier's pin names another build.
  #[serde(skip_serializing_if = "Vec::is_empty")]
  conflicts: Vec<String>,
}

/// Runs one `the store` action and returns its exit status: failure when `verify` found a bad artifact, and
/// [`INTERRUPTED`] when `cancel` stopped it.
///
/// `store` carries its remote tier when `--remote` was given. With `json`, one JSON document is printed instead of
/// text. Once `cancel` is set, `verify` starts no further artifact and reports the ones it finished, and `gc`
/// removes nothing more.
///
/// # Errors
///
/// - [`StoreError`] from the store: an unreadable root, an invalid pin name, gc refused on an unreadable manifest, a
///   remote that cannot be written.
/// - An error when a key prefix names no artifact or several, or when `pin` names a key the local store lacks.
/// - An error when the JSON cannot be written.
///
/// [`StoreError`]: the::store::StoreError
pub fn run(store: &Store, action: &Action, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  match action {
    Action::Status => {
      let status = store.status()?;

      if json {
        emit(&status)?;
      } else {
        println!("store         {}", status.root.display());
        println!("artifacts     {} ({})", status.artifacts, human_bytes(status.bytes));
        println!("unreadable    {}", status.unreadable);
        println!("pins          {}", status.pins);
        println!("stale staging {}", status.stale_staging);
        println!("quarantined   {}", status.quarantined);
        println!("remote        {}", status.remote.as_deref().unwrap_or("none"));
      }
    }
    Action::Ls => {
      let (manifests, unreadable) = store.scan()?;

      if json {
        emit(&manifests)?;
      } else {
        for m in manifests {
          println!("{}  {:>10}  {}", m.key, human_bytes(m.total_bytes()), m.recipe.kind);
        }
      }

      if !unreadable.is_empty() {
        anstream::eprintln!(
          "{} artifacts have an unreadable manifest; `the store verify` quarantines them",
          unreadable.len()
        );
      }
    }
    Action::Verify { key, force } => {
      let keys: Vec<Key> = match key {
        Some(key) => vec![key.resolve(store)?],
        // Keys come from directory names, so an artifact whose manifest is torn is verified (and quarantined) too.
        None => store.keys()?,
      };

      let results = verify_all(store, &keys, *force, cancel);

      if json {
        emit(&results)?;
      } else {
        for row in &results {
          match (row.verification, &row.error) {
            (Some(verification), _) => println!("{}  ok ({})", row.key, verification.name()),
            (None, error) => println!("{}  {}: {}", row.key, row.status, error.as_deref().unwrap_or_default()),
          }
        }
      }

      let failed = results.iter().filter(|row| row.status != "ok").count();

      if cancel.is_cancelled() {
        anstream::eprintln!(
          "interrupted: verified {} of {} artifacts, {failed} failed; rerun to check them all",
          results.len(),
          keys.len()
        );

        return Ok(ExitCode::from(INTERRUPTED));
      }

      if failed > 0 {
        anstream::eprintln!("{failed} of {} artifacts failed verification", results.len());

        return Ok(ExitCode::FAILURE);
      }
    }
    Action::Pin { name, key } => {
      let key = key.resolve(store)?;
      ensure!(store.contains(&key), "no artifact {key} in the local store");
      store.pin(name, &key)?;

      if json {
        emit(&Pinned { pinned: name, key })?;
      }
    }
    Action::Unpin { name } => {
      store.unpin(name)?;

      if json {
        emit(&Unpinned { unpinned: name })?;
      }
    }
    Action::Pins => {
      let pins = store.pins()?;

      if json {
        emit(&pins.into_iter().collect::<BTreeMap<String, Key>>())?;
      } else {
        for (name, key) in pins {
          println!("{name}  {key}");
        }
      }
    }
    Action::Gc { apply, staging_hours } => return gc(store, *apply, *staging_hours, json, cancel),
    Action::Push => push(store, json)?,
  }

  Ok(ExitCode::SUCCESS)
}

/// `the store push`: the artifacts the tier lacks, then the dataset pins, each conflict said.
///
/// # Errors
///
/// The store's and the tier's errors, and a JSON document that cannot be printed.
fn push(store: &Store, json: bool) -> Result<()> {
  let uploaded = store.push()?;
  let pushed = store.push_pins()?;

  if json {
    emit(&Pushed {
      uploaded,
      pins: pushed.written,
      conflicts: pushed.conflicts,
    })?;

    return Ok(());
  }

  println!("uploaded {uploaded} artifacts and {} pins", pushed.written);

  for name in &pushed.conflicts {
    println!("left {name} on the tier as it is: it names another build, made on another machine");
  }

  Ok(())
}
