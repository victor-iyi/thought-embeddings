//! `zte-rs store ...`

use std::process::ExitCode;
use std::time::Duration;

use clap::Subcommand;
use color_eyre::eyre::{Result, ensure};
use serde::Serialize;
use zte::store::{GcOptions, Key, Store, StoreError, Verification};

#[derive(Debug, Subcommand)]
pub enum Action {
  /// Counts: artifacts, bytes, pins, stale staging, quarantine, remote tier.
  Status,
  /// List every artifact with its kind, size and key.
  Ls,
  /// Verify one artifact (or all) against its manifest; exits non-zero if any failed, after checking the rest.
  Verify {
    /// The artifact's key; all artifacts when omitted.
    key: Option<Key>,
    /// Hash every file even when its stamp says it is unchanged.
    #[arg(long)]
    force: bool,
  },
  /// Pin an artifact so garbage collection keeps it and its inputs.
  Pin {
    /// Pin name: letters, digits, '-', '_' and '.'.
    name: String,
    /// The artifact's key.
    key: Key,
  },
  /// Remove a pin.
  Unpin {
    /// Pin name.
    name: String,
  },
  /// List pins.
  Pins,
  /// Remove artifacts no pin reaches, and stale staging. Reports only, unless --apply.
  Gc {
    /// Delete for real.
    #[arg(long)]
    apply: bool,
    /// Staging directories older than this many hours are stale.
    #[arg(long, default_value_t = 24)]
    staging_hours: u64,
  },
  /// Upload every local artifact the remote tier lacks.
  Push,
}

pub(crate) fn human_bytes(bytes: u64) -> String {
  const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
  let mut value = u128::from(bytes);
  let mut unit = 0;
  let mut tenths = 0;
  while value >= 1024 && unit + 1 < UNITS.len() {
    tenths = (value % 1024) * 10 / 1024;
    value /= 1024;
    unit += 1;
  }
  if unit == 0 {
    format!("{value} B")
  } else {
    format!("{value}.{tenths} {}", UNITS[unit])
  }
}

fn gc(store: &Store, apply: bool, staging_hours: u64, json: bool) -> Result<()> {
  let report = store.gc(GcOptions {
    apply,
    staging_older_than: Duration::from_hours(staging_hours),
    ..GcOptions::default()
  })?;
  if json {
    println!("{}", serde_json::to_string_pretty(&report)?);
  } else {
    let verb = if report.applied { "removed" } else { "would remove" };
    println!(
      "kept {} (and spared {} recent or in use); {verb} {} artifacts ({}), {} stale staging and {} old quarantined",
      report.kept,
      report.spared,
      report.unreachable.len(),
      human_bytes(report.unreachable_bytes),
      report.stale_staging,
      report.old_quarantine
    );
  }
  Ok(())
}

/// One artifact's verification result.
#[derive(Debug, Serialize)]
struct Verified {
  key: Key,
  /// `ok`, `corrupt` (and quarantined) or `error` (an I/O failure; the artifact stays).
  status: &'static str,
  verification: Option<Verification>,
  error: Option<String>,
}

/// Verifies every key, carrying on past failures, so one corrupt artifact never hides the state of the rest.
fn verify_all(store: &Store, keys: Vec<Key>, force: bool) -> Vec<Verified> {
  keys
    .into_iter()
    .map(|key| match store.verify(&key, force) {
      Ok(how) => Verified {
        key,
        status: "ok",
        verification: Some(how),
        error: None,
      },
      Err(error) => Verified {
        key,
        status: if matches!(error, StoreError::Corrupt { .. }) {
          "corrupt"
        } else {
          "error"
        },
        verification: None,
        error: Some(error.to_string()),
      },
    })
    .collect()
}

pub fn run(store: &Store, action: &Action, json: bool) -> Result<ExitCode> {
  match action {
    Action::Status => {
      let status = store.status()?;
      if json {
        println!("{}", serde_json::to_string_pretty(&status)?);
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
        println!("{}", serde_json::to_string_pretty(&manifests)?);
      } else {
        for m in manifests {
          println!("{}  {:>10}  {}", m.key, human_bytes(m.total_bytes()), m.recipe.kind);
        }
      }
      if !unreadable.is_empty() {
        anstream::eprintln!(
          "{} artifacts have an unreadable manifest; `zte-rs store verify` quarantines them",
          unreadable.len()
        );
      }
    }
    Action::Verify { key, force } => {
      let keys: Vec<Key> = match key {
        Some(key) => vec![*key],
        // Keys come from directory names, so an artifact whose manifest is torn is verified (and quarantined) too.
        None => store.keys()?,
      };
      let results = verify_all(store, keys, *force);
      if json {
        println!("{}", serde_json::to_string_pretty(&results)?);
      } else {
        for row in &results {
          match (&row.verification, &row.error) {
            (Some(how), _) => println!(
              "{}  ok ({})",
              row.key,
              serde_json::to_value(how)?.as_str().unwrap_or_default()
            ),
            (None, error) => println!("{}  {}: {}", row.key, row.status, error.as_deref().unwrap_or_default()),
          }
        }
      }
      let failed = results.iter().filter(|row| row.status != "ok").count();
      if failed > 0 {
        anstream::eprintln!("{failed} of {} artifacts failed verification", results.len());
        return Ok(ExitCode::FAILURE);
      }
    }
    Action::Pin { name, key } => {
      ensure!(store.contains(key), "no artifact {key} in the local store");
      store.pin(name, key)?;
      if json {
        println!("{}", serde_json::json!({ "pinned": name, "key": key }));
      }
    }
    Action::Unpin { name } => {
      store.unpin(name)?;
      if json {
        println!("{}", serde_json::json!({ "unpinned": name }));
      }
    }
    Action::Pins => {
      let pins = store.pins()?;
      if json {
        let map: serde_json::Map<String, serde_json::Value> = pins
          .into_iter()
          .map(|(name, key)| (name, serde_json::json!(key)))
          .collect();
        println!("{}", serde_json::to_string_pretty(&map)?);
      } else {
        for (name, key) in pins {
          println!("{name}  {key}");
        }
      }
    }
    Action::Gc { apply, staging_hours } => gc(store, *apply, *staging_hours, json)?,
    Action::Push => {
      let uploaded = store.push()?;
      if json {
        println!("{}", serde_json::json!({ "uploaded": uploaded }));
      } else {
        println!("uploaded {uploaded} artifacts");
      }
    }
  }
  Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
  use zte::store::{BoxError, Determinism, Recipe, Store};

  use super::{human_bytes, verify_all};

  #[test]
  fn verifying_everything_reports_every_artifact_past_a_corrupt_one() -> Result<(), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let mut keys = Vec::new();
    for n in 0..3 {
      let recipe = Recipe::new("test.verify", zte::store::producer!("zte-cli/test", 1)).params(&n)?;
      let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| -> Result<(), BoxError> {
        std::fs::write(dir.join("a.txt"), format!("artifact {n}"))?;
        Ok(())
      })?;
      keys.push(artifact.key());
      if n == 0 {
        std::fs::write(artifact.path("a.txt")?, "tampered")?;
      }
    }
    let rows = verify_all(&store, keys.clone(), true);
    let statuses: Vec<&str> = rows.iter().map(|row| row.status).collect();
    assert_eq!(statuses, ["corrupt", "ok", "ok"]);
    assert_eq!(rows.iter().map(|row| row.key).collect::<Vec<_>>(), keys);
    Ok(())
  }

  #[test]
  fn verifying_everything_quarantines_a_torn_manifest_and_reports_the_rest() -> Result<(), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let mut made = Vec::new();
    for n in 0..2 {
      let recipe = Recipe::new("test.torn", zte::store::producer!("zte-cli/test", 1)).params(&n)?;
      let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| -> Result<(), BoxError> {
        std::fs::write(dir.join("a.txt"), format!("artifact {n}"))?;
        Ok(())
      })?;
      made.push(artifact);
    }
    let (torn, healthy) = (&made[0], &made[1]);
    let manifest = torn.path("a.txt")?.with_file_name("manifest.json");
    let text = std::fs::read(&manifest)?;
    std::fs::write(&manifest, &text[..50])?;

    let keys = store.keys()?;
    assert_eq!(keys.len(), 2);
    let rows = verify_all(&store, keys, true);
    let status = |key| rows.iter().find(|row| row.key == key).map(|row| row.status);
    assert_eq!(status(torn.key()), Some("corrupt"));
    assert_eq!(status(healthy.key()), Some("ok"));
    assert_eq!(store.status()?.unreadable, 0);
    assert_eq!(store.status()?.quarantined, 1);
    Ok(())
  }

  #[test]
  fn bytes_are_human_readable() {
    assert_eq!(human_bytes(512), "512 B");
    assert_eq!(human_bytes(1536), "1.5 KiB");
    assert_eq!(human_bytes(3 * 1024 * 1024 * 1024), "3.0 GiB");
  }
}
