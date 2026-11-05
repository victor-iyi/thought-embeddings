//! `zte-rs store ...`

use std::time::Duration;

use clap::Subcommand;
use zte::store::{GcOptions, Key, Store};

#[derive(Debug, Subcommand)]
pub enum Action {
  /// Counts: artifacts, bytes, pins, stale staging, quarantine, remote tier.
  Status,
  /// List every artifact with its kind, size and key.
  Ls,
  /// Verify one artifact (or all) against its manifest.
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

fn human_bytes(bytes: u64) -> String {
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

fn gc(store: &Store, apply: bool, staging_hours: u64, json: bool) -> anyhow::Result<()> {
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

pub fn run(store: &Store, action: &Action, json: bool) -> anyhow::Result<()> {
  match action {
    Action::Status => {
      let status = store.status()?;
      if json {
        println!("{}", serde_json::to_string_pretty(&status)?);
      } else {
        println!("store         {}", status.root.display());
        println!("artifacts     {} ({})", status.artifacts, human_bytes(status.bytes));
        println!("pins          {}", status.pins);
        println!("stale staging {}", status.stale_staging);
        println!("quarantined   {}", status.quarantined);
        println!("remote        {}", status.remote.as_deref().unwrap_or("none"));
      }
    }
    Action::Ls => {
      let manifests = store.list()?;
      if json {
        println!("{}", serde_json::to_string_pretty(&manifests)?);
      } else {
        for m in manifests {
          println!("{}  {:>10}  {}", m.key, human_bytes(m.total_bytes()), m.recipe.kind);
        }
      }
    }
    Action::Verify { key, force } => {
      let keys: Vec<Key> = match key {
        Some(key) => vec![*key],
        None => store.list()?.into_iter().map(|m| m.key).collect(),
      };
      let mut results = Vec::with_capacity(keys.len());
      for key in keys {
        let how = store.verify(&key, *force)?;
        if !json {
          println!(
            "{key}  ok ({})",
            serde_json::to_value(how)?.as_str().unwrap_or_default()
          );
        }
        results.push(serde_json::json!({ "key": key, "verification": how }));
      }
      if json {
        println!("{}", serde_json::to_string_pretty(&results)?);
      }
    }
    Action::Pin { name, key } => {
      anyhow::ensure!(store.contains(key), "no artifact {key} in the local store");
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
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::human_bytes;

  #[test]
  fn bytes_are_human_readable() {
    assert_eq!(human_bytes(512), "512 B");
    assert_eq!(human_bytes(1536), "1.5 KiB");
    assert_eq!(human_bytes(3 * 1024 * 1024 * 1024), "3.0 GiB");
  }
}
