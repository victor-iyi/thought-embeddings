//! `the datasets`: every dataset the registry knows, and which are built into this store.
//!
//! The registry (`datasets/registry.toml`, embedded in `the-data`) lists implemented, planned and candidate datasets.
//! By default the listing shows the implemented and planned ones and the tier-1 candidates; `--tier` narrows it to
//! one tier and `--all` shows everything. A dataset that has an adapter and a pinned index in the store gets a
//! second line (or a `built` object under `--json`) with its index key, verification, recordings, subjects and
//! capabilities.
//!
//! ```sh
//! the datasets                 # implemented, planned and tier-1 datasets
//! the datasets --tier 2        # only the secondary tier
//! the --json datasets --all    # every record, with what is built, as JSON
//! ```

use std::process::ExitCode;

use anstream::println;
use anstyle::{AnsiColor, Style};
use the::data::registry::{self, Status};
use the::ingest::{IngestError, pinned_dataset};
use the::store::Store;

use crate::text::clip;

/// The table header's style.
const BOLD: Style = Style::new().bold();

/// The style of the `built` marker under a dataset this store holds.
const BUILT: Style = AnsiColor::Green.on_default();

/// The widest the modality column gets, in characters; longer text is clipped.
const MODALITY_WIDTH: usize = 26;

/// The widest the language column gets, in characters; longer text is clipped.
const LANGUAGE_WIDTH: usize = 14;

// A tier outside the registry's would list nothing and read as "no datasets"; the parser refuses it instead. A test
// checks every registry entry falls inside this range, so a new tier cannot be silently unreachable.
/// The tiers the registry uses: 1 next, 2 secondary, 3 auxiliary.
const TIERS: std::ops::RangeInclusive<i64> = 1..=3;

/// What to list: the options of `the datasets`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// Only datasets of this tier (1 next, 2 secondary, 3 auxiliary).
  #[arg(long, value_parser = clap::value_parser!(u8).range(TIERS))]
  tier: Option<u8>,

  /// Every dataset, candidates included (by default: implemented, planned and tier 1).
  #[arg(long)]
  all: bool,
}

/// Lists the registry with, for each dataset built into `store`, its recordings, subjects and capabilities.
///
/// Rows keep the registry's order. Only datasets with an adapter are looked up in the store, so a candidate never
/// costs a read.
///
/// # Arguments
///
/// * `store` - the store whose pinned dataset indexes mark what is built.
/// * `args` - the tier filter and `--all`.
/// * `json` - print one JSON array of `{registry, built}` objects instead of the table.
///
/// # Errors
///
/// [`IngestError`] if the registry does not parse or a pinned dataset index cannot be read.
pub fn run(store: &Store, args: &Args, json: bool) -> Result<ExitCode, IngestError> {
  let shown: Vec<_> = registry::entries()?
    .into_iter()
    .filter(|entry| args.tier.is_none_or(|tier| entry.tier == tier))
    .filter(|entry| args.all || args.tier.is_some() || entry.status != Status::Candidate || entry.tier == 1)
    .collect();

  let mut rows = Vec::with_capacity(shown.len());

  for entry in shown {
    let built = if the::data::IMPLEMENTED.contains(&entry.id.as_str()) {
      pinned_dataset(store, &entry.id)?.map(|(key, dataset)| (key, dataset.index().clone()))
    } else {
      None
    };

    rows.push((entry, built));
  }

  if json {
    let out: Vec<_> = rows
      .iter()
      .map(|(entry, built)| {
        serde_json::json!({
          "registry": entry,
          "built": built.as_ref().map(|(key, index)| serde_json::json!({
            "key": key, "recordings": index.recordings.len(), "subjects": index.subjects,
            "capabilities": index.capabilities, "verified": index.verified,
          })),
        })
      })
      .collect();

    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());

    return Ok(ExitCode::SUCCESS);
  }

  println!(
    "{BOLD}{:<24} {:<12} {:>4} {:<MODALITY_WIDTH$} {:<LANGUAGE_WIDTH$} {:>8}{BOLD:#}",
    "id", "status", "tier", "modality", "language", "subjects"
  );

  for (entry, built) in &rows {
    println!(
      "{:<24} {:<12} {:>4} {:<MODALITY_WIDTH$} {:<LANGUAGE_WIDTH$} {:>8}",
      entry.id,
      entry.status.name(),
      entry.tier,
      clip(&entry.modality, MODALITY_WIDTH),
      clip(&entry.language, LANGUAGE_WIDTH),
      entry.subjects
    );

    if let Some((key, index)) = built {
      let capabilities: Vec<_> = index.capabilities.iter().map(|c| c.name()).collect();

      println!(
        "  {BUILT}built{BUILT:#} {} ({}): {} recordings, {} subjects; {}",
        &key.to_hex()[..12],
        if index.verified { "verified" } else { "unverified" },
        index.recordings.len(),
        index.subjects.len(),
        capabilities.join(", ")
      );
    }
  }

  Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
  use the::data::registry;

  use super::TIERS;

  #[test]
  fn every_registry_tier_is_one_the_tier_flag_accepts() -> Result<(), Box<dyn std::error::Error>> {
    for entry in registry::entries()? {
      assert!(
        TIERS.contains(&i64::from(entry.tier)),
        "{} has tier {}",
        entry.id,
        entry.tier
      );
    }

    Ok(())
  }
}
