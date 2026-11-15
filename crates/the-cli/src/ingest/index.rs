//! How the two indexes a build pins are printed: the dataset index, and the source index with each unit's parity.
//!
//! `build`, `status` and `verify` share these, so one index reads the same wherever it is shown.

use std::fmt::Write as _;

use the::ingest::{ParityStatus, SourceIndex, UnitRecord, dataset_pin};
use the::store::Key;

use crate::output::{clip, human_bytes};

/// Prints a dataset index: its card, pin, recordings, subjects, tasks, events and texts by kind, capabilities and
/// verification.
///
/// `key` is the index artifact's key, printed so the reader can find it in the store.
pub(super) fn print_index(key: Key, index: &the::ir::DatasetIndex) {
  let card = &index.card;

  println!(
    "dataset {} ({}, {}) index {key}, pinned as `{}`",
    card.id,
    card.name,
    card.version,
    dataset_pin(&card.id)
  );

  let mut events = std::collections::BTreeMap::<&str, u64>::new();

  for recording in &index.recordings {
    for (kind, n) in &recording.events {
      *events.entry(kind.as_str()).or_default() += n;
    }
  }

  let list = |items: Vec<String>| items.join(", ");

  println!(
    "  {} recordings; {} subjects; tasks {}",
    index.recordings.len(),
    index.subjects.len(),
    index.tasks.join(", ")
  );

  println!(
    "  events: {}",
    list(events.iter().map(|(k, n)| format!("{n} {k}")).collect())
  );

  println!(
    "  texts: {}; shared across subjects: {}",
    list(index.texts.iter().map(|(k, n)| format!("{n} {k}")).collect()),
    index.shared_texts
  );

  println!(
    "  capabilities: {}",
    list(index.capabilities.iter().map(|c| c.name().to_owned()).collect())
  );

  println!(
    "  {}: {}",
    if index.verified { "verified" } else { "UNVERIFIED" },
    index.verification
  );
}

/// The counts an adapter chose to index for a unit: every unsigned integer field of its summary.
///
/// Only top-level fields count, in the summary's key order. A summary that is not a JSON object yields nothing.
fn counts(unit: &UnitRecord) -> Vec<(String, u64)> {
  unit
    .summary
    .as_object()
    .into_iter()
    .flatten()
    .filter_map(|(name, value)| value.as_u64().map(|n| (name.clone(), n)))
    .collect()
}

/// Prints a source index as a table: per unit, its source bytes, the counts its summary holds, its native bytes by
/// group and its parity, then a total row.
///
/// The columns come from the first unit: an adapter writes the same summary fields for every unit. `key` is the
/// source index artifact's key.
pub(super) fn print_source(key: Key, source: &SourceIndex) {
  println!(
    "source index {key}: {} units{}, {}",
    source.units.len(),
    source
      .native
      .as_ref()
      .map(|kind| format!(" parsed as {kind}"))
      .unwrap_or_default(),
    if source.verified {
      "verified"
    } else {
      "UNVERIFIED (run `the ingest verify`)"
    }
  );

  let columns: Vec<String> = source
    .units
    .first()
    .map(counts)
    .unwrap_or_default()
    .into_iter()
    .map(|(n, _)| n)
    .collect();

  let groups: Vec<&String> = source
    .units
    .first()
    .map(|u| u.bytes.keys().collect())
    .unwrap_or_default();

  let mut header = format!("{:<24} {:>9}", "unit", "source");

  for column in &columns {
    let _ = write!(header, " {:>10}", clip(column, 10));
  }

  for group in &groups {
    let _ = write!(header, " {:>9}", group.trim_end_matches('/'));
  }

  println!("{header}  parity");

  let mut totals = vec![0_u64; groups.len() + 1];

  for unit in &source.units {
    let mut line = format!("{:<24} {:>9}", unit.name, human_bytes(unit.source_bytes()));
    totals[0] += unit.source_bytes();

    let values: std::collections::BTreeMap<String, u64> = counts(unit).into_iter().collect();

    for column in &columns {
      let _ = write!(line, " {:>10}", values.get(column).copied().unwrap_or(0));
    }

    for (i, group) in groups.iter().enumerate() {
      let bytes = unit.bytes.get(*group).copied().unwrap_or(0);
      totals[i + 1] += bytes;

      let _ = write!(line, " {:>9}", human_bytes(bytes));
    }

    println!("{line}  {}", parity_text(&unit.parity));
  }

  let mut line = format!("{:<24} {:>9}", "total", human_bytes(totals[0]));
  line.push_str(&" ".repeat(11 * columns.len()));

  for total in &totals[1..] {
    let _ = write!(line, " {:>9}", human_bytes(*total));
  }

  println!("{line}");
}

/// One unit's parity in words: `unchecked`, `pass (N patterns)` or `FAIL (M of N patterns)`.
pub(super) fn parity_text(parity: &ParityStatus) -> String {
  match parity {
    ParityStatus::Unchecked => "unchecked".to_owned(),
    ParityStatus::Pass { patterns, .. } => format!("pass ({patterns} patterns)"),
    ParityStatus::Fail {
      patterns, mismatched, ..
    } => format!("FAIL ({mismatched} of {patterns} patterns)"),
  }
}
