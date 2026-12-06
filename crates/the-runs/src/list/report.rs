//! The part of a held-out report (`train.report`) this crate reads: the record it scored, by key and output hash, and
//! its first metric. The report is written by Verdict's layout module, as `report.json`.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::value::RawValue;
use the_store::{Key, Store};

use crate::artifacts::{REPORT_KIND, read_json};
use crate::error::RunsError;

/// The report's file inside a `train.report` artifact.
pub const REPORT_JSON: &str = "report.json";

/// What a listing and `verify` read of `report.json`: `{ "record": { "run", "output" }, "cards": { label: { "key",
/// "card" } }, .. }`, the layout Verdict writes; every other field is skipped.
#[derive(Debug, Deserialize)]
pub(crate) struct ReportHead {
  /// The run's key and the output hash of the record that was scored.
  pub(crate) record: Record,
  /// The scorecards by gallery label: each one's key and its metrics.
  #[serde(default)]
  pub(crate) cards: BTreeMap<String, Card>,
}

/// The record a report scored.
#[derive(Debug, Deserialize)]
pub(crate) struct Record {
  /// The run's key.
  pub(crate) run: Key,
  /// The output hash of the record that was scored.
  pub(crate) output: Key,
}

/// One gallery's scorecard: the `verdict.scorecard` artifact's key and the card.
#[derive(Debug, Deserialize)]
pub(crate) struct Card {
  /// The scorecard artifact's key.
  #[expect(
    dead_code,
    reason = "read so a card without its key is refused; nothing here looks the artifact up"
  )]
  pub(crate) key: Key,
  /// The card's metrics.
  pub(crate) card: Metrics,
}

/// The metrics of a scorecard, each kept as the JSON it holds; the rest of the card is skipped.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct Metrics {
  /// The metrics, in order.
  pub(crate) metrics: Vec<Box<RawValue>>,
}

impl ReportHead {
  /// The report's first metric: the first gallery's first one.
  pub(crate) fn headline(&self) -> Option<Box<RawValue>> {
    self
      .cards
      .values()
      .next()
      .and_then(|card| card.card.metrics.first().cloned())
  }
}

/// The report `key` in `store` when it holds one; `None` when it does not, or holds something else.
///
/// # Errors
///
/// The store's errors, and those of a `report.json` that does not read.
pub(crate) fn read(store: &Store, key: &Key) -> Result<Option<ReportHead>, RunsError> {
  let Some(artifact) = store.get(key)? else {
    return Ok(None);
  };

  if artifact.manifest.recipe.kind != REPORT_KIND
    || !artifact.manifest.files.iter().any(|file| file.path == REPORT_JSON)
  {
    return Ok(None);
  }

  read_json(&artifact, REPORT_JSON).map(Some)
}

#[cfg(test)]
mod tests {
  use super::ReportHead;

  /// A report as Verdict's layout module writes it, committed.
  const WRITTEN: &str = include_str!("../testing/fixtures/report.json");

  #[test]
  fn a_report_written_by_verdict_reads_with_its_record_and_headline() -> Result<(), Box<dyn std::error::Error>> {
    let head: ReportHead = serde_json::from_str(WRITTEN)?;
    let json: serde_json::Value = serde_json::from_str(WRITTEN)?;

    assert_eq!(head.record.run.to_hex(), json["record"]["run"].as_str().ok_or("a run")?);
    assert_eq!(
      head.record.output.to_hex(),
      json["record"]["output"].as_str().ok_or("an output")?
    );
    assert_eq!(head.cards.len(), 1);

    let headline: serde_json::Value = serde_json::from_str(head.headline().ok_or("a headline")?.get())?;

    assert_eq!(headline, json["cards"]["synthetic"]["card"]["metrics"][0]);

    Ok(())
  }
}
