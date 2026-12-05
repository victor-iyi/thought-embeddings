//! A run's report as frames' rows and as the text Verdict prints.

use std::fmt::Write as _;

use serde_json::Value;
use the::train::Report;

use crate::frames::short;
use crate::report::{CardRows, RunLabel};
use crate::status::Parity;

/// A report's cards as frames' rows, every gallery of it under `run`.
#[must_use]
pub fn report_rows(report: &Report, run: &RunLabel) -> CardRows {
  let mut rows = CardRows::new();

  for (label, (_, card)) in &report.report().cards {
    rows.push(run, label, card);
  }

  rows
}

/// Every card of `report` as Verdict prints it: each metric with its interval, chance, p-value, basis and floors,
/// then the floors that could not be computed and the text encoder's parity.
#[must_use]
pub fn report_text(report: &Report) -> String {
  let verdict = report.report();
  let mut text = String::new();

  // Writing into a `String` cannot fail; the results of `writeln!` below are dropped for that reason.
  for (label, (_, card)) in &verdict.cards {
    let _ = writeln!(text, "[{label}]\n{card}");
  }

  for missing in &verdict.notes.floors_missing {
    let _ = writeln!(text, "floor not computed: {missing}");
  }

  let encoder = &verdict.notes.parity;

  match encoder.get("name").and_then(Value::as_str) {
    Some(name) => {
      let revision = encoder.get("revision").and_then(Value::as_str).unwrap_or("unknown");
      let _ = writeln!(
        text,
        "text encoder: {name} at {}, parity: {}",
        short(revision),
        Parity::of_report(report).word()
      );
    }
    None => text.push_str("text encoder: none\n"),
  }

  text
}
