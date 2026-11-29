//! CSV in long form: one row per value. A score is one row per metric, its chance, interval, floors, gallery key and
//! basis in columns of their own: no row of a score goes without its basis.

use std::io::Write;

use serde_json::Value;

use super::written;
use crate::error::RunsError;
use crate::event::{Event, EventKind};
use crate::reader::{ReadLine, RunReader, Source};

/// The header row, in column order.
pub const COLUMNS: [&str; 22] = [
  "run",
  "seq",
  "t",
  "u",
  "name",
  "value",
  "source",
  "attempt",
  "lost",
  "label",
  "purpose",
  "scorecard",
  "chance",
  "ci_low",
  "ci_high",
  "ci_level",
  "p",
  "gallery",
  "gallery_key",
  "denominator",
  "floors",
  "basis",
];

/// Writes `reader`'s scalars, counters, episode values and scores as CSV in long form, with a header row.
///
/// A non-finite value is an empty field. A line read from the journal has `journal` as its `source` column's
/// suffix, a sealed one the artifact's key.
///
/// # Errors
///
/// [`RunsError::Export`] when `out` cannot be written.
pub fn csv(reader: &RunReader, out: &mut dyn Write) -> Result<(), RunsError> {
  row(out, &COLUMNS.map(str::to_owned))?;

  let run = reader.run().to_hex();

  for read in reader.lines() {
    let head = Head::of(&run, read);

    match &read.line.event {
      Event::Scalars { v, .. } => {
        for (name, value) in v {
          row(out, &head.plain(name.as_str(), number(*value), EventKind::Scalars))?;
        }
      }
      Event::Episode { v } => {
        for (name, value) in v {
          row(out, &head.plain(name, number(*value), EventKind::Episode))?;
        }
      }
      Event::Counter { v } => {
        for (name, value) in v {
          row(out, &head.plain(name, value.to_string(), EventKind::Counter))?;
        }
      }
      Event::Score {
        purpose,
        label,
        scorecard,
        card,
        ..
      } => {
        let card: Value = serde_json::from_str(card.get()).unwrap_or(Value::Null);
        let metrics = card
          .get("metrics")
          .and_then(Value::as_array)
          .cloned()
          .unwrap_or_default();
        let purpose = serde_json::to_value(purpose)
          .ok()
          .and_then(|value| value.as_str().map(str::to_owned));

        for metric in &metrics {
          row(
            out,
            &head.score(
              metric,
              label,
              purpose.as_deref().unwrap_or_default(),
              &scorecard.to_hex(),
            ),
          )?;
        }
      }
      _ => {}
    }
  }

  Ok(())
}

/// The columns every row of one line shares.
struct Head {
  /// The run's key.
  run: String,
  /// The line's `seq`.
  seq: String,
  /// Its time.
  t: String,
  /// Its units.
  u: String,
  /// Where it was read.
  from: String,
  /// The attempt that wrote it.
  attempt: String,
  /// Whether its work was done again.
  lost: String,
}

impl Head {
  /// The shared columns of `read`.
  fn of(run: &str, read: &ReadLine) -> Self {
    Self {
      run: run.to_owned(),
      seq: read.line.seq.to_string(),
      t: number(read.line.t),
      u: read.line.u.to_string(),
      from: match read.source {
        Source::Artifact(key) => key.to_hex(),
        Source::Journal => "journal".to_owned(),
      },
      attempt: read.attempt.to_string(),
      lost: read.lost.to_string(),
    }
  }

  /// A row of a plain value: `kind` and where it was read in `source`, the score columns empty.
  fn plain(&self, name: &str, value: String, kind: EventKind) -> [String; 22] {
    let mut fields = self.start(name, value, kind);

    for field in &mut fields[9..] {
      field.clear();
    }

    fields
  }

  /// A row of one metric of a score.
  fn score(&self, metric: &Value, label: &str, purpose: &str, scorecard: &str) -> [String; 22] {
    let field = |pointer: &str| metric.pointer(pointer);
    let text = |pointer: &str| field(pointer).map_or_default(compact);
    let float = |pointer: &str| field(pointer).and_then(Value::as_f64).map_or_default(number);

    let mut fields = self.start(&metric_name(metric), float("/value"), EventKind::Score);

    label.clone_into(&mut fields[9]);
    purpose.clone_into(&mut fields[10]);
    scorecard.clone_into(&mut fields[11]);
    fields[12] = float("/chance");
    fields[13] = float("/ci/low");
    fields[14] = float("/ci/high");
    fields[15] = float("/ci/level");
    fields[16] = float("/p");
    fields[17] = text("/basis/gallery");
    fields[18] = field("/basis/gallery_key")
      .and_then(Value::as_str)
      .map_or_default(str::to_owned);
    fields[19] = text("/basis/denominator");
    fields[20] = text("/floors");
    fields[21] = text("/basis");

    fields
  }

  /// The first nine columns; the `source` column is the event's kind, `@`, and where the line was read.
  ///
  /// # Examples
  ///
  /// Private; the test `the_csv_keeps_each_scores_basis_columns` of `tests/export.rs` reads its `score@` rows.
  fn start(&self, name: &str, value: String, kind: EventKind) -> [String; 22] {
    let mut fields: [String; 22] = Default::default();

    fields[0].clone_from(&self.run);
    fields[1].clone_from(&self.seq);
    fields[2].clone_from(&self.t);
    fields[3].clone_from(&self.u);
    name.clone_into(&mut fields[4]);
    fields[5] = value;
    fields[6] = format!("{kind}@{}", self.from);
    fields[7].clone_from(&self.attempt);
    fields[8].clone_from(&self.lost);

    fields
  }
}

/// A metric's name as Verdict tags it: `top_5`, `mrr`, `rank_percentile`.
fn metric_name(metric: &Value) -> String {
  let name = metric
    .pointer("/name/metric")
    .and_then(Value::as_str)
    .unwrap_or("metric");

  match metric.pointer("/name/k").and_then(Value::as_u64) {
    Some(k) => format!("{name}_{k}"),
    None => name.to_owned(),
  }
}

/// A float as its shortest exact text; empty when not finite.
fn number(value: f64) -> String {
  if value.is_finite() {
    value.to_string()
  } else {
    String::new()
  }
}

/// A JSON value on one line.
fn compact(value: &Value) -> String {
  value.to_string()
}

/// Writes one row, quoting a field that holds a comma, a quote or a line break.
///
/// # Errors
///
/// [`RunsError::Export`] when `out` cannot be written.
fn row(out: &mut dyn Write, fields: &[String]) -> Result<(), RunsError> {
  let mut line = String::new();

  for (index, field) in fields.iter().enumerate() {
    if index > 0 {
      line.push(',');
    }

    if field.contains([',', '"', '\n', '\r']) {
      line.push('"');
      line.push_str(&field.replace('"', "\"\""));
      line.push('"');
    } else {
      line.push_str(field);
    }
  }

  line.push('\n');

  out.write_all(line.as_bytes()).map_err(written)
}
