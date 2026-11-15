//! The comparison machinery: a checker that collects every mismatch and every reference key left uncompared, and
//! the JSON and numpy helpers the comparisons share.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::PathBuf;

use serde_json::Value;

/// The result type of these tests.
pub type TestResult = Result<(), Box<dyn Error>>;

/// The relative tolerance of deterministic numbers.
pub const RELATIVE: f64 = 1e-9;

/// The relative tolerance of bootstrap bounds: numpy's generator is ported, so they agree to the last bits but for
/// the order in which a mean's terms are added.
pub const BOOTSTRAP_RELATIVE: f64 = 1e-12;

/// The absolute precision of the reference's binomial tail: one minus a lower sum near 1 keeps about 1e-16 of
/// absolute precision, so a tail below 1e-9 carries few relative digits.
pub const TAIL_ABSOLUTE: f64 = 1e-12;

/// Reference keys that name or describe a block rather than measure anything.
const DESCRIPTIVE: [&str; 5] = ["function", "arguments", "headline_metric", "readout", "signature"];

/// The fixture directory.
pub fn fixtures() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity")
}

/// The expected values, written by the reference's own functions.
///
/// The fixtures ship with the crate, so a missing file fails the test: a parity check that skips proves nothing.
pub fn expected() -> Result<Value, Box<dyn Error>> {
  let path = fixtures().join("expected.json");
  let text = std::fs::read_to_string(&path).map_err(|error| {
    format!(
      "{}: {error} (tools/verdict-parity/generate.py writes it)",
      path.display()
    )
  })?;

  Ok(serde_json::from_str(&text)?)
}

/// Collects mismatches, so one run reports all of them.
#[derive(Default)]
pub struct Checker {
  /// Numbers compared.
  compared: usize,
  /// Mismatches, described.
  failures: Vec<String>,
  /// The largest share of its tolerance an absolute comparison used.
  worst_share: f64,
}

impl Checker {
  /// Compares a number to a relative tolerance (NaN equals NaN; JSON null is NaN).
  pub fn close(&mut self, what: &str, actual: f64, expected: f64, relative: f64) {
    self.compared += 1;

    let both_nan = actual.is_nan() && expected.is_nan();
    let scale = actual.abs().max(expected.abs());
    let within = (actual - expected).abs() <= relative * scale || (actual - expected).abs() <= 1e-15;

    if !both_nan && !within {
      self.failures.push(format!("{what}: {actual:e} against {expected:e}"));
    }
  }

  /// Compares a number to an absolute tolerance, and remembers how much of the tolerance it used.
  pub fn near(&mut self, what: &str, actual: f64, expected: f64, absolute: f64) {
    self.compared += 1;

    if actual.is_nan() && expected.is_nan() {
      return;
    }

    let distance = (actual - expected).abs();

    if distance <= absolute {
      self.worst_share = self.worst_share.max(distance / absolute);
    } else {
      self
        .failures
        .push(format!("{what}: {actual} against {expected} (absolute {absolute})"));
    }
  }

  /// Compares a number to the deterministic tolerance.
  pub fn exact(&mut self, what: &str, actual: f64, expected: &Value) {
    self.close(what, actual, number(expected), RELATIVE);
  }

  /// Compares the reference's `key` of `block` with `actual`, failing when the reference lacks the key.
  pub fn key(&mut self, what: &str, block: &Value, key: &str, actual: f64) {
    match block.get(key) {
      Some(expected) => self.exact(&format!("{what} {key}"), actual, expected),
      None => self.failures.push(format!("{what}: the reference has no `{key}`")),
    }
  }

  /// Fails for every measuring key of `block` outside `compared`, so a number the reference returns is never
  /// silently left out.
  pub fn account(&mut self, what: &str, block: &Value, compared: &BTreeSet<&str>) {
    let Some(object) = block.as_object() else {
      self
        .failures
        .push(format!("{what}: the reference block is not an object"));
      return;
    };

    for key in object.keys() {
      if !compared.contains(key.as_str()) && !DESCRIPTIVE.contains(&key.as_str()) {
        self
          .failures
          .push(format!("{what}: the reference's `{key}` is not compared"));
      }
    }
  }

  /// Fails with every mismatch, or reports how many numbers matched.
  pub fn finish(self, section: &str) -> TestResult {
    eprintln!(
      "{section}: {} numbers compared, {} mismatches, worst absolute comparison at {:.0}% of its tolerance",
      self.compared,
      self.failures.len(),
      self.worst_share * 100.0
    );

    if self.failures.is_empty() {
      return Ok(());
    }

    let shown: Vec<&str> = self.failures.iter().take(40).map(String::as_str).collect();

    Err(
      format!(
        "{section}: {} of {} numbers differ:\n{}",
        self.failures.len(),
        self.compared,
        shown.join("\n")
      )
      .into(),
    )
  }
}

/// A count as a float.
#[expect(clippy::cast_precision_loss, reason = "fixture counts are far below 2^53")]
pub fn float(n: usize) -> f64 {
  n as f64
}

/// A whole float (a rounded count) as an integer.
#[expect(clippy::cast_possible_truncation, reason = "rounded counts of a fixture fit an i64")]
pub fn whole(x: f64) -> i64 {
  x as i64
}

/// A JSON number, NaN for null or anything else.
pub fn number(value: &Value) -> f64 {
  value.as_f64().unwrap_or(f64::NAN)
}

/// A JSON array of numbers.
pub fn numbers(value: &Value) -> Vec<f64> {
  value
    .as_array()
    .map(|items| items.iter().map(number).collect())
    .unwrap_or_default()
}

/// A JSON array of non-negative integers.
pub fn indexes(value: &Value) -> Vec<usize> {
  value
    .as_array()
    .map(|items| {
      items
        .iter()
        .filter_map(Value::as_u64)
        .filter_map(|i| usize::try_from(i).ok())
        .collect()
    })
    .unwrap_or_default()
}

/// A JSON array of content ids.
pub fn ids(value: &Value) -> Vec<u64> {
  value
    .as_array()
    .map(|items| items.iter().filter_map(Value::as_u64).collect())
    .unwrap_or_default()
}

/// The mean of a column.
pub fn mean(values: &[f64]) -> f64 {
  values.iter().sum::<f64>() / float(values.len())
}

/// numpy's median.
pub fn median(values: &[f64]) -> f64 {
  let mut sorted = values.to_vec();
  sorted.sort_by(f64::total_cmp);
  let middle = sorted.len() / 2;

  if sorted.len() % 2 == 1 {
    sorted[middle]
  } else {
    f64::midpoint(sorted[middle - 1], sorted[middle])
  }
}

/// Python's `round(x, 4)`: to four decimals, halves to even.
pub fn round4(x: f64) -> f64 {
  (x * 1e4).round_ties_even() / 1e4
}
