//! Selection bookkeeping: every evaluation with its scorecard's key, the earliest best, patience.

use serde::{Deserialize, Serialize};
use the_runs::artifacts::{Evaluation, HistoryEntry, SelectionRecord};
use the_store::Key;
use the_verdict::MetricName;

use super::LifecycleError;

/// The rule a run selects by, as its recipe states it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectionRule {
  /// The card's metric the selection value is; written as its name (`rank_percentile`).
  #[serde(with = "metric_name")]
  pub metric: MetricName,
  /// Evaluations without improvement before the run stops early; 0 never stops early.
  pub patience: u32,
}

impl Default for SelectionRule {
  fn default() -> Self {
    Self {
      metric: MetricName::RankPercentile,
      patience: 0,
    }
  }
}

/// What selection has seen: the rule, every evaluation, and the earliest best.
#[derive(Clone, Debug, PartialEq)]
pub struct Selection {
  /// The rule.
  rule: SelectionRule,
  /// Every evaluation, in order: (unit, value, scorecard key).
  history: Vec<HistoryEntry>,
  /// The index of the best evaluation in `history`.
  best: Option<usize>,
  /// The `Weights` state that holds the best, once published.
  best_state: Option<Key>,
  /// The card's metric the best value was read from, as Verdict wrote it.
  best_metric: Option<serde_json::Value>,
  /// Evaluations since the best that did not beat it.
  since_best: u32,
}

// Selection records and cursors have always held the metric as one string, so the field keeps that form.
/// A metric written as its name, `top-K`, `mrr` or `rank_percentile`.
mod metric_name {
  use serde::{Deserialize, Deserializer, Serializer};
  use the_verdict::MetricName;

  /// Writes the metric's name.
  #[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde's `serialize_with` passes the field by reference"
  )]
  pub(super) fn serialize<S: Serializer>(metric: &MetricName, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&metric.name())
  }

  /// Reads a metric from its name, `balanced_top-K` included: a rule may select on it, though no scorecard holds it
  /// among its metrics.
  pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<MetricName, D::Error> {
    let name = <std::borrow::Cow<'de, str>>::deserialize(deserializer)?;

    if let Some(k) = name.strip_prefix("balanced_top-").and_then(|k| k.parse().ok()) {
      return Ok(MetricName::BalancedTop(k));
    }

    name.parse().map_err(serde::de::Error::custom)
  }
}

/// How a cursor holds the selection.
#[derive(Serialize, Deserialize)]
struct Stored {
  /// The rule's metric.
  #[serde(with = "metric_name")]
  metric: MetricName,
  /// The best evaluation's unit.
  best_unit: Option<u64>,
  /// The state holding the best.
  best_state: Option<Key>,
  /// The best evaluation's metric, as Verdict wrote it.
  #[serde(default)]
  best_metric: Option<serde_json::Value>,
  /// Every evaluation.
  history: Vec<HistoryEntry>,
  /// Evaluations since the best that did not beat it.
  since_best: u32,
}

impl Selection {
  /// A selection that has seen nothing.
  #[must_use]
  pub fn new(rule: SelectionRule) -> Self {
    Self {
      rule,
      history: Vec::new(),
      best: None,
      best_state: None,
      best_metric: None,
      since_best: 0,
    }
  }

  /// Offers an evaluation; `true` when it is the new best. Higher wins and a tie keeps the earlier state; a value
  /// that is not finite never wins.
  pub fn offer(&mut self, unit: u64, value: f64, scorecard: Key) -> bool {
    let better = value.is_finite() && self.best.is_none_or(|best| value > self.history[best].1);

    self.history.push(HistoryEntry(unit, value, scorecard));

    if better {
      self.best = Some(self.history.len() - 1);
      self.best_state = None;
      self.best_metric = None;
      self.since_best = 0;
    } else {
      self.since_best += 1;
    }

    better
  }

  /// Whether patience is spent: the run stops early.
  #[must_use]
  pub fn exhausted(&self) -> bool {
    self.rule.patience > 0 && self.best.is_some() && self.since_best >= self.rule.patience
  }

  /// The rule.
  #[must_use]
  pub fn rule(&self) -> &SelectionRule {
    &self.rule
  }

  /// Every evaluation, in order.
  #[must_use]
  pub fn history(&self) -> &[HistoryEntry] {
    &self.history
  }

  /// The best evaluation so far.
  #[must_use]
  pub fn best(&self) -> Option<Evaluation> {
    self.best.map(|best| {
      let HistoryEntry(unit, value, scorecard) = self.history[best];

      Evaluation { unit, value, scorecard }
    })
  }

  /// The `Weights` state that holds the best, once published.
  #[must_use]
  pub fn best_state(&self) -> Option<Key> {
    self.best_state
  }

  /// The best's metric as Verdict wrote it, when the card held it.
  #[must_use]
  pub fn best_metric(&self) -> Option<&serde_json::Value> {
    self.best_metric.as_ref()
  }

  /// Evaluations since the best that did not beat it.
  #[must_use]
  pub fn since_best(&self) -> u32 {
    self.since_best
  }

  /// The best was published as `state`.
  pub(super) fn published(&mut self, state: Key) {
    self.best_state = Some(state);
  }

  /// Keeps the best's metric, read from its card.
  pub(super) fn keep_metric(&mut self, metric: Option<serde_json::Value>) {
    self.best_metric = metric;
  }

  /// The selection as a cursor holds it.
  ///
  /// # Errors
  ///
  /// [`LifecycleError::Cursor`] if it does not serialise.
  pub fn cursor(&self) -> Result<serde_json::Value, LifecycleError> {
    let stored = Stored {
      metric: self.rule.metric,
      best_unit: self.best().map(|best| best.unit),
      best_state: self.best_state,
      best_metric: self.best_metric.clone(),
      history: self.history.clone(),
      since_best: self.since_best,
    };

    serde_json::to_value(stored).map_err(|error| LifecycleError::Cursor(error.to_string()))
  }

  /// The selection a cursor held, under `rule`.
  ///
  /// # Errors
  ///
  /// [`LifecycleError::Cursor`] when it does not read, or names a best that is not in its history.
  pub fn from_cursor(rule: SelectionRule, cursor: &serde_json::Value) -> Result<Self, LifecycleError> {
    let stored: Stored =
      serde_json::from_value(cursor.clone()).map_err(|error| LifecycleError::Cursor(error.to_string()))?;

    // The earliest entry holding the best unit: a later tie never became the best.
    let best = match stored.best_unit {
      None => None,
      Some(unit) => Some(
        stored
          .history
          .iter()
          .position(|entry| entry.0 == unit)
          .ok_or_else(|| LifecycleError::Cursor(format!("the best unit {unit} is not in the history")))?,
      ),
    };

    Ok(Self {
      rule,
      history: stored.history,
      best,
      best_state: stored.best_state,
      best_metric: stored.best_metric,
      since_best: stored.since_best,
    })
  }

  /// `selection.json`: the rule, every evaluation and the winner.
  ///
  /// # Errors
  ///
  /// [`LifecycleError::Cursor`] if the rule does not serialise.
  pub fn record(&self) -> Result<SelectionRecord, LifecycleError> {
    let rule = serde_json::to_value(&self.rule).map_err(|error| LifecycleError::Cursor(error.to_string()))?;

    Ok(SelectionRecord {
      rule,
      evaluations: self
        .history
        .iter()
        .map(|&HistoryEntry(unit, value, scorecard)| Evaluation { unit, value, scorecard })
        .collect(),
      winner: self.best(),
    })
  }
}

/// The metric of `card` named `metric`, as Verdict tags names (`{"metric": "rank_percentile"}`), or for a balanced
/// top-K the card's `balanced` entry at that cut; `None` when the card does not read or holds no such metric.
pub(super) fn metric_of(card: &str, metric: MetricName) -> Option<serde_json::Value> {
  let card: serde_json::Value = serde_json::from_str(card).ok()?;

  if let MetricName::BalancedTop(k) = metric {
    return card
      .get("balanced")?
      .as_array()?
      .iter()
      .find(|entry| entry.pointer("/top/k").and_then(serde_json::Value::as_u64) == Some(u64::from(k)))
      .cloned();
  }

  let wanted = serde_json::to_value(metric).ok()?;

  card
    .get("metrics")?
    .as_array()?
    .iter()
    .find(|entry| entry.get("name") == Some(&wanted))
    .cloned()
}

#[cfg(test)]
mod tests {
  use super::*;

  /// A key for the `n`-th evaluation.
  fn key(n: u8) -> Key {
    blake3::hash(&[n]).into()
  }

  #[test]
  fn a_tie_keeps_the_earliest_best_and_patience_counts_from_it() {
    let mut selection = Selection::new(SelectionRule {
      metric: MetricName::RankPercentile,
      patience: 2,
    });

    assert!(selection.offer(10, 0.6, key(0)));
    assert!(!selection.offer(20, 0.6, key(1)), "a tie is not a new best");
    assert!(!selection.exhausted());
    assert!(!selection.offer(30, 0.5, key(2)));

    assert!(selection.exhausted(), "two evaluations without improvement");
    assert_eq!(selection.best().map(|best| best.unit), Some(10));
  }

  #[test]
  fn a_value_that_is_not_finite_never_wins() {
    let mut selection = Selection::new(SelectionRule::default());

    assert!(!selection.offer(1, f64::NAN, key(0)));
    assert!(selection.offer(2, 0.1, key(1)));
    assert!(!selection.offer(3, f64::INFINITY, key(2)));
  }

  #[test]
  fn the_cursor_reads_back_to_the_same_selection() -> Result<(), LifecycleError> {
    let mut selection = Selection::new(SelectionRule::default());
    selection.offer(4, 0.2, key(0));
    selection.offer(8, 0.7, key(1));
    selection.published(key(9));
    selection.offer(12, 0.7, key(2));

    let back = Selection::from_cursor(SelectionRule::default(), &selection.cursor()?)?;

    assert_eq!(back, selection);
    assert_eq!(
      back.best().map(|best| best.scorecard),
      Some(key(1)),
      "the value is stored with its key"
    );

    Ok(())
  }

  #[test]
  fn a_selection_on_balanced_top_k_reads_back_from_its_cursor_and_its_rule() -> Result<(), Box<dyn std::error::Error>> {
    let rule = SelectionRule {
      metric: MetricName::BalancedTop(10),
      patience: 10,
    };
    let mut selection = Selection::new(rule.clone());
    selection.offer(4, 0.05, key(0));

    let cursor = selection.cursor()?;
    let back = Selection::from_cursor(rule.clone(), &cursor)?;

    assert_eq!(cursor["metric"], "balanced_top-10");
    assert_eq!(back, selection);
    assert_eq!(
      serde_json::from_value::<SelectionRule>(serde_json::to_value(&rule)?)?,
      rule
    );

    Ok(())
  }

  #[test]
  fn the_rule_and_the_cursor_write_the_metric_as_before() -> Result<(), Box<dyn std::error::Error>> {
    let mut selection = Selection::new(SelectionRule::default());
    selection.offer(4, 0.25, key(0));

    assert_eq!(
      serde_json::to_string(selection.rule())?,
      r#"{"metric":"rank_percentile","patience":0}"#
    );
    assert_eq!(selection.cursor()?["metric"], "rank_percentile");

    let card =
      r#"{"metrics":[{"name":{"metric":"mrr"},"value":0.5},{"name":{"metric":"rank_percentile"},"value":0.7}]}"#;
    let named = metric_of(card, selection.rule().metric).ok_or("the card holds the metric")?;

    assert_eq!(named["value"], 0.7);

    Ok(())
  }
}
