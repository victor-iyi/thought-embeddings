//! Verdict's scorecards as frames: one row per run, gallery and metric with its basis, chance and floors counted,
//! and one row per floor comparison. A row never leaves without its chance level and basis.

use polars::prelude::{DataFrame, NamedFrom, Series};
use the::store::Key;
use the::train::RunSpec;
use the::verdict::Scorecard;

use crate::error::NbResult;
use crate::frames::{frame, short};

/// Which run a card belongs to, as the rows name it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunLabel {
  /// The run id: the first 16 hex digits of its key.
  pub run: String,
  /// The run's name: `experiment/arm/dataset/protocol/held-out/seed`.
  pub name: String,
  /// The arm.
  pub arm: String,
  /// The seed.
  pub seed: u64,
  /// The held-out subjects (joined with `+`).
  pub held_out: String,
  /// Whether the run is a scratch run (outside the catalogue).
  pub scratch: bool,
  /// Whether the run was made on a demo or fixture workspace.
  pub fixture: bool,
}

impl RunLabel {
  /// The label of the run `key`, made from `spec`; `fixture` marks a run of a demo or fixture workspace.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// # fn label(run: &the_notebook::the::train::FinishedRun, spec: &the_notebook::the::train::RunSpec) {
  /// let label = the_notebook::report::RunLabel::new(&run.key(), spec, true);
  ///
  /// assert_eq!(label.arm, spec.arm);
  /// # }
  /// ```
  #[must_use]
  pub fn new(key: &Key, spec: &RunSpec, fixture: bool) -> Self {
    Self {
      run: short(&key.to_hex()).to_owned(),
      name: spec.name(),
      arm: spec.arm.clone(),
      seed: spec.seed,
      held_out: spec.held_out.clone(),
      scratch: spec.scratch,
      fixture,
    }
  }
}

/// Rows of scorecards, gathered card by card, then turned into frames.
#[derive(Debug, Default)]
pub struct CardRows {
  /// One entry per metric row: the run, the gallery label and the metric.
  metrics: Vec<(RunLabel, String, the::verdict::Metric)>,
}

impl CardRows {
  /// No rows yet.
  #[must_use]
  pub fn new() -> Self {
    Self::default()
  }

  /// Adds every metric of `card`, gallery `label`, of the run `run`.
  pub fn push(&mut self, run: &RunLabel, label: &str, card: &Scorecard) {
    for metric in &card.metrics {
      self.metrics.push((run.clone(), label.to_owned(), metric.clone()));
    }
  }

  /// One row per run, gallery and metric: `run`, `name`, `arm`, `seed`, `held_out`, `scratch`, `fixture`, `label`,
  /// `metric`, `value`, `ci_low`, `ci_high`, `ci_level`, `chance`, `lift`, `p`, `floors_cleared`, `floors_total`,
  /// `dataset`, `gallery`, `denominator`, `basis` (Verdict's own sentence).
  ///
  /// # Errors
  ///
  /// A polars error when the frame cannot be built.
  pub fn scores(&self) -> NbResult<DataFrame> {
    let rows = &self.metrics;
    let run = |pick: fn(&RunLabel) -> String| rows.iter().map(|(run, _, _)| pick(run)).collect::<Vec<_>>();
    let metric = |pick: fn(&the::verdict::Metric) -> f64| rows.iter().map(|(_, _, m)| pick(m)).collect::<Vec<_>>();

    frame(vec![
      Series::new("run".into(), run(|r| r.run.clone())).into(),
      Series::new("name".into(), run(|r| r.name.clone())).into(),
      Series::new("arm".into(), run(|r| r.arm.clone())).into(),
      Series::new("seed".into(), rows.iter().map(|(r, _, _)| r.seed).collect::<Vec<_>>()).into(),
      Series::new("held_out".into(), run(|r| r.held_out.clone())).into(),
      Series::new(
        "scratch".into(),
        rows.iter().map(|(r, _, _)| r.scratch).collect::<Vec<_>>(),
      )
      .into(),
      Series::new(
        "fixture".into(),
        rows.iter().map(|(r, _, _)| r.fixture).collect::<Vec<_>>(),
      )
      .into(),
      Series::new(
        "label".into(),
        rows.iter().map(|(_, l, _)| l.clone()).collect::<Vec<_>>(),
      )
      .into(),
      Series::new(
        "metric".into(),
        rows
          .iter()
          .map(|(_, _, m)| crate::metrics::name(m.name))
          .collect::<Vec<_>>(),
      )
      .into(),
      Series::new("value".into(), metric(|m| m.value)).into(),
      Series::new("ci_low".into(), metric(|m| m.ci.low)).into(),
      Series::new("ci_high".into(), metric(|m| m.ci.high)).into(),
      Series::new("ci_level".into(), metric(|m| m.ci.level)).into(),
      Series::new("chance".into(), metric(|m| m.chance)).into(),
      Series::new("lift".into(), metric(the::verdict::Metric::lift)).into(),
      Series::new("p".into(), rows.iter().map(|(_, _, m)| m.p).collect::<Vec<_>>()).into(),
      Series::new("floors_cleared".into(), counts(rows, |m| m.cleared().count())).into(),
      Series::new("floors_total".into(), counts(rows, |m| m.floors.len())).into(),
      Series::new(
        "dataset".into(),
        rows.iter().map(|(_, _, m)| m.basis.dataset.clone()).collect::<Vec<_>>(),
      )
      .into(),
      Series::new(
        "gallery".into(),
        rows
          .iter()
          .map(|(_, _, m)| m.basis.gallery.to_string())
          .collect::<Vec<_>>(),
      )
      .into(),
      Series::new("denominator".into(), counts(rows, |m| m.basis.denominator)).into(),
      Series::new(
        "basis".into(),
        rows.iter().map(|(_, _, m)| m.basis.to_string()).collect::<Vec<_>>(),
      )
      .into(),
    ])
  }

  /// One row per metric and floor: `run`, `label`, `metric`, `floor`, `floor_value`, `value`, `diff_low`,
  /// `diff_high`, `cleared`. The floor is compared on the metric's own queries.
  ///
  /// # Errors
  ///
  /// A polars error when the frame cannot be built.
  pub fn floors(&self) -> NbResult<DataFrame> {
    let rows: Vec<_> = self
      .metrics
      .iter()
      .flat_map(|(run, label, metric)| metric.floors.iter().map(move |floor| (run, label, metric, floor)))
      .collect();

    frame(vec![
      Series::new("run".into(), rows.iter().map(|r| r.0.run.clone()).collect::<Vec<_>>()).into(),
      Series::new("label".into(), rows.iter().map(|r| r.1.clone()).collect::<Vec<_>>()).into(),
      Series::new(
        "metric".into(),
        rows.iter().map(|r| crate::metrics::name(r.2.name)).collect::<Vec<_>>(),
      )
      .into(),
      Series::new(
        "floor".into(),
        rows.iter().map(|r| r.3.floor.to_string()).collect::<Vec<_>>(),
      )
      .into(),
      Series::new("floor_value".into(), rows.iter().map(|r| r.3.value).collect::<Vec<_>>()).into(),
      Series::new("value".into(), rows.iter().map(|r| r.2.value).collect::<Vec<_>>()).into(),
      Series::new(
        "diff_low".into(),
        rows.iter().map(|r| r.3.difference.low).collect::<Vec<_>>(),
      )
      .into(),
      Series::new(
        "diff_high".into(),
        rows.iter().map(|r| r.3.difference.high).collect::<Vec<_>>(),
      )
      .into(),
      Series::new("cleared".into(), rows.iter().map(|r| r.3.cleared).collect::<Vec<_>>()).into(),
    ])
  }
}

/// A count per row, as `u64`.
fn counts(rows: &[(RunLabel, String, the::verdict::Metric)], count: fn(&the::verdict::Metric) -> usize) -> Vec<u64> {
  rows
    .iter()
    .map(|(_, _, metric)| u64::try_from(count(metric)).unwrap_or(u64::MAX))
    .collect()
}
