//! [`LosoSummary`]: a leave-one-subject-out sweep's folds summarised per metric, with the basis they share; and
//! [`plan_summary`]: the summary of every (arm, seed) of a plan, read from its runs' reports.

use std::collections::BTreeMap;
use std::fmt;
use std::mem::discriminant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_store::{Cancel, Key, Store};

use crate::artifacts::report::read_report;
use crate::metric::nan_f64;
use crate::stats::{as_f64, mean};
use crate::{Basis, FitBasis, GallerySpec, MetricName, ModelFit, Positives, Queries, Scorecard, VerdictError};

/// The significance level the per-fold top-1 binomial tail is counted at.
pub const FOLD_ALPHA: f64 = 0.05;

/// One metric across folds: mean, sample deviation, range, and the mean chance level.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Spread {
  /// Which metric.
  pub name: MetricName,
  /// The folds with a value (NaN folds are left out).
  pub folds: usize,
  /// The mean over those folds.
  #[serde(deserialize_with = "nan_f64")]
  pub mean: f64,
  /// The sample standard deviation (n - 1), NaN below two folds.
  #[serde(deserialize_with = "nan_f64")]
  pub sd: f64,
  /// The smallest fold value.
  #[serde(deserialize_with = "nan_f64")]
  pub min: f64,
  /// The largest fold value.
  #[serde(deserialize_with = "nan_f64")]
  pub max: f64,
  /// The mean of the folds' chance levels.
  #[serde(deserialize_with = "nan_f64")]
  pub chance: f64,
}

impl fmt::Display for Spread {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "{} over {} folds: mean {:.4}, sd {:.4}, range {:.4} to {:.4}, chance {:.4}",
      self.name, self.folds, self.mean, self.sd, self.min, self.max, self.chance
    )
  }
}

/// What one fold of a sweep was scored on, beyond what every fold shares.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FoldBasis {
  /// The fold's gallery key.
  pub gallery_key: String,
  /// The fold's query counts.
  pub queries: Queries,
  /// What was fitted for the fold.
  pub fit: FitBasis,
  /// What the fold's model was trained on.
  pub model: ModelFit,
}

impl fmt::Display for FoldBasis {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let key = self.gallery_key.get(..12).unwrap_or(&self.gallery_key);
    let queries = &self.queries;

    write!(
      f,
      "key {key}: {} of {} queries scored ({} excluded for no positive, {} unlabelled, {} non-finite); {}; {}",
      queries.scored,
      queries.total,
      queries.excluded_no_positive,
      queries.unlabelled,
      queries.non_finite,
      self.fit,
      match &self.model {
        ModelFit::Undeclared => "model fit undeclared".to_owned(),
        ModelFit::Declared { trained_on } => format!("model trained on {} subjects", trained_on.len()),
      }
    )
  }
}

/// A leave-one-subject-out sweep: the basis its folds share, each fold's own, per metric the spread over folds, and
/// how many folds' top-1 beat chance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LosoSummary {
  /// The number of folds.
  pub folds: usize,
  /// The dataset every fold names.
  pub dataset: String,
  /// The gallery every fold ranks in.
  pub gallery: GallerySpec,
  /// Which candidates count as correct in every fold.
  pub positives: Positives,
  /// Each fold's gallery key, query counts, fit and model fit, in fold order.
  pub per_fold: Vec<FoldBasis>,
  /// The scored queries over all folds: the sum of the folds' denominators.
  pub denominator: usize,
  /// Each metric's spread, in scorecard order.
  pub spreads: Vec<Spread>,
  /// Folds whose top-1 binomial tail is below [`FOLD_ALPHA`].
  pub top1_significant: usize,
  /// Folds whose top-1 is above its chance level (a plain comparison).
  pub top1_above_chance: usize,
}

impl LosoSummary {
  /// Summarises one scorecard per fold, refusing folds that were not scored on one basis.
  ///
  /// # Errors
  ///
  /// [`VerdictError::NotApplicable`] for no folds or a fold without metrics; [`VerdictError::MixedFolds`] when the
  /// folds disagree on the dataset, gallery, positives or kind of fit, or some declared the model's training set and
  /// others did not.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::{LosoSummary, VerdictError};
  ///
  /// assert!(matches!(LosoSummary::from_folds(&[]), Err(VerdictError::NotApplicable(_))));
  /// ```
  pub fn from_folds(folds: &[Scorecard]) -> Result<Self, VerdictError> {
    let bases = folds
      .iter()
      .enumerate()
      .map(|(fold, card)| {
        card
          .metrics
          .first()
          .map(|metric| &metric.basis)
          .ok_or_else(|| VerdictError::NotApplicable(format!("fold {fold} has no metrics")))
      })
      .collect::<Result<Vec<&Basis>, _>>()?;

    let first = *bases
      .first()
      .ok_or_else(|| VerdictError::NotApplicable("a sweep needs at least one fold".into()))?;

    for (fold, basis) in bases.iter().enumerate() {
      let disagreement = if basis.dataset != first.dataset {
        Some(format!("dataset `{}` against `{}`", basis.dataset, first.dataset))
      } else if basis.gallery != first.gallery {
        Some(format!(
          "a {} gallery against a {} gallery",
          basis.gallery, first.gallery
        ))
      } else if basis.positives != first.positives {
        Some(format!("positives `{}` against `{}`", basis.positives, first.positives))
      } else if discriminant(&basis.fit) != discriminant(&first.fit) {
        Some(format!("{} against {}", basis.fit, first.fit))
      } else if basis.model.is_declared() != first.model.is_declared() {
        Some(format!("{} against {}", basis.model, first.model))
      } else {
        None
      };

      if let Some(disagreement) = disagreement {
        return Err(VerdictError::MixedFolds(format!("fold {fold} has {disagreement}")));
      }
    }

    let mut names: Vec<MetricName> = Vec::new();

    for metric in folds.iter().flat_map(|card| &card.metrics) {
      if !names.contains(&metric.name) {
        names.push(metric.name);
      }
    }

    let spreads = names.into_iter().map(|name| spread(folds, name)).collect();
    let top1 = || folds.iter().filter_map(|card| card.metric(MetricName::Top(1)));
    let per_fold: Vec<FoldBasis> = bases
      .iter()
      .map(|basis| FoldBasis {
        gallery_key: basis.gallery_key.clone(),
        queries: basis.queries,
        fit: basis.fit,
        model: basis.model.clone(),
      })
      .collect();

    Ok(Self {
      folds: folds.len(),
      dataset: first.dataset.clone(),
      gallery: first.gallery,
      positives: first.positives,
      denominator: bases.iter().map(|basis| basis.denominator).sum(),
      per_fold,
      spreads,
      top1_significant: top1().filter(|metric| metric.p.is_some_and(|p| p < FOLD_ALPHA)).count(),
      top1_above_chance: top1().filter(|metric| metric.value > metric.chance).count(),
    })
  }
}

/// The spread of `name` over the folds that report it.
fn spread(folds: &[Scorecard], name: MetricName) -> Spread {
  let metrics: Vec<_> = folds.iter().filter_map(|card| card.metric(name)).collect();
  let values: Vec<f64> = metrics
    .iter()
    .map(|metric| metric.value)
    .filter(|value| !value.is_nan())
    .collect();
  let chances: Vec<f64> = metrics
    .iter()
    .map(|metric| metric.chance)
    .filter(|value| !value.is_nan())
    .collect();

  let mean_value = mean(&values);
  let sd = if values.len() < 2 {
    f64::NAN
  } else {
    (values.iter().map(|value| (value - mean_value).powi(2)).sum::<f64>() / as_f64(values.len() - 1)).sqrt()
  };

  Spread {
    name,
    folds: values.len(),
    mean: mean_value,
    sd,
    min: values.iter().copied().reduce(f64::min).unwrap_or(f64::NAN),
    max: values.iter().copied().reduce(f64::max).unwrap_or(f64::NAN),
    chance: mean(&chances),
  }
}

impl fmt::Display for LosoSummary {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "{} folds of {} on a {} gallery, positives: {}; {} scored queries in all; top-1 above chance in {}, binomial \
       p < {FOLD_ALPHA} in {}",
      self.folds,
      self.dataset,
      self.gallery,
      self.positives,
      self.denominator,
      self.top1_above_chance,
      self.top1_significant
    )?;

    if self.per_fold.iter().any(|fold| !fold.model.is_declared()) {
      write!(f, "\n  {}", ModelFit::Undeclared)?;
    }

    for spread in &self.spreads {
      write!(f, "\n  {spread}")?;
    }

    for (fold, basis) in self.per_fold.iter().enumerate() {
      write!(f, "\n  fold {fold}: {basis}")?;
    }

    Ok(())
  }
}

/// One cell of a plan: one run of an arm with a seed, holding one subject out, and its report once evaluated.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanCell {
  /// The arm's name.
  pub arm: String,
  /// The run's seed.
  pub seed: u64,
  /// The held-out subject.
  pub held_out: String,
  /// The run's `train.report` artifact; `None` until the run is evaluated.
  pub report: Option<Key>,
}

/// A plan's summary for one gallery label: one group per (arm, seed), in (arm, seed) order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanSummary {
  /// The gallery label every group summarises.
  pub label: String,
  /// The groups.
  pub groups: Vec<PlanGroup>,
}

/// One (arm, seed) of a plan: the leave-one-subject-out summary of its scored cells and every cell it lacks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanGroup {
  /// The arm.
  pub arm: String,
  /// The seed.
  pub seed: u64,
  /// The held-out subject of each fold of `summary`, in fold order.
  pub held_out: Vec<String>,
  /// The cells without a card of the label, each with why: counted, never skipped.
  pub missing: Vec<MissingCell>,
  /// The summary of the scored cells; `None` when none has a card.
  pub summary: Option<LosoSummary>,
  /// The card of each fold of `summary`, in the order of `held_out`, so a host lists them without reading the reports
  /// again. Not serialised: each card is stored in its run's report.
  #[serde(skip)]
  pub cards: Vec<Scorecard>,
}

/// A cell a summary lacks, and why.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissingCell {
  /// The held-out subject.
  pub held_out: String,
  /// Why there is no card: no report yet, a report missing from the store, or no card of the label.
  pub reason: String,
  /// The same reason, as a closed set a host can branch on.
  pub why: MissingReason,
}

/// Why a cell of a plan has no card to summarise.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum MissingReason {
  /// The cell has no report: its run is not finished, or finished and not evaluated yet.
  NoReport,
  /// The cell names a report the store does not hold.
  ReportAbsent {
    /// The report's key.
    report: Key,
  },
  /// The cell's report has no card of the summary's label.
  NoCard {
    /// The report's key.
    report: Key,
  },
}

impl PlanSummary {
  /// Every cell the summary could not score, with its group, in group order and then cell order; empty when every
  /// cell of the plan is scored.
  pub fn unscored(&self) -> impl Iterator<Item = (&PlanGroup, &MissingCell)> {
    self
      .groups
      .iter()
      .flat_map(|group| group.missing.iter().map(move |cell| (group, cell)))
  }

  /// Whether every cell of the plan has a card of the label, so the summary covers the whole plan.
  #[must_use]
  pub fn is_complete(&self) -> bool {
    self.groups.iter().all(|group| group.missing.is_empty())
  }
}

impl PlanGroup {
  /// The group's cells: the scored ones and the missing ones.
  #[must_use]
  pub fn cells(&self) -> usize {
    self.held_out.len() + self.missing.len()
  }
}

/// Verdict's leave-one-subject-out summary per (arm, seed) of a plan for one gallery `label`: each cell's report read
/// with [`read_report`], its card of `label` taken, and a [`LosoSummary`] built per group from them, in cell order.
///
/// A cell without a report, whose report the store lacks, or whose report has no card of `label` is counted in its
/// group's `missing` with the reason, never skipped silently.
///
/// # Errors
///
/// As [`read_report`] for a report that does not read, as [`LosoSummary::from_folds`] for a group whose cards were
/// not scored on one basis, [`VerdictError::Store`] when the store fails and [`VerdictError::Cancelled`] when
/// `cancel` fires.
pub fn plan_summary(
  store: &Store,
  cells: &[PlanCell],
  label: &str,
  cancel: &Cancel,
) -> Result<PlanSummary, VerdictError> {
  // Each report is read and parsed on its own: split over the pool, collected in cell order.
  let cards: Vec<Result<Scorecard, MissingReason>> = cells
    .par_iter()
    .map(|cell| {
      cancel.check()?;

      let Some(report) = cell.report else {
        return Ok(Err(MissingReason::NoReport));
      };

      let Some(artifact) = store.get(&report)? else {
        return Ok(Err(MissingReason::ReportAbsent { report }));
      };

      let mut read = read_report(&artifact)?;

      Ok(
        read
          .cards
          .remove(label)
          .map(|(_, card)| card)
          .ok_or(MissingReason::NoCard { report }),
      )
    })
    .collect::<Result<_, VerdictError>>()?;

  let mut groups: BTreeMap<(&str, u64), Gathered> = BTreeMap::new();

  for (cell, card) in cells.iter().zip(cards) {
    let group = groups.entry((cell.arm.as_str(), cell.seed)).or_default();

    match card {
      Ok(card) => {
        group.held_out.push(cell.held_out.clone());
        group.scored.push(card);
      }
      Err(why) => group.missing.push(MissingCell {
        held_out: cell.held_out.clone(),
        reason: why.describe(label),
        why,
      }),
    }
  }

  let groups = groups
    .into_iter()
    .map(
      |(
        (arm, seed),
        Gathered {
          held_out,
          scored,
          missing,
        },
      )| {
        let summary = if scored.is_empty() {
          None
        } else {
          Some(LosoSummary::from_folds(&scored)?)
        };

        Ok(PlanGroup {
          arm: arm.to_owned(),
          seed,
          held_out,
          missing,
          summary,
          cards: scored,
        })
      },
    )
    .collect::<Result<_, VerdictError>>()?;

  Ok(PlanSummary {
    label: label.to_owned(),
    groups,
  })
}

impl MissingReason {
  /// The reason in words, for a summary of gallery `label`.
  #[must_use]
  pub fn describe(&self, label: &str) -> String {
    match self {
      Self::NoReport => "no report: the run is not finished, or not evaluated yet".to_owned(),
      Self::ReportAbsent { report } => format!("report {report} is not in the store"),
      Self::NoCard { report } => format!("report {report} has no card `{label}`"),
    }
  }
}

/// One (arm, seed)'s cells as they are read: the scored ones' held-out subjects and cards, and the missing ones.
#[derive(Default)]
struct Gathered {
  /// The held-out subject of each scored cell, in cell order.
  held_out: Vec<String>,
  /// The card of each scored cell, in the same order.
  scored: Vec<Scorecard>,
  /// The cells without a card.
  missing: Vec<MissingCell>,
}
