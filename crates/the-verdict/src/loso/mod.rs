//! [`LosoSummary`]: a leave-one-subject-out sweep's folds summarised per metric, with the basis they share; and
//! ([`plan`]) the summary of every (arm, seed) of a plan, read from its runs' reports.

mod plan;
#[cfg(test)]
mod tests;

use std::fmt;
use std::mem::discriminant;

pub use plan::{
  MissingCell, MissingReason, PlanCell, PlanGroup, PlanSummary, plan_card, plan_summaries, plan_summary,
  plan_summary_from_cards,
};
use serde::{Deserialize, Serialize};
use the_store::Key;

use crate::gallery::short_key;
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
  pub gallery_key: Key,
  /// The fold's query counts.
  pub queries: Queries,
  /// What was fitted for the fold.
  pub fit: FitBasis,
  /// What the fold's model was trained on.
  pub model: ModelFit,
}

impl fmt::Display for FoldBasis {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let key = short_key(&self.gallery_key);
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
        gallery_key: basis.gallery_key,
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
