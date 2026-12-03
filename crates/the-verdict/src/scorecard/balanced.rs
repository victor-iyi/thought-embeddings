//! The balanced metrics of a word-level scorecard: balanced top-K at every cut-off, its bootstrap interval, and its
//! paired test against every floor on the same queries.

use std::fmt;

use serde::{Deserialize, Serialize};
use the_store::Cancel;

use super::intervals;
use crate::metric::{nan_f64, nan_interval};
use crate::rank::{KS, Ranking};
use crate::stats::Resampling;
use crate::{Balanced, Bootstrap, FloorSpec, Gallery, GallerySpec, Interval, VerdictError};

/// One floor beside a balanced top-K: its balanced value on the same queries and the paired bootstrap interval of
/// the model's value minus it.
///
/// # Examples
///
/// ```
/// use the_verdict::{BalancedFloor, Interval};
///
/// let floor = BalancedFloor {
///   floor: "frequency".into(),
///   value: 0.05,
///   difference: Interval { low: 0.004, high: 0.05, level: 0.95 },
///   cleared: true,
/// };
///
/// assert_eq!(floor.to_string(), "frequency 0.0500 (difference [0.0040, 0.0500] (95% CI), cleared)");
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BalancedFloor {
  /// The floor's name.
  pub floor: String,
  /// The floor's balanced value.
  #[serde(deserialize_with = "nan_f64")]
  pub value: f64,
  /// The paired bootstrap interval of the model's balanced value minus the floor's.
  #[serde(deserialize_with = "nan_interval")]
  pub difference: Interval,
  /// Whether that interval lies wholly above 0.
  pub cleared: bool,
}

impl fmt::Display for BalancedFloor {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let verdict = if self.cleared { "cleared" } else { "not cleared" };

    write!(
      f,
      "{} {:.4} (difference {}, {verdict})",
      self.floor, self.value, self.difference
    )
  }
}

/// One balanced top-K of a word-level scorecard: the model's [`Balanced`] value, its interval and its chance on the
/// scorecard's basis, and every floor on the same queries with the paired test against it.
///
/// The interval resamples words (each word's queries drawn together and weighing one), or sentences under a split
/// over stimuli; the paired tests draw the same resamples.
///
/// # Examples
///
/// ```
/// use the_verdict::{Balanced, BalancedFloor, BalancedMetric, Interval};
///
/// let metric = BalancedMetric {
///   top: Balanced { k: 10, value: 0.08, chance: 0.04, stimuli: 120, queries: 900, best_constant: 10.0 / 120.0 },
///   ci: Interval { low: 0.06, high: 0.10, level: 0.95 },
///   floors: vec![BalancedFloor {
///     floor: "frequency".into(),
///     value: 0.05,
///     difference: Interval { low: 0.01, high: 0.05, level: 0.95 },
///     cleared: true,
///   }],
/// };
///
/// assert_eq!(
///   metric.to_string(),
///   "balanced top-10 0.0800 [0.0600, 0.1000] (95% CI) (chance 0.0400, a query-blind ranking at most 0.0833; \
///    120 words, 900 queries)\n  frequency 0.0500 (difference [0.0100, 0.0500] (95% CI), cleared)"
/// );
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BalancedMetric {
  /// The model's balanced top-K, its chance and its denominator.
  pub top: Balanced,
  /// Its bootstrap interval.
  #[serde(default = "unknown_interval", deserialize_with = "nan_interval")]
  pub ci: Interval,
  /// Each floor on the same queries, in the card's floor order.
  #[serde(default)]
  pub floors: Vec<BalancedFloor>,
}

/// An interval of unknown bounds, for a card written before balanced intervals existed.
const fn unknown_interval() -> Interval {
  Interval::unknown(f64::NAN)
}

impl fmt::Display for BalancedMetric {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let top = &self.top;

    write!(
      f,
      "balanced top-{} {:.4} {} (chance {:.4}, a query-blind ranking at most {:.4}; {} words, {} queries)",
      top.k, top.value, self.ci, top.chance, top.best_constant, top.stimuli, top.queries
    )?;

    for floor in &self.floors {
      write!(f, "\n  {floor}")?;
    }

    Ok(())
  }
}

/// Whether a gallery's queries are words: a vocabulary, or a text gallery that carries word facts.
fn word_level(gallery: &Gallery) -> bool {
  matches!(gallery.spec(), GallerySpec::Vocab { .. }) || gallery.words().is_some()
}

/// The balanced top-K of `ranking` on a word-level `gallery` at every cut-off of [`KS`], each with its interval and
/// every floor of `floors` tested against it on the same queries; empty on any other gallery.
///
/// The bootstrap draws `units` (the sentences of a split over stimuli) when given, else words; each query weighs
/// `1 / n` for a word of `n` queries, so a resample's value is a balanced mean.
///
/// # Errors
///
/// [`VerdictError::Gallery`] from [`Balanced::of`] for a ranking without a cut-off; the bootstrap's errors.
pub(super) fn metrics(
  gallery: &Gallery,
  ranking: &Ranking,
  floors: &[(FloorSpec, Ranking)],
  units: Option<&Resampling>,
  bootstrap: &Bootstrap,
  cancel: &Cancel,
) -> Result<Vec<BalancedMetric>, VerdictError> {
  if !word_level(gallery) || ranking.scored() == 0 {
    return Ok(Vec::new());
  }

  let (words, weights) = Balanced::weights(ranking, gallery)?;
  let resampling = match units {
    Some(units) => units.clone().with_weights(weights)?,
    None => Resampling::by_keys(&words).with_weights(weights)?,
  };

  // Every cut-off's model and floor columns in one pass of resamples, as the unbalanced metrics are.
  let width = 1 + floors.len();
  let mut columns: Vec<&[f64]> = Vec::with_capacity(KS.len() * width);

  for &k in &KS {
    let missing = || VerdictError::Gallery(format!("top-{k} was not ranked"));

    columns.push(ranking.hits(k).ok_or_else(missing)?);

    for (_, floor) in floors {
      columns.push(floor.hits(k).ok_or_else(missing)?);
    }
  }

  let pairs: Vec<(usize, usize)> = (0..KS.len())
    .flat_map(|cut| (1..width).map(move |floor| (cut * width, cut * width + floor)))
    .collect();
  let (plain, paired) = intervals(&columns, &pairs, Some(&resampling), bootstrap, cancel)?;

  KS.iter()
    .enumerate()
    .map(|(cut, &k)| {
      let floors = floors
        .iter()
        .enumerate()
        .map(|(at, (spec, floor))| {
          let difference = paired[cut * floors.len() + at];

          Ok(BalancedFloor {
            floor: spec.name(),
            value: Balanced::of(floor, gallery, k)?.value,
            difference,
            cleared: difference.above(0.0),
          })
        })
        .collect::<Result<Vec<_>, VerdictError>>()?;

      Ok(BalancedMetric {
        top: Balanced::of(ranking, gallery, k)?,
        ci: plain[cut * width],
        floors,
      })
    })
    .collect()
}
