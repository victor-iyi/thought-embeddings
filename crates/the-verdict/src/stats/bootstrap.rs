//! Percentile bootstrap intervals of a mean over per-query values, plain and paired.

use std::fmt;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_store::Cancel;

use super::rng::Bound;
use super::{Stream, as_f64};
use crate::VerdictError;

/// A confidence interval and its level.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Interval {
  /// The lower bound.
  pub low: f64,
  /// The upper bound.
  pub high: f64,
  /// The confidence level, 0.95 for a 95% interval.
  pub level: f64,
}

impl Interval {
  /// An interval with unknown bounds (no values to resample).
  #[must_use]
  pub const fn unknown(level: f64) -> Self {
    Self {
      low: f64::NAN,
      high: f64::NAN,
      level,
    }
  }

  /// Whether the whole interval lies strictly above `x`.
  #[must_use]
  pub fn above(&self, x: f64) -> bool {
    self.low > x
  }
}

impl fmt::Display for Interval {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "[{:.4}, {:.4}] ({}% CI)",
      self.low,
      self.high,
      (self.level * 100.0).round()
    )
  }
}

/// How a bootstrap resamples.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bootstrap {
  /// The number of resamples.
  pub resamples: u32,
  /// The confidence level of the interval.
  pub level: f64,
  /// The seed; resample `b` reads stream `b` under it.
  pub seed: u64,
}

impl Default for Bootstrap {
  fn default() -> Self {
    Self {
      resamples: 2000,
      level: 0.95,
      seed: 0,
    }
  }
}

/// The mean of every column in each resample, `table[column][resample]`: each resample's query indexes are drawn
/// once, from its own stream, and every column is summed over them, so a column's means do not depend on which
/// other columns share the pass, nor on the thread count. `None` once `cancel` fires.
///
/// The columns must have one length; the caller checks it.
fn resample_table(columns: &[&[f64]], options: &Bootstrap, cancel: &Cancel) -> Option<Vec<Vec<f64>>> {
  let n = columns.first().map_or(0, |column| column.len());
  let width = columns.len();
  let resamples = options.resamples as usize;
  let divisor = as_f64(n);

  // The rejection threshold depends only on `n`: one division here, not one per draw.
  let bound = Bound::new(n as u64)?;

  // Resample-major scratch, one row of `width` means per resample, written in place by the thread that owns it.
  let mut rows = vec![0.0; resamples * width];

  let finished = rows.par_chunks_mut(width).enumerate().all(|(resample, row)| {
    // One relaxed load per resample, each of which draws `n` indexes.
    if cancel.is_cancelled() {
      return false;
    }

    let mut stream = Stream::new(options.seed, resample as u64);
    let mut next = || usize::try_from(stream.below_bound(bound)).unwrap_or(0);

    // A column's sum adds its values in draw order whatever the width, so the means match every other width.
    match *columns {
      [only] => {
        let mut sum = 0.0;

        for _ in 0..n {
          sum += only[next()];
        }

        row[0] = sum / divisor;
      }
      [first, second] => {
        let (mut x, mut y) = (0.0, 0.0);

        for _ in 0..n {
          let index = next();

          x += first[index];
          y += second[index];
        }

        row[0] = x / divisor;
        row[1] = y / divisor;
      }
      _ => {
        for _ in 0..n {
          let index = next();

          for (sum, column) in row.iter_mut().zip(columns) {
            *sum += column[index];
          }
        }

        for sum in row.iter_mut() {
          *sum /= divisor;
        }
      }
    }

    true
  });

  if !finished {
    return None;
  }

  let table = (0..width)
    .map(|column| rows.iter().skip(column).step_by(width).copied().collect())
    .collect();

  Some(table)
}

/// The percentile interval of resample statistics: their `(1 - level) / 2` and `(1 + level) / 2` quantiles.
pub(super) fn percentile_interval(mut statistics: Vec<f64>, level: f64) -> Interval {
  statistics.sort_unstable_by(f64::total_cmp);

  let tail = (1.0 - level) / 2.0;

  Interval {
    low: quantile(&statistics, tail),
    high: quantile(&statistics, 1.0 - tail),
    level,
  }
}

/// Bootstrap intervals of several columns from one pass of resamples: each column's plain interval and, for each
/// pair `(a, b)` of `pairs`, the paired interval of `a - b` (the difference of the two resample means).
///
/// One draw of indexes per resample serves every column, so a scorecard's model, floors and metrics cost one pass.
///
/// # Errors
///
/// [`VerdictError::Unpaired`] when the columns differ in length or a pair names a column past them,
/// [`VerdictError::Cancelled`] when `cancel` fired.
pub(crate) fn interval_table(
  columns: &[&[f64]],
  pairs: &[(usize, usize)],
  options: &Bootstrap,
  cancel: &Cancel,
) -> Result<(Vec<Interval>, Vec<Interval>), VerdictError> {
  let n = columns.first().map_or(0, |column| column.len());

  if let Some(column) = columns.iter().find(|column| column.len() != n) {
    return Err(VerdictError::Unpaired(format!(
      "columns of {n} and {} values in one bootstrap",
      column.len()
    )));
  }

  if let Some(&(a, b)) = pairs.iter().find(|&&(a, b)| a >= columns.len() || b >= columns.len()) {
    return Err(VerdictError::Unpaired(format!(
      "pair ({a}, {b}) of {} columns",
      columns.len()
    )));
  }

  if n == 0 || options.resamples == 0 {
    let unknown = |count: usize| vec![Interval::unknown(options.level); count];

    return Ok((unknown(columns.len()), unknown(pairs.len())));
  }

  let table = resample_table(columns, options, cancel).ok_or(VerdictError::Cancelled)?;

  let paired = pairs
    .iter()
    .map(|&(a, b)| {
      let differences = table[a].iter().zip(&table[b]).map(|(x, y)| x - y).collect();

      percentile_interval(differences, options.level)
    })
    .collect();
  let plain = table
    .into_iter()
    .map(|means| percentile_interval(means, options.level))
    .collect();

  Ok((plain, paired))
}

/// The percentile bootstrap interval of the mean of `values`: `resamples` resamples with replacement, each drawn
/// from its own stream, and the quantiles of their means by linear interpolation between order statistics.
///
/// The interval does not depend on the thread count. It is unknown (NaN bounds) for no values or no resamples.
///
/// # Examples
///
/// ```
/// use the_verdict::{Bootstrap, bootstrap_ci};
///
/// let values: Vec<f64> = (0..200).map(|i| f64::from(i % 10) / 10.0).collect();
/// let interval = bootstrap_ci(&values, &Bootstrap::default());
///
/// assert!(interval.low < 0.45 && 0.45 < interval.high, "the mean is inside");
/// assert_eq!(interval.level, 0.95);
/// ```
#[must_use]
pub fn bootstrap_ci(values: &[f64], options: &Bootstrap) -> Interval {
  // A token that is never fired: this cannot be cancelled, so the interval is always there.
  bootstrap_interval(values, options, &Cancel::new()).unwrap_or(Interval::unknown(options.level))
}

/// [`bootstrap_ci`] that stops between resamples once `cancel` fires.
///
/// # Errors
///
/// [`VerdictError::Cancelled`] when `cancel` fired before the interval was done.
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{Bootstrap, VerdictError, bootstrap_interval};
///
/// let cancel = Cancel::new();
/// let values = vec![0.5; 100];
///
/// assert!(bootstrap_interval(&values, &Bootstrap::default(), &cancel).is_ok());
///
/// cancel.cancel();
///
/// assert!(matches!(bootstrap_interval(&values, &Bootstrap::default(), &cancel), Err(VerdictError::Cancelled)));
/// ```
pub fn bootstrap_interval(values: &[f64], options: &Bootstrap, cancel: &Cancel) -> Result<Interval, VerdictError> {
  let (plain, _) = interval_table(&[values], &[], options, cancel)?;

  Ok(plain.into_iter().next().unwrap_or(Interval::unknown(options.level)))
}

/// The paired bootstrap interval of the mean difference `score - floor` over the same queries: each resample draws
/// one set of query indexes for both and takes the difference of the two means, which is the bootstrap of the
/// per-query differences.
///
/// # Errors
///
/// [`VerdictError::Unpaired`] when the two vectors differ in length.
///
/// # Examples
///
/// ```
/// use the_verdict::{Bootstrap, paired_bootstrap_ci};
///
/// let score = vec![0.9; 50];
/// let floor = vec![0.5; 50];
/// let difference = paired_bootstrap_ci(&score, &floor, &Bootstrap::default())?;
///
/// assert!(difference.above(0.0));
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn paired_bootstrap_ci(score: &[f64], floor: &[f64], options: &Bootstrap) -> Result<Interval, VerdictError> {
  paired_bootstrap_interval(score, floor, options, &Cancel::new())
}

/// [`paired_bootstrap_ci`] that stops between resamples once `cancel` fires.
///
/// # Errors
///
/// [`VerdictError::Unpaired`] when the two vectors differ in length, [`VerdictError::Cancelled`] when `cancel` fired.
pub fn paired_bootstrap_interval(
  score: &[f64],
  floor: &[f64],
  options: &Bootstrap,
  cancel: &Cancel,
) -> Result<Interval, VerdictError> {
  if score.len() != floor.len() {
    return Err(VerdictError::Unpaired(format!(
      "{} scored values but {} floor values",
      score.len(),
      floor.len()
    )));
  }

  let (_, paired) = interval_table(&[score, floor], &[(0, 1)], options, cancel)?;

  Ok(paired.into_iter().next().unwrap_or(Interval::unknown(options.level)))
}

/// The `q` quantile of sorted values by linear interpolation between order statistics: virtual index `(n - 1) q`,
/// and the interpolation written from the nearer of the two values, so `q = 1` gives the largest exactly. NaN for no
/// values.
///
/// # Examples
///
/// ```
/// use the_verdict::quantile;
///
/// assert_eq!(quantile(&[1.0, 2.0, 3.0, 4.0], 0.5), 2.5);
/// assert_eq!(quantile(&[1.0, 2.0, 3.0, 4.0], 1.0), 4.0);
/// ```
#[must_use]
pub fn quantile(sorted: &[f64], q: f64) -> f64 {
  let Some(last) = sorted.len().checked_sub(1) else {
    return f64::NAN;
  };

  let virtual_index = as_f64(last) * q;
  let floor = virtual_index.floor();

  #[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "an index inside 0..=last"
  )]
  let below = (floor.max(0.0) as usize).min(last);
  let above = (below + 1).min(last);
  let t = virtual_index - floor;
  let (a, b) = (sorted[below], sorted[above]);
  let difference = b - a;

  if t >= 0.5 {
    b - difference * (1.0 - t)
  } else {
    a + difference * t
  }
}
