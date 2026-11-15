//! Statistics: a counter-based RNG, bootstrap intervals, exact binomial tails and permutation tests, and numpy's
//! generator for reproducing the reference's intervals.

pub(crate) mod binomial;
mod bootstrap;
mod lgamma;
mod numpy;
mod permutation;
mod rng;

#[cfg(test)]
mod tests;

pub use binomial::{binomial_tail, binomial_tail_python, round_half_even};
pub(crate) use bootstrap::interval_table;
pub use bootstrap::{
  Bootstrap, Interval, bootstrap_ci, bootstrap_interval, paired_bootstrap_ci, paired_bootstrap_interval, quantile,
};
pub use lgamma::lgamma;
pub use numpy::{NumpyRng, numpy_bootstrap_ci};
pub use permutation::{LabelPermutation, PermutationTest, label_permutation_test, sign_flip_test};
pub use rng::{Stream, draw};

/// A count as a float, exactly for every count below 2^53.
#[expect(
  clippy::cast_precision_loss,
  reason = "counts of queries, candidates and resamples stay far below 2^53"
)]
pub(crate) const fn as_f64(n: usize) -> f64 {
  n as f64
}

/// The mean of `values`, NaN when there are none.
pub(crate) fn mean(values: &[f64]) -> f64 {
  if values.is_empty() {
    return f64::NAN;
  }

  values.iter().sum::<f64>() / as_f64(values.len())
}

/// numpy's median: the middle value, or the mean of the two middle values; NaN when there are none. Reorders
/// `values`.
pub(crate) fn median(values: &mut [f64]) -> f64 {
  if values.is_empty() {
    return f64::NAN;
  }

  values.sort_unstable_by(f64::total_cmp);
  let middle = values.len() / 2;

  if values.len() % 2 == 1 {
    values[middle]
  } else {
    f64::midpoint(values[middle - 1], values[middle])
  }
}
