//! Exact binomial upper tails: Python's form (for parity) and a tail summed in log space (for metrics).

use super::as_f64;
use super::lgamma::lgamma;

/// Rounds half to even, as Python's `round` does: `round_half_even(2.5) == 2.0`, `round_half_even(3.5) == 4.0`.
///
/// # Examples
///
/// ```
/// use the_verdict::round_half_even;
///
/// assert_eq!(round_half_even(2.5), 2.0);
/// assert_eq!(round_half_even(3.5), 4.0);
/// assert_eq!(round_half_even(2.6), 3.0);
/// ```
#[must_use]
pub fn round_half_even(x: f64) -> f64 {
  x.round_ties_even()
}

/// The log of the binomial probability of `i` successes in `n` trials, with `ln p` and `ln (1 - p)` given, in the
/// order Python evaluates `lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + i ln p + (n - i) ln q`.
fn log_pmf(log_n: f64, n: u64, i: u64, log_p: f64, log_q: f64) -> f64 {
  #[expect(clippy::cast_precision_loss, reason = "trial counts stay far below 2^53")]
  let (n_f, i_f) = (n as f64, i as f64);

  log_n - lgamma(i_f + 1.0) - lgamma(n_f - i_f + 1.0) + i_f * log_p + (n_f - i_f) * log_q
}

/// Python's `sum` over floats (3.12 and later): Neumaier's compensated summation, the compensation added last only
/// when it is finite and non-zero.
fn neumaier_sum(values: impl Iterator<Item = f64>) -> f64 {
  let (mut sum, mut compensation) = (0.0_f64, 0.0_f64);

  for x in values {
    let t = sum + x;

    if sum.abs() >= x.abs() {
      compensation += (sum - t) + x;
    } else {
      compensation += (x - t) + sum;
    }

    sum = t;
  }

  if compensation != 0.0 && compensation.is_finite() {
    sum + compensation
  } else {
    sum
  }
}

/// The probability of `hits` or more successes in `n` trials at rate `p`, exactly as the Python reference computes
/// it: one minus the lower tail, so values below about 1e-16 collapse to 0.
///
/// The same early returns: 1 when `n <= 0`, `p` is not finite or not positive, or `hits <= 0`; `p` is clipped to 1,
/// and 1 is returned there. Use [`binomial_tail`] for metrics; this one exists to reproduce reported numbers.
///
/// # Examples
///
/// ```
/// use the_verdict::binomial_tail_python;
///
/// // Three or more heads in three fair tosses.
/// assert!((binomial_tail_python(3, 3, 0.5) - 0.125).abs() < 1e-15);
/// assert_eq!(binomial_tail_python(0, 3, 0.5), 1.0);
/// ```
#[must_use]
pub fn binomial_tail_python(hits: i64, n: i64, p: f64) -> f64 {
  if n <= 0 || !p.is_finite() || p <= 0.0 || hits <= 0 {
    return 1.0;
  }

  let p = p.min(1.0);

  if p >= 1.0 {
    return 1.0;
  }

  // Both are positive here.
  let (n, hits) = (n.unsigned_abs(), hits.unsigned_abs());
  let (log_p, log_q) = (p.ln(), (1.0 - p).ln());

  #[expect(clippy::cast_precision_loss, reason = "trial counts stay far below 2^53")]
  let log_n = lgamma(n as f64 + 1.0);

  let below = neumaier_sum((0..hits.min(n + 1)).map(|i| log_pmf(log_n, n, i, log_p, log_q).exp()));

  (1.0 - below).clamp(0.0, 1.0)
}

/// The probability of `hits` or more successes in `n` trials at rate `p`, summed over the upper tail in log space,
/// so a small tail keeps its digits (no collapse to 0 below 1e-16).
///
/// 1 when `hits` is 0 or `p` is not a number; 0 when `hits > n` or `p <= 0`; `p` is clipped to 1.
///
/// # Examples
///
/// ```
/// use the_verdict::binomial_tail;
///
/// assert!((binomial_tail(3, 3, 0.5) - 0.125).abs() < 1e-15);
///
/// // 40 of 40 at 1/700: far below what one minus a lower sum can show.
/// let tiny = binomial_tail(40, 40, 1.0 / 700.0);
/// assert!(tiny > 0.0 && tiny < 1e-100);
/// ```
#[must_use]
pub fn binomial_tail(hits: u64, n: u64, p: f64) -> f64 {
  if hits == 0 || p.is_nan() {
    return 1.0;
  }

  if hits > n || p <= 0.0 {
    return 0.0;
  }

  if p >= 1.0 {
    return 1.0;
  }

  let (log_p, log_q) = (p.ln(), (1.0 - p).ln());

  #[expect(clippy::cast_precision_loss, reason = "trial counts stay far below 2^53")]
  let log_n = lgamma(n as f64 + 1.0);

  let terms: Vec<f64> = (hits..=n).map(|i| log_pmf(log_n, n, i, log_p, log_q)).collect();
  let top = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);

  if top == f64::NEG_INFINITY {
    return 0.0;
  }

  let scaled: f64 = terms.iter().map(|term| (term - top).exp()).sum();

  (top + scaled.ln()).exp().clamp(0.0, 1.0)
}

/// The top-K binomial p-value of a pooled hit rate: `round_half_even(rate * n)` hits of `n` at chance `p`.
pub(crate) fn rate_tail(rate: f64, n: usize, p: f64) -> f64 {
  let hits = round_half_even(rate * as_f64(n));

  if hits.is_nan() {
    return f64::NAN;
  }

  #[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a rounded count in 0..=n"
  )]
  let hits = hits.max(0.0) as u64;

  binomial_tail(hits, n as u64, p)
}
