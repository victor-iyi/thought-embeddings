//! Exact binomial upper tails, summed in log space.

use super::as_f64;
use super::lgamma::lgamma;

/// Rounds half to even (banker's rounding): `round_half_even(2.5) == 2.0`, `round_half_even(3.5) == 4.0`.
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

/// The log of the binomial probability of `i` successes in `n` trials, with `ln p` and `ln (1 - p)` given:
/// `lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + i ln p + (n - i) ln q`, evaluated left to right.
fn log_pmf(log_n: f64, n: u64, i: u64, log_p: f64, log_q: f64) -> f64 {
  #[expect(clippy::cast_precision_loss, reason = "trial counts stay far below 2^53")]
  let (n_f, i_f) = (n as f64, i as f64);

  log_n - lgamma(i_f + 1.0) - lgamma(n_f - i_f + 1.0) + i_f * log_p + (n_f - i_f) * log_q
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
