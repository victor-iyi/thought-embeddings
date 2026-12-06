//! Exact binomial upper tails, summed in log space, and the Chernoff relative-entropy bound that inverts a binomial
//! (or any `[0, 1]`) mean's lower tail.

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

/// The halvings a relative-entropy bound bisects through: far past where an f64 interval stops shrinking.
const KL_BISECTIONS: u32 = 200;

/// The Bernoulli relative entropy `KL(a || q)` in nats, with `0 ln 0 = 0`; infinite where `q` is 0 or 1 and `a` is
/// not.
///
/// # Examples
///
/// Private to the crate; `the_kl_lower_bound_inverts_the_chernoff_tail` in this module's tests shows it.
pub(crate) fn kl_bernoulli(a: f64, q: f64) -> f64 {
  let term = |x: f64, y: f64| {
    if x <= 0.0 {
      0.0
    } else if y <= 0.0 {
      f64::INFINITY
    } else {
      x * (x / y).ln()
    }
  };

  term(a, q) + term(1.0 - a, 1.0 - q)
}

/// The one-sided Chernoff-KL lower confidence bound on the mean of `units` independent `[0, 1]` values whose mean is
/// `mean`: `inf {q <= mean : units KL(mean || q) <= ln(1 / delta)}`, found by bisection and returned from below, so
/// rounding never lifts it.
///
/// It holds for independent values of different means as well (their mean's lower tail is bounded the same way), and
/// for a binomial count over `units` trials it is the relative-entropy form of the binomial tail's inversion. 0 for a
/// mean of 0, no units or no confidence asked for (`delta >= 1`).
///
/// # Examples
///
/// Private to the crate; `the_kl_lower_bound_inverts_the_chernoff_tail` in this module's tests shows it.
pub(crate) fn kl_lower(mean: f64, units: usize, delta: f64) -> f64 {
  if mean <= 0.0 || units == 0 || delta >= 1.0 || mean.is_nan() {
    return 0.0;
  }

  let mean = mean.min(1.0);
  let level = (1.0 / delta).ln() / as_f64(units);
  let (mut outside, mut inside) = (0.0, mean);

  for _ in 0..KL_BISECTIONS {
    let middle = f64::midpoint(outside, inside);

    if middle <= outside || middle >= inside {
      break;
    }

    if kl_bernoulli(mean, middle) <= level {
      inside = middle;
    } else {
      outside = middle;
    }
  }

  outside
}
