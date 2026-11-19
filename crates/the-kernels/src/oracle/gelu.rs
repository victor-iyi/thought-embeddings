//! GELU in its exact form, with the error function it needs.
//!
//! The standard library's `erf` is not stable, so the error function is written here: a series of positive terms
//! below 2 and a continued fraction from 2 up. `erf` and the continued fraction are accurate to a few units in the
//! last place. The complement below 2 is `1 - erf`, which cancels digits as the value shrinks: its relative error
//! grows to about 4e-14 near 2, and `normal_cdf` and `gelu` inherit that for `x` between about -2.8 and 0.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};

use super::Counter;

/// Where the error function switches from its series to the continued fraction of its complement.
const SERIES_LIMIT: f64 = 2.0;

/// Terms of the continued fraction, evaluated from the tail: enough that the value at 2 no longer moves.
const FRACTION_TERMS: u32 = 400;

/// GELU in its exact form, `x * Phi(x)`, with `Phi` the standard normal distribution function (not the `tanh`
/// approximation). It counts one element operation per value.
///
/// # Examples
///
/// ```
/// use the_kernels::oracle::{Counter, gelu};
///
/// let mut count = Counter::default();
/// let y = gelu(&[0.0, 1.0], &mut count);
///
/// // Phi(1) = 0.841344746068542948... from a table of the normal distribution.
/// assert_eq!(y[0], 0.0);
/// assert!((y[1] - 0.841_344_746_068_542_9).abs() < 1e-15);
/// assert_eq!(count.elementwise, 2);
/// ```
#[must_use]
pub fn gelu(x: &[f64], count: &mut Counter) -> Vec<f64> {
  count.element(x.len());

  x.iter().map(|v| v * normal_cdf(*v)).collect()
}

/// The standard normal distribution function, `Phi(x) = erfc(-x / sqrt 2) / 2`.
///
/// The relative error is a few units in the last place for `x >= 0` and for `x` below about -2.8, and grows to about
/// 4e-14 between them, where `erfc` subtracts.
#[must_use]
pub fn normal_cdf(x: f64) -> f64 {
  0.5 * erfc(-x * FRAC_1_SQRT_2)
}

/// The error function, `erf(x) = 2 / sqrt(pi) * integral from 0 to x of exp(-t^2) dt`.
///
/// # Examples
///
/// ```
/// // erf(1) = 0.842700792949714869... from a table.
/// assert!((the_kernels::oracle::erf(1.0) - 0.842_700_792_949_714_9).abs() < 1e-15);
/// ```
#[must_use]
pub fn erf(x: f64) -> f64 {
  let magnitude = x.abs();
  let value = if magnitude < SERIES_LIMIT {
    erf_series(magnitude)
  } else {
    1.0 - erfc_fraction(magnitude)
  };

  value.copysign(x)
}

/// The complementary error function, `erfc(x) = 1 - erf(x)`, computed without cancellation for `x >= 2`.
///
/// Below 2 it is `1 - erf(x)`, so its relative error grows from a few units in the last place to about 4e-14 as `x`
/// approaches 2, where `erfc` is near 5e-3.
#[must_use]
pub fn erfc(x: f64) -> f64 {
  if x < 0.0 {
    2.0 - erfc(-x)
  } else if x < SERIES_LIMIT {
    1.0 - erf_series(x)
  } else {
    erfc_fraction(x)
  }
}

/// `erf(x)` for `0 <= x < 2` by `2 / sqrt(pi) exp(-x^2) sum_n (2 x^2)^n x / (1 3 5 .. (2n + 1))`.
///
/// Every term is positive, so the sum loses nothing to cancellation; it stops when a term no longer changes it.
#[expect(
  clippy::float_cmp,
  reason = "the sum stops exactly when adding a term leaves it unchanged"
)]
fn erf_series(x: f64) -> f64 {
  let ratio = 2.0 * x * x;
  let mut term = x;
  let mut sum = x;
  let mut odd = 1.0;

  loop {
    odd += 2.0;
    term *= ratio / odd;

    let next = sum + term;

    if next == sum {
      break;
    }

    sum = next;
  }

  FRAC_2_SQRT_PI * (-x * x).exp() * sum
}

/// `erfc(x)` for `x >= 2` by the continued fraction `exp(-x^2) / sqrt(pi) / (x + (1/2) / (x + 1 / (x + (3/2) / ..)))`,
/// evaluated from a fixed tail so its value does not depend on a stopping test.
fn erfc_fraction(x: f64) -> f64 {
  let mut tail = x;

  for k in (1..=FRACTION_TERMS).rev() {
    tail = x + 0.5 * f64::from(k) / tail;
  }

  0.5 * FRAC_2_SQRT_PI * (-x * x).exp() / tail
}
