//! The harness that checks a custom operation against the oracle, forward and gradient.
//!
//! A custom kernel lands only with a twin that runs on plain slices: [`Op`] gives its forward and its
//! vector-Jacobian product in `f64`. [`check_forward`] holds the forward to a reference (an oracle function), and
//! [`check_gradient`] holds the backward to central finite differences of the forward. Each returns how close the
//! op came, or the first value that missed.

/// An operation under test, on flat `f64` slices: its forward and its backward.
pub trait Op {
  /// The output for the input `x`.
  fn forward(&self, x: &[f64]) -> Vec<f64>;

  /// The gradient with respect to `x` of `upstream . forward(x)`: the vector-Jacobian product.
  fn backward(&self, x: &[f64], upstream: &[f64]) -> Vec<f64>;
}

/// How far a value may be from the one it is checked against: `|got - want| <= absolute + relative |want|`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
  /// The part of the bound proportional to the expected value's magnitude.
  pub relative: f64,
  /// The part of the bound that holds near zero.
  pub absolute: f64,
}

impl Tolerance {
  /// Whether `got` is within this tolerance of `want`.
  #[must_use]
  pub fn admits(self, got: f64, want: f64) -> bool {
    (got - want).abs() <= self.absolute + self.relative * want.abs()
  }
}

/// How close an op came over every value it was checked on.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Agreement {
  /// The values compared.
  pub compared: usize,
  /// The largest `|got - want|`.
  pub max_absolute: f64,
  /// The largest `|got - want| / |want|` over the values whose `want` is not zero.
  pub max_relative: f64,
}

/// Which pass of an op the harness compared: its forward or its gradient; its name is `forward` or `gradient`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, the_store::Closed)]
#[closed(rename_all = "lowercase")]
pub enum Pass {
  /// The op's output, against the reference's.
  Forward,
  /// The op's vector-Jacobian product, against central finite differences.
  Gradient,
}

/// Why an op failed the harness.
///
/// # Examples
///
/// ```
/// use the_kernels::harness::{HarnessError, Pass};
///
/// let error = HarnessError::Length { what: Pass::Gradient, expected: 4, actual: 3 };
///
/// assert_eq!(error.to_string(), "the gradient pass gave 3 values, but the reference gave 4");
/// ```
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum HarnessError {
  /// The op returned a different number of values than its reference.
  #[error("the {what} pass gave {actual} values, but the reference gave {expected}")]
  Length {
    /// What was compared.
    what: Pass,
    /// The reference's count.
    expected: usize,
    /// The op's count.
    actual: usize,
  },
  /// A value was outside the tolerance, or not finite.
  #[error(
    "the {what} pass gave {got} at value {index}, but the reference gave {want}; that is outside the tolerance \
     (absolute {}, relative {})",
    tolerance.absolute,
    tolerance.relative
  )]
  Mismatch {
    /// What was compared.
    what: Pass,
    /// The flat index of the value.
    index: usize,
    /// The op's value.
    got: f64,
    /// The reference's value.
    want: f64,
    /// The tolerance it missed.
    tolerance: Tolerance,
  },
}

/// Holds `op`'s forward on `input` to `reference`'s, value by value.
///
/// # Errors
///
/// [`HarnessError::Length`] when the two outputs differ in length, [`HarnessError::Mismatch`] at the first value
/// outside `tolerance` or not finite.
///
/// # Examples
///
/// ```
/// use the_kernels::harness::{Op, Tolerance, check_forward};
/// use the_kernels::oracle::{Counter, gelu};
///
/// /// GELU written again, with its derivative `Phi(x) + x phi(x)`.
/// struct Gelu;
///
/// impl Op for Gelu {
///   fn forward(&self, x: &[f64]) -> Vec<f64> {
///     x.iter().map(|v| v * the_kernels::oracle::normal_cdf(*v)).collect()
///   }
///
///   fn backward(&self, x: &[f64], upstream: &[f64]) -> Vec<f64> {
///     let density = |v: f64| (-0.5 * v * v).exp() / (2.0 * std::f64::consts::PI).sqrt();
///
///     x.iter().zip(upstream).map(|(v, g)| g * (the_kernels::oracle::normal_cdf(*v) + v * density(*v))).collect()
///   }
/// }
///
/// let tight = Tolerance { relative: 1e-15, absolute: 0.0 };
/// let agreement = check_forward(&Gelu, |x| gelu(x, &mut Counter::default()), &[-1.0, 0.5, 2.0], tight)?;
///
/// assert_eq!(agreement.compared, 3);
/// # Ok::<(), the_kernels::harness::HarnessError>(())
/// ```
pub fn check_forward(
  op: &(impl Op + ?Sized),
  reference: impl Fn(&[f64]) -> Vec<f64>,
  input: &[f64],
  tolerance: Tolerance,
) -> Result<Agreement, HarnessError> {
  compare(Pass::Forward, &op.forward(input), &reference(input), tolerance)
}

/// Holds `op`'s backward at `input` to central differences of its forward.
///
/// The checked function is the scalar `L(x) = upstream . forward(x)`; component `i` of its gradient is estimated as
/// `(L(x + h e_i) - L(x - h e_i)) / 2h` with `h = step`, whose error is of order `h^2` plus rounding of order
/// `eps / h`, so a step near `1e-5` and a relative tolerance near `1e-6` suit smooth ops in `f64`.
///
/// # Errors
///
/// [`HarnessError::Length`] when the backward's length is not the input's, or the forward's not the upstream's;
/// [`HarnessError::Mismatch`] at the first component outside `tolerance` or not finite.
pub fn check_gradient(
  op: &(impl Op + ?Sized),
  input: &[f64],
  upstream: &[f64],
  step: f64,
  tolerance: Tolerance,
) -> Result<Agreement, HarnessError> {
  let produced = op.forward(input);

  if produced.len() != upstream.len() {
    return Err(HarnessError::Length {
      what: Pass::Forward,
      expected: upstream.len(),
      actual: produced.len(),
    });
  }

  let loss = |x: &[f64]| op.forward(x).iter().zip(upstream).map(|(y, g)| y * g).sum::<f64>();
  let mut shifted = input.to_vec();

  // Sequential on purpose: each component moves one input of a shared copy, and a check is read, not raced.
  let estimate: Vec<f64> = (0..input.len())
    .map(|i| {
      shifted[i] = input[i] + step;
      let above = loss(&shifted);

      shifted[i] = input[i] - step;
      let below = loss(&shifted);

      shifted[i] = input[i];

      (above - below) / (2.0 * step)
    })
    .collect();

  compare(Pass::Gradient, &op.backward(input, upstream), &estimate, tolerance)
}

/// Compares `got` to `want` value by value.
fn compare(what: Pass, got: &[f64], want: &[f64], tolerance: Tolerance) -> Result<Agreement, HarnessError> {
  if got.len() != want.len() {
    return Err(HarnessError::Length {
      what,
      expected: want.len(),
      actual: got.len(),
    });
  }

  let mut agreement = Agreement {
    compared: got.len(),
    ..Agreement::default()
  };

  for (index, (got, want)) in got.iter().zip(want).enumerate() {
    let (got, want) = (*got, *want);

    if !got.is_finite() || !want.is_finite() || !tolerance.admits(got, want) {
      return Err(HarnessError::Mismatch {
        what,
        index,
        got,
        want,
        tolerance,
      });
    }

    let error = (got - want).abs();

    agreement.max_absolute = agreement.max_absolute.max(error);

    if want != 0.0 {
      agreement.max_relative = agreement.max_relative.max(error / want.abs());
    }
  }

  Ok(agreement)
}
