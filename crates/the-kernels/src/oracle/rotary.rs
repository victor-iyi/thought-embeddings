//! The rotary position rotation of queries and keys.

use super::real;

/// The base of the rotary frequencies: pair `i` of a head turns `base^(-2i / rot)` radians per unit of position.
pub const ROTARY_BASE: f64 = 10_000.0;

/// Rotates each head of each token by its position: rotary position encoding in the half-split form.
///
/// `x` is `[n, heads, dim]` and `positions` is `[n]`, real numbers (a time on the token scale, or a packed index),
/// not necessarily integers. Within a head the even prefix `rot = dim - dim % 2` is rotated and a trailing odd
/// channel passes through unchanged. Channel `i` pairs with channel `i + rot / 2` (the two halves, not neighbours),
/// and the pair turns by the angle `a = position * ROTARY_BASE^(-2i / rot)`, for `i` in `0 .. rot / 2`:
///
/// ```text
/// y[i]           = x[i] cos a - x[i + rot/2] sin a
/// y[i + rot/2]   = x[i + rot/2] cos a + x[i] sin a
/// ```
///
/// That is `x cos + rotate_half(x) sin` with `rotate_half(x) = [-x2, x1]`: a counter-clockwise turn of the plane
/// `(x[i], x[i + rot/2])`, the convention of the Python system's `_apply_rope`. A query at `p` and a key at `q` then
/// score as a function of `p - q` alone. The rotation is not counted: the closed forms leave it out.
///
/// # Panics
///
/// If `x` does not hold `n heads dim` values for `n = positions.len()`.
///
/// # Examples
///
/// ```
/// use std::f64::consts::FRAC_PI_2;
///
/// // One head of width 2 at position pi / 2: the pair (1, 2) turns a quarter, to (-2, 1).
/// let y = the_kernels::oracle::rotary(&[1.0, 2.0], [1, 1, 2], &[FRAC_PI_2]);
///
/// assert!((y[0] + 2.0).abs() < 1e-15 && (y[1] - 1.0).abs() < 1e-15);
/// ```
#[must_use]
pub fn rotary(x: &[f64], [n, heads, dim]: [usize; 3], positions: &[f64]) -> Vec<f64> {
  assert_eq!(positions.len(), n, "positions against n");
  assert_eq!(
    x.len(),
    n * heads * dim,
    "x against [n, heads, dim] = [{n}, {heads}, {dim}]"
  );

  let rot = dim - dim % 2;
  let half = rot / 2;
  let frequencies: Vec<f64> = (0..half).map(|i| ROTARY_BASE.powf(-real(2 * i) / real(rot))).collect();
  let mut y = x.to_vec();

  if heads * dim == 0 {
    return y;
  }

  // Sequential on purpose: a reference is read, not raced.
  for (token, position) in y.chunks_exact_mut(heads * dim).zip(positions) {
    for head in token.chunks_exact_mut(dim) {
      for (i, frequency) in frequencies.iter().enumerate() {
        let (sin, cos) = (position * frequency).sin_cos();
        let (first, second) = (head[i], head[i + half]);

        head[i] = first * cos - second * sin;
        head[i + half] = second * cos + first * sin;
      }
    }
  }

  y
}
