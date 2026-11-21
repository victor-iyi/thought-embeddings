//! Real spherical harmonics from Cartesian polynomials, with no trigonometry.

use std::f64::consts::PI;

use super::real;

/// The column of degree `l` and order `m` (`-l <= m <= l`) in a row of [`real_harmonics`]: `l^2 + l + m`.
///
/// # Panics
///
/// If `m` is outside `-l ..= l`.
///
/// # Examples
///
/// ```
/// use the_kernels::oracle::harmonic_index;
///
/// assert_eq!(harmonic_index(0, 0), 0);
/// assert_eq!([harmonic_index(1, -1), harmonic_index(1, 0), harmonic_index(1, 1)], [1, 2, 3]);
/// assert_eq!(harmonic_index(6, 6), 48);
/// ```
#[must_use]
pub fn harmonic_index(l: usize, m: isize) -> usize {
  let column = (l * l + l).checked_add_signed(m);

  match column {
    Some(column) if m.unsigned_abs() <= l => column,
    _ => panic!("order {m} outside degree {l}"),
  }
}

/// The real, orthonormal spherical harmonics up to `degree` at each point's direction: `[C, (degree + 1)^2]`.
///
/// Each point is scaled to unit length first (the zero vector stays zero). Columns go by degree, then by order from
/// `-l` to `l` ([`harmonic_index`]). With `K_lm = sqrt((2l + 1) / (4 pi) (l - m)! / (l + m)!)`, `P_l^m` the
/// associated Legendre function without the Condon-Shortley phase, and polar angle `theta` from `+z`, azimuth `phi`
/// from `+x` towards `+y`:
///
/// ```text
/// Y_l0  = K_l0 P_l^0(cos theta)
/// Y_lm  = sqrt 2 K_lm P_l^m(cos theta) cos(m phi)      m > 0
/// Y_l-m = sqrt 2 K_lm P_l^m(cos theta) sin(m phi)      m > 0
/// ```
///
/// so `Y_00 = 1 / (2 sqrt pi)`, `(Y_1-1, Y_10, Y_11) = sqrt(3 / (4 pi)) (y, z, x)` and `Y_22 = sqrt(15 / (16 pi))
/// (x^2 - y^2)`, each orthonormal over the sphere. They are the real parts (`m > 0`) and imaginary parts (`m < 0`) of the
/// complex harmonics `scipy` names, scaled by `sqrt 2`, with the complex harmonics' Condon-Shortley phase `(-1)^m`
/// cancelled, so `Y_11` is positive along `x`.
///
/// It is computed without `sin`, `cos`, `atan2` or `acos`: `sin^m theta cos(m phi)` and `sin^m theta sin(m phi)` are
/// the real and imaginary parts of `(x + i y)^m`, and `P_l^m(z) / sin^m theta` is a polynomial in `z` by the usual
/// recurrence. Only `+`, `*`, `/` and `sqrt` are used, all correctly rounded, so the values are the same bits on
/// every machine.
///
/// # Examples
///
/// ```
/// use the_kernels::oracle::real_harmonics;
///
/// let y = real_harmonics(&[[0.0, 0.0, 2.0]], 1);
/// let c = (3.0 / (4.0 * std::f64::consts::PI)).sqrt();
///
/// // At +z only Y_00 and Y_10 are nonzero.
/// assert!((y[0] - 0.5 / std::f64::consts::PI.sqrt()).abs() < 1e-16);
/// assert_eq!([y[1], y[3]], [0.0, 0.0]);
/// assert!((y[2] - c).abs() < 1e-16);
/// ```
#[must_use]
pub fn real_harmonics(xyz: &[[f64; 3]], degree: usize) -> Vec<f64> {
  let width = (degree + 1) * (degree + 1);
  let norms = normalisers(degree);
  let mut y = Vec::with_capacity(xyz.len() * width);

  // Sequential on purpose: a reference is read, not raced.
  for point in xyz {
    let [x, py, z] = unit(*point);
    let (cosines, sines) = azimuthal(x, py, degree);
    let mut row = vec![0.0; width];

    for m in 0..=degree {
      let legendre = legendre_column(z, m, degree);

      for l in m..=degree {
        let base = norms[l * (degree + 1) + m] * legendre[l - m];

        if m == 0 {
          row[l * l + l] = base;
        } else {
          row[l * l + l + m] = base * cosines[m];
          row[l * l + l - m] = base * sines[m];
        }
      }
    }

    y.extend(row);
  }

  y
}

/// The point scaled to unit length; the zero vector stays zero.
fn unit([x, y, z]: [f64; 3]) -> [f64; 3] {
  let length = (x * x + y * y + z * z).sqrt();

  if length > 0.0 {
    [x / length, y / length, z / length]
  } else {
    [0.0; 3]
  }
}

/// `Re (x + i y)^m` and `Im (x + i y)^m` for `m` in `0 ..= degree`.
fn azimuthal(x: f64, y: f64, degree: usize) -> (Vec<f64>, Vec<f64>) {
  let mut cosines = vec![1.0];
  let mut sines = vec![0.0];

  for m in 1..=degree {
    let (c, s) = (cosines[m - 1], sines[m - 1]);

    cosines.push(x * c - y * s);
    sines.push(x * s + y * c);
  }

  (cosines, sines)
}

/// `P_l^m(z) / sin^m theta` for `l` in `m ..= degree`, a polynomial in `z`, without the Condon-Shortley phase.
///
/// `Q_m^m = (2m - 1)!!`, `Q_{m+1}^m = (2m + 1) z Q_m^m`, and `Q_l^m = ((2l - 1) z Q_{l-1}^m - (l + m - 1) Q_{l-2}^m) /
/// (l - m)` above.
fn legendre_column(z: f64, m: usize, degree: usize) -> Vec<f64> {
  let start = (1..=m).fold(1.0, |product, k| product * real(2 * k - 1));
  let mut column = vec![start];

  if m < degree {
    column.push(real(2 * m + 1) * z * start);
  }

  for l in m + 2..=degree {
    let (one, two) = (column[l - m - 1], column[l - m - 2]);

    column.push((real(2 * l - 1) * z * one - real(l + m - 1) * two) / real(l - m));
  }

  column
}

/// `K_lm`, times `sqrt 2` when `m > 0`, at `[l, m]` of a `[degree + 1, degree + 1]` table (zero where `m > l`).
fn normalisers(degree: usize) -> Vec<f64> {
  let side = degree + 1;
  let mut table = vec![0.0; side * side];

  for l in 0..=degree {
    for m in 0..=l {
      // (l - m)! / (l + m)! as one over the product of l - m + 1 ..= l + m, which stays finite at high degree.
      let ratio = 1.0 / (l - m + 1..=l + m).fold(1.0, |product, k| product * real(k));
      let doubling = if m == 0 { 1.0 } else { 2.0 };

      table[l * side + m] = (doubling * real(2 * l + 1) / (4.0 * PI) * ratio).sqrt();
    }
  }

  table
}
