//! The fitted transforms and the real harmonics against cases worked by hand.

use std::f64::consts::PI;

use the_kernels::oracle::{fit_euclidean, fit_zscore, harmonic_index, real_harmonics};

use crate::common::{assert_close, values};

#[test]
fn the_zscore_fit_subtracts_then_multiplies_by_its_scale_then_masks() {
  // x = [[3, 5], [1, 1]], shift [1, 2], scale [0.5, 2], valid [true, false].
  // Row 0: [(3 - 1) * 0.5, (5 - 2) * 2] = [1, 6] (dividing would give [4, 1.5]). Row 1 is invalid: zeros.
  // With channel 1 bad, row 0 is [1, 0].
  let x = [3.0, 5.0, 1.0, 1.0];
  let (shift, scale) = ([1.0, 2.0], [0.5, 2.0]);

  assert_eq!(
    fit_zscore(&x, 2, &shift, &scale, &[true, true], &[true, false]),
    [1.0, 6.0, 0.0, 0.0]
  );
  assert_eq!(
    fit_zscore(&x, 2, &shift, &scale, &[true, false], &[true, false]),
    [1.0, 0.0, 0.0, 0.0]
  );
}

#[test]
fn the_euclidean_fit_applies_row_c_of_its_matrix_to_the_shifted_sample() {
  // x - shift = [2, 3] in row 0 and [0, -1] in row 1; matrix rows [1, 1] and [0, 2] (matmul by the transpose).
  // Row 0: [2 + 3, 2 * 3] = [5, 6] (the transpose would give [2, 2 + 6]). Row 1: [-1, -2].
  let x = [3.0, 5.0, 1.0, 1.0];
  let y = fit_euclidean(&x, 2, &[1.0, 2.0], &[1.0, 1.0, 0.0, 2.0], &[true, true], &[true, true]);

  assert_eq!(y, [5.0, 6.0, -1.0, -2.0]);
}

#[test]
fn real_harmonics_equal_the_textbook_polynomials_at_an_unnormalised_point() {
  // The point (1, 2, 2) has length 3, so the unit direction is (x, y, z) = (1, 2, 2) / 3.
  // Degree 0: 1 / (2 sqrt pi). Degree 1: sqrt(3 / (4 pi)) (y, z, x) = c1 (2/3, 2/3, 1/3).
  // Degree 2, with a = sqrt(15 / pi) / 2 and b = sqrt(5 / pi) / 4:
  //   m = -2: a x y = a 2/9; m = -1: a y z = a 4/9; m = 0: b (3 z^2 - 1) = b (4/3 - 1) = b / 3;
  //   m = 1: a x z = a 2/9; m = 2: (a / 2) (x^2 - y^2) = (a / 2) (1/9 - 4/9) = -a / 6.
  // Degree 3, with e = sqrt(35 / (2 pi)) / 4 and f = sqrt(7 / pi) / 4:
  //   m = -3: e (3 x^2 - y^2) y = e (3/9 - 4/9) 2/3 = -2e / 27; m = 0: f (5 z^2 - 3) z = f (20/9 - 3) 2/3 = -14f / 27;
  //   m = 3: e (x^2 - 3 y^2) x = e (1/9 - 12/9) / 3 = -11e / 27.
  let y = real_harmonics(&[[1.0, 2.0, 2.0]], 3);
  let c1 = (3.0 / (4.0 * PI)).sqrt();
  let a = (15.0 / PI).sqrt() / 2.0;
  let b = (5.0 / PI).sqrt() / 4.0;
  let e = (35.0 / (2.0 * PI)).sqrt() / 4.0;
  let f = (7.0 / PI).sqrt() / 4.0;
  let pick = |l: usize, m: isize| y[harmonic_index(l, m)];

  assert_eq!(y.len(), 16);
  assert_close(&[pick(0, 0)], &[0.5 / PI.sqrt()], 1e-15);
  assert_close(
    &[pick(1, -1), pick(1, 0), pick(1, 1)],
    &[c1 * 2.0 / 3.0, c1 * 2.0 / 3.0, c1 / 3.0],
    1e-15,
  );

  let degree_two = [pick(2, -2), pick(2, -1), pick(2, 0), pick(2, 1), pick(2, 2)];

  assert_close(
    &degree_two,
    &[a * 2.0 / 9.0, a * 4.0 / 9.0, b / 3.0, a * 2.0 / 9.0, -a / 6.0],
    1e-15,
  );
  assert_close(
    &[pick(3, -3), pick(3, 0), pick(3, 3)],
    &[-2.0 * e / 27.0, -14.0 * f / 27.0, -11.0 * e / 27.0],
    1e-15,
  );
}

#[test]
fn each_degree_of_the_harmonics_meets_the_addition_theorem_up_to_degree_six() {
  // For orthonormal real harmonics, sum over m of Y_lm(p)^2 = (2l + 1) / (4 pi) at every unit point p.
  let points: Vec<[f64; 3]> = (0..40)
    .map(|i| {
      let v = values(100 + i, 3);

      [v[0], v[1], v[2] + 1e-3]
    })
    .collect();
  let rows = real_harmonics(&points, 6);

  for row in rows.as_chunks::<49>().0 {
    for l in 0..=6_usize {
      let sum: f64 = (-l.cast_signed()..=l.cast_signed())
        .map(|m| row[harmonic_index(l, m)].powi(2))
        .sum();

      assert_close(&[sum], &[(2 * l + 1) as f64 / (4.0 * PI)], 1e-13);
    }
  }
}

#[test]
fn the_harmonics_of_a_point_do_not_depend_on_its_length() {
  let near = real_harmonics(&[[0.3, -0.4, 0.5]], 6);
  let far = real_harmonics(&[[3.0, -4.0, 5.0]], 6);

  assert_close(&near, &far, 1e-14);
}
