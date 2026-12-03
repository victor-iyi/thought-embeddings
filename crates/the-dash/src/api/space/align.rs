//! The algebra of laying one 3D picture over another: the orthogonal transform and scale of least squares, a
//! rotation by Horn's quaternion form of Procrustes (a 4 x 4 eigenproblem), or a rotation after a mirror when that
//! fits better, since each run's projection picks its axes' signs on its own.

/// The similarity that lays `moving` over `fixed` (both `[n, 3]` row-major, row `i` the same reading).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Alignment {
  /// Whether the moving cloud is mirrored (its third axis negated) before the rotation.
  pub(super) reflected: bool,
  /// The rotation, row-major 3 x 3, applied as `R p`.
  pub(super) rotation: [f64; 9],
  /// The scale applied after the rotation.
  pub(super) scale: f64,
  /// `fixed`'s centre.
  pub(super) fixed_centre: [f64; 3],
  /// `moving`'s centre.
  pub(super) moving_centre: [f64; 3],
  /// The root mean square distance of `fixed`'s points from their centre: the unit displacement is measured in.
  pub(super) spread: f64,
}

impl Alignment {
  /// Point `p` of the moving cloud in the fixed cloud's frame.
  pub(super) fn apply(&self, p: [f64; 3]) -> [f64; 3] {
    let mirror = if self.reflected { -1.0 } else { 1.0 };
    let d = [
      p[0] - self.moving_centre[0],
      p[1] - self.moving_centre[1],
      mirror * (p[2] - self.moving_centre[2]),
    ];
    let r = &self.rotation;

    std::array::from_fn(|i| {
      self.scale * (r[i * 3] * d[0] + r[i * 3 + 1] * d[1] + r[i * 3 + 2] * d[2]) + self.fixed_centre[i]
    })
  }
}

/// `count` as a float: every count here is far below 2^52, where the conversion stays exact.
#[expect(clippy::cast_precision_loss, reason = "counts of rows are far below 2^52")]
pub(super) fn float(count: usize) -> f64 {
  count as f64
}

/// The centre of `points` (`[n, 3]`).
fn centre(points: &[[f64; 3]]) -> [f64; 3] {
  let n = float(points.len().max(1));

  std::array::from_fn(|axis| points.iter().map(|p| p[axis]).sum::<f64>() / n)
}

/// The orthogonal transform and scale that best lay `moving` over `fixed` in least squares: the better of the best
/// rotation and the best rotation of the mirrored cloud, so a mirror between the two pictures is not read as a
/// disagreement.
///
/// # Examples
///
/// Crate-private: a cloud and its mirror image, turned and doubled, align with no residual and `reflected` set.
pub(super) fn procrustes(fixed: &[[f64; 3]], moving: &[[f64; 3]]) -> Alignment {
  let proper = rotation(fixed, moving);
  let mirrored: Vec<[f64; 3]> = moving.iter().map(|p| [p[0], p[1], -p[2]]).collect();
  let mut reflected = rotation(fixed, &mirrored);
  reflected.reflected = true;
  reflected.moving_centre[2] = -reflected.moving_centre[2];

  if squared_residual(&reflected, fixed, moving) < squared_residual(&proper, fixed, moving) {
    reflected
  } else {
    proper
  }
}

/// The sum of squared distances between `fixed` and `moving` laid over it by `alignment`.
fn squared_residual(alignment: &Alignment, fixed: &[[f64; 3]], moving: &[[f64; 3]]) -> f64 {
  fixed
    .iter()
    .zip(moving)
    .map(|(f, &m)| {
      let back = alignment.apply(m);

      (0..3).map(|axis| (back[axis] - f[axis]).powi(2)).sum::<f64>()
    })
    .sum()
}

/// The rotation and scale that best lay `moving` over `fixed` in least squares (Horn, 1987): a proper rotation, from
/// the top eigenvector of a 4 x 4 symmetric matrix.
#[expect(
  clippy::many_single_char_names,
  reason = "the textbook names of the method keep it checkable against its source"
)]
fn rotation(fixed: &[[f64; 3]], moving: &[[f64; 3]]) -> Alignment {
  let (cf, cm) = (centre(fixed), centre(moving));
  let mut s = [[0.0_f64; 3]; 3];
  let (mut moving_norm, mut fixed_norm) = (0.0, 0.0);

  for (f, m) in fixed.iter().zip(moving) {
    let a = [f[0] - cf[0], f[1] - cf[1], f[2] - cf[2]];
    let b = [m[0] - cm[0], m[1] - cm[1], m[2] - cm[2]];

    for i in 0..3 {
      for j in 0..3 {
        s[i][j] += b[i] * a[j];
      }
    }

    moving_norm += b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
    fixed_norm += a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
  }

  let [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = s;
  let n = [
    sxx + syy + szz,
    syz - szy,
    szx - sxz,
    sxy - syx,
    syz - szy,
    sxx - syy - szz,
    sxy + syx,
    szx + sxz,
    szx - sxz,
    sxy + syx,
    -sxx + syy - szz,
    syz + szy,
    sxy - syx,
    szx + sxz,
    syz + szy,
    -sxx - syy + szz,
  ];
  let (values, vectors) = the_view::symmetric_eigen(&n, 4);
  let top = (0..4).max_by(|&a, &b| values[a].total_cmp(&values[b])).unwrap_or(0);
  let q: [f64; 4] = std::array::from_fn(|k| vectors[k * 4 + top]);
  let [w, x, y, z] = q;
  let rotation = [
    w * w + x * x - y * y - z * z,
    2.0 * (x * y - w * z),
    2.0 * (x * z + w * y),
    2.0 * (x * y + w * z),
    w * w - x * x + y * y - z * z,
    2.0 * (y * z - w * x),
    2.0 * (x * z - w * y),
    2.0 * (y * z + w * x),
    w * w - x * x - y * y + z * z,
  ];

  // The best scale for that rotation: the trace of the rotated cross-covariance over the moving cloud's spread.
  let mut along = 0.0;

  for (f, m) in fixed.iter().zip(moving) {
    let b = [m[0] - cm[0], m[1] - cm[1], m[2] - cm[2]];

    for i in 0..3 {
      along += (f[i] - cf[i]) * (rotation[i * 3] * b[0] + rotation[i * 3 + 1] * b[1] + rotation[i * 3 + 2] * b[2]);
    }
  }

  let count = float(fixed.len().max(1));

  Alignment {
    reflected: false,
    rotation,
    scale: if moving_norm > 0.0 { along / moving_norm } else { 1.0 },
    fixed_centre: cf,
    moving_centre: cm,
    spread: (fixed_norm / count).sqrt(),
  }
}

#[cfg(test)]
mod tests {
  use super::procrustes;

  #[test]
  fn procrustes_undoes_a_rotation_a_scale_and_a_shift() {
    let fixed = [
      [1.0, 0.0, 0.0],
      [0.0, 2.0, 0.0],
      [0.0, 0.0, 3.0],
      [1.0, 1.0, 1.0],
      [-2.0, 0.5, 0.3],
    ];
    // A quarter turn about z, doubled, moved.
    let moving: Vec<[f64; 3]> = fixed
      .iter()
      .map(|p| [-2.0 * p[1] + 5.0, 2.0 * p[0] - 1.0, 2.0 * p[2] + 4.0])
      .collect();

    let alignment = procrustes(&fixed, &moving);

    for (f, m) in fixed.iter().zip(&moving) {
      let back = alignment.apply(*m);
      assert!((0..3).all(|i| (back[i] - f[i]).abs() < 1e-9), "{back:?} is not {f:?}");
    }

    assert!((alignment.scale - 0.5).abs() < 1e-9);
  }

  #[test]
  fn procrustes_lays_a_mirror_image_over_its_original_and_says_it_reflected() {
    let fixed = [
      [1.0, 0.0, 0.0],
      [0.0, 2.0, 0.0],
      [0.0, 0.0, 3.0],
      [1.0, 1.0, 1.0],
      [-2.0, 0.5, 0.3],
    ];
    // The first axis negated (a mirror no rotation undoes), then doubled and moved.
    let moving: Vec<[f64; 3]> = fixed
      .iter()
      .map(|p| [-2.0 * p[0] + 1.0, 2.0 * p[1], 2.0 * p[2] - 3.0])
      .collect();

    let alignment = procrustes(&fixed, &moving);

    assert!(alignment.reflected);

    for (f, m) in fixed.iter().zip(&moving) {
      let back = alignment.apply(*m);
      assert!((0..3).all(|i| (back[i] - f[i]).abs() < 1e-9), "{back:?} is not {f:?}");
    }
  }
}
