//! The one dense product scoring needs, `out = lhs rhs^T`, over matrixmultiply's `dgemm`.

/// Writes `out = lhs rhs^T`: `lhs` holds rows and `rhs` holds columns of `depth` values each, row-major, and `out`
/// receives the rows x columns products row-major. Each entry is a dot product summed in an order fixed by `depth`
/// alone, so splitting the rows of `lhs` over threads changes no value.
///
/// # Panics
///
/// When `depth` is 0, the lengths of `lhs` or `rhs` are not multiples of `depth`, or `out` does not hold
/// rows x columns values.
///
/// # Examples
///
/// ```
/// use the_verdict::gemm_abt;
///
/// // Rows [1, 2] and [3, 4] against rows [1, 0] and [0, 1]: the left side back.
/// let mut out = [0.0; 4];
/// gemm_abt(&[1.0, 2.0, 3.0, 4.0], &[1.0, 0.0, 0.0, 1.0], 2, &mut out);
///
/// assert_eq!(out, [1.0, 2.0, 3.0, 4.0]);
/// ```
pub fn gemm_abt(lhs: &[f64], rhs: &[f64], depth: usize, out: &mut [f64]) {
  assert!(depth > 0, "rows need at least one value");
  assert!(
    lhs.len().is_multiple_of(depth) && rhs.len().is_multiple_of(depth),
    "both inputs must hold whole rows of {depth}"
  );

  let shape = Shape {
    rows: lhs.len() / depth,
    depth,
    columns: rhs.len() / depth,
  };
  assert_eq!(
    out.len(),
    shape.rows * shape.columns,
    "out must hold the rows x columns product"
  );

  if shape.rows == 0 || shape.columns == 0 {
    return;
  }

  dgemm(shape, lhs, rhs, out);
}

/// The dimensions of one product.
#[derive(Clone, Copy)]
struct Shape {
  /// Rows of the left input and of the output.
  rows: usize,
  /// Values per row of both inputs.
  depth: usize,
  /// Rows of the right input, columns of the output.
  columns: usize,
}

/// A slice length as a pointer stride. Slices never exceed `isize::MAX` elements, so this cannot saturate.
fn stride(len: usize) -> isize {
  isize::try_from(len).unwrap_or(isize::MAX)
}

/// The call into `matrixmultiply::dgemm`: `lhs` row-major (`rows x depth`), `rhs` read as its transpose
/// (`depth x columns`, from `columns` rows of `depth`), and `out` row-major (`rows x columns`).
// `matrixmultiply` exposes its kernels only through raw pointers. It is the dense f64 product that keeps scoring a
// block of queries against a gallery of thousands at matrix speed instead of one dot product at a time.
#[expect(unsafe_code, reason = "matrixmultiply's dgemm takes raw pointers and strides")]
fn dgemm(shape: Shape, lhs: &[f64], rhs: &[f64], out: &mut [f64]) {
  let Shape { rows, depth, columns } = shape;

  // SAFETY: `gemm_abt` checked that `lhs` holds exactly `rows * depth` values, `rhs` exactly `columns * depth`, and
  // `out` exactly `rows * columns`. With row stride `depth` and column stride 1, the last element of `lhs` read is
  // `(rows - 1) depth + (depth - 1) < rows depth`; `rhs` read as `depth x columns` with row stride 1 and column stride
  // `depth` reaches `(depth - 1) + (columns - 1) depth < columns depth`; `out` written with row stride `columns` and
  // column stride 1 reaches `(rows - 1) columns + (columns - 1) < rows columns`. `out` is a unique borrow, so it
  // aliases neither input, and with `beta = 0` its prior contents are never read.
  unsafe {
    matrixmultiply::dgemm(
      rows,
      depth,
      columns,
      1.0,
      lhs.as_ptr(),
      stride(depth),
      1,
      rhs.as_ptr(),
      1,
      stride(depth),
      0.0,
      out.as_mut_ptr(),
      stride(columns),
      1,
    );
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_product_matches_dot_products() {
    let lhs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let rhs = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 2.0, 2.0];
    let mut out = [0.0; 6];

    gemm_abt(&lhs, &rhs, 3, &mut out);

    assert_eq!(out, [4.0, 2.0, 12.0, 10.0, 5.0, 30.0]);
  }
}
