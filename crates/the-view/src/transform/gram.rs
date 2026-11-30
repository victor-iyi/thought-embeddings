//! The upper triangle of an epoch's Gram matrix `X^T X` in f64, from its f32 rows: four rows at a time, so each sum
//! is loaded and stored once per four products, with every entry still added in row order from zero.
//!
//! Each product of two f32 values is exact in f64 (24 + 24 significant bits fit in 53), so a fused multiply-add
//! rounds once, where a multiply then an add rounds once too: the bits are those of a plain row-by-row loop.

use rayon::prelude::*;

/// Rows whose products one pass over the triangle adds.
const BLOCK_ROWS: usize = 4;

/// Output rows of the triangle in one task when the triangle is computed side by side.
const BAND_ROWS: usize = 8;

// The bands of one epoch go to the pool only when its product is large; a small one is a single task, and the
// caller's chunks of epochs already run side by side.
/// Multiply-adds of one epoch's product from which its bands are computed side by side.
const PARALLEL_WORK: usize = 1 << 21;

/// Writes the upper triangle of `rows^T rows` into `sums` (`width x width`, row-major) on top of what it holds; `rows`
/// is `rows.len() / width` rows of `width` channels. The lower triangle is left as it is.
///
/// Each entry is one fixed sequence of additions, row after row, whatever the thread count.
///
/// Shown by the tests `transform::gram::tests::the_blocked_triangle_is_the_row_by_row_loop_bit_for_bit` and
/// `transform::gram::tests::the_blocked_triangle_is_the_same_bits_on_one_thread_as_on_many`.
pub(super) fn add_upper<'a>(rows: impl Iterator<Item = &'a [f32]> + Clone + Sync, width: usize, sums: &mut [f64]) {
  if width == 0 {
    return;
  }

  let count = rows.clone().count();
  let band = BAND_ROWS * width;

  if count * width * width >= PARALLEL_WORK {
    sums
      .par_chunks_mut(band)
      .enumerate()
      .for_each(|(index, out)| add_band(rows.clone(), width, index * BAND_ROWS, out));
  } else {
    add_band(rows, width, 0, sums);
  }
}

/// Adds the triangle's output rows `first..` that `out` holds (whole rows of `width`) from every row of `rows`.
fn add_band<'a>(mut rows: impl Iterator<Item = &'a [f32]>, width: usize, first: usize, out: &mut [f64]) {
  let last = (first + out.len() / width).min(width);

  loop {
    let block: [Option<&[f32]>; BLOCK_ROWS] = std::array::from_fn(|_| rows.next());

    match block {
      [Some(r0), Some(r1), Some(r2), Some(r3)] => {
        for i in first..last {
          let (a0, a1, a2, a3) = (f64::from(r0[i]), f64::from(r1[i]), f64::from(r2[i]), f64::from(r3[i]));
          let upper = &mut out[(i - first) * width + i..(i - first + 1) * width];

          for ((((sum, &b0), &b1), &b2), &b3) in
            upper.iter_mut().zip(&r0[i..]).zip(&r1[i..]).zip(&r2[i..]).zip(&r3[i..])
          {
            let mut s = *sum;
            s = a0.mul_add(f64::from(b0), s);
            s = a1.mul_add(f64::from(b1), s);
            s = a2.mul_add(f64::from(b2), s);
            s = a3.mul_add(f64::from(b3), s);
            *sum = s;
          }
        }
      }
      // The last rows, fewer than a block, one at a time and still in row order.
      rest => {
        for row in rest.into_iter().flatten() {
          for i in first..last {
            let a = f64::from(row[i]);
            let upper = &mut out[(i - first) * width + i..(i - first + 1) * width];

            for (sum, &b) in upper.iter_mut().zip(&row[i..]) {
              *sum = a.mul_add(f64::from(b), *sum);
            }
          }
        }

        return;
      }
    }
  }
}

#[cfg(test)]
mod tests;
