//! Tests of the blocked Gram triangle: the bits of a row-by-row loop, on one thread as on many.

use super::*;

/// The loop the blocks replace: every row's outer product added into the upper triangle, one entry at a time.
fn row_by_row(rows: &[f32], width: usize) -> Vec<f64> {
  let mut sums = vec![0.0; width * width];

  for row in rows.chunks_exact(width) {
    for i in 0..width {
      let xi = f64::from(row[i]);

      for (sum, &xj) in sums[i * width + i..(i + 1) * width].iter_mut().zip(&row[i..]) {
        *sum += xi * f64::from(xj);
      }
    }
  }

  sums
}

/// `count` values over several orders of magnitude, both signs and every exponent of f32's subnormals, from a seed.
#[expect(clippy::cast_precision_loss, reason = "a 24-bit draw, exact in f32")]
fn values(count: usize, seed: u64) -> Vec<f32> {
  let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;

  (0..count)
    .map(|index| {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;

      let unit = (state >> 40) as f32 / (1 << 24) as f32 - 0.5;
      let scale = [1e-40_f32, 1e-3, 1.0, 37.0, 1e4, 3e18][index % 6];

      unit * scale
    })
    .collect()
}

/// The blocked triangle of `rows`, its lower half zero.
fn blocked(rows: &[f32], width: usize) -> Vec<f64> {
  let mut sums = vec![0.0; width * width];

  add_upper(rows.chunks_exact(width), width, &mut sums);

  sums
}

/// Whether two triangles are the same bits.
fn same_bits(a: &[f64], b: &[f64]) -> bool {
  a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

#[test]
fn the_blocked_triangle_is_the_row_by_row_loop_bit_for_bit() {
  let shapes = [
    (0, 3),
    (1, 1),
    (3, 2),
    (4, 4),
    (7, 5),
    (40, 8),
    (13, 9),
    (64, 17),
    (25, 64),
    (300, 105),
    (11, 130),
  ];

  for (rows, width) in shapes {
    let data = values(rows * width, (rows * 1000 + width) as u64);

    assert!(
      same_bits(&blocked(&data, width), &row_by_row(&data, width)),
      "{rows} rows of {width} channels"
    );
  }
}

#[test]
fn the_blocked_triangle_is_the_same_bits_on_one_thread_as_on_many() -> Result<(), rayon::ThreadPoolBuildError> {
  let one = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;

  // Above and below the size from which the bands run side by side.
  for (rows, width) in [(300, 105), (200, 128), (2000, 64), (9, 48)] {
    let data = values(rows * width, width as u64);
    let (alone, many) = (one.install(|| blocked(&data, width)), blocked(&data, width));

    assert!(same_bits(&alone, &many), "{rows} rows of {width} channels");
    assert!(
      same_bits(&many, &row_by_row(&data, width)),
      "{rows} rows of {width} channels"
    );
  }

  Ok(())
}
