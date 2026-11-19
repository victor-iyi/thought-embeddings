//! The host source of dropout masks: one byte per element, built where the feed builds the batch.

use the_compute::counter::lowbias32;

use super::{ELEMENT_STEP, row_key, threshold};

/// Writes the keep mask of `site` for the rows `row_ids` into `out`: one byte per element, 1 to keep and 0 to drop,
/// `per_row` elements per row, row-major.
///
/// Element `e` of a row is kept when `lowbias32(key + e * 0x9E3779B9) >= round(rate * 2^32)`, with the row's key
/// from [`row_key`]. A rate of 0 keeps everything.
///
/// # Panics
///
/// If `out` is not `row_ids.len() * per_row` long.
///
/// # Examples
///
/// ```
/// let mut first = vec![0_u8; 2 * 8];
/// let mut again = vec![0_u8; 8];
///
/// the_nn::dropout::host_mask(7, 1, 3, &[10, 11], 8, 0.5, &mut first);
/// the_nn::dropout::host_mask(7, 1, 3, &[11], 8, 0.5, &mut again);
///
/// assert_eq!(first[8..], again, "a row's mask does not depend on the rows beside it");
/// ```
pub fn host_mask(seed: u64, site: u32, update: u64, row_ids: &[u32], per_row: usize, rate: f64, out: &mut [u8]) {
  assert_eq!(
    out.len(),
    row_ids.len() * per_row,
    "{} rows of {per_row} elements",
    row_ids.len()
  );

  let threshold = threshold(rate);

  // Sequential: the feed worker calls this once per (tile, site) on its own bounded pool, so the parallelism is
  // across calls; this crate does not depend on rayon.
  for (row, bytes) in row_ids.iter().zip(out.chunks_exact_mut(per_row.max(1))) {
    let key = row_key(seed, site, update, *row);
    let mut step = key;

    for byte in bytes {
      *byte = u8::from(u64::from(lowbias32(step)) >= threshold);
      step = step.wrapping_add(ELEMENT_STEP);
    }
  }
}
