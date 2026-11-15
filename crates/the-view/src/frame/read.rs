//! Reads one epoch's samples into the caller's buffers, resampled and re-referenced.

use crate::epochs::{epoch, segment};
use crate::error::ViewError;
use crate::table::at;

use super::Frame;

impl Frame {
  /// Reads epoch `row` into `out` (`length x channels`, row-major) and each row's validity into `valid`: the kept
  /// channels, resampled and re-referenced; an invalid row reads zero.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`] if the frame does not hold the epoch or the buffers are not its size, and as the IR
  /// fails.
  pub(crate) fn prepare(&self, row: u32, out: &mut [f32], valid: &mut [u8]) -> Result<(), ViewError> {
    let source = self
      .source(row)
      .ok_or_else(|| ViewError::Request(format!("epoch row {row} is not in the frame")))?;
    let (width, length) = (self.channels.len(), self.lengths[row as usize] as usize);

    if out.len() != length * width || valid.len() != length {
      return Err(ViewError::Request(format!(
        "epoch row {row}: buffers do not hold {length} rows"
      )));
    }

    let tables = self.epochs.tables();
    let found = tables.epochs()[row as usize];
    let first = at(found[epoch::FIRST]);
    let segments: &[[i64; segment::WIDTH]] = &tables.segments()[first..first + at(found[epoch::COUNT])];

    let (mut out_rows, mut flags) = (out.chunks_exact_mut(width.max(1)), valid.iter_mut());

    for segment in segments {
      let input = source.rows(segment)?;

      for (input_row, (out_row, flag)) in input
        .chunks_exact(source.channels)
        .zip(out_rows.by_ref().zip(flags.by_ref()))
      {
        let ok = source.kept.row(input_row, out_row);

        if !ok {
          out_row.fill(0.0);
        }

        *flag = u8::from(ok);
      }
    }

    Ok(())
  }
}
