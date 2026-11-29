//! The device batch the models read: one step as device tensors, the same for the resident and the streamed feed,
//! and the fit applied on the device ([`FitOp`]).

mod fit;

use burn::tensor::{Bool, Int, Tensor};

use crate::dropout::{DropCx, Group, MaskSource, Mode};

pub use fit::{FitOp, FitScale, FitTables};

/// The errors of the `batch` module.
///
/// # Examples
///
/// ```
/// use the_nn::batch::BatchError;
///
/// let error = BatchError::Class { class: 4, table: "group", row: 9, rows: 3 };
///
/// assert_eq!(error.to_string(), "class 4 points at group row 9, but the group table has only 3 rows");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum BatchError {
  /// A fit table whose length does not match the shape the others give it.
  #[error("fit table `{table}` holds {found} values, but the other tables call for {expected}")]
  Table {
    /// The table.
    table: &'static str,
    /// The length the other tables imply.
    expected: usize,
    /// Its length.
    found: usize,
  },

  /// A class that points past its fit group or recording table.
  #[error("class {class} points at {table} row {row}, but the {table} table has only {rows} rows")]
  Class {
    /// The class.
    class: usize,
    /// `group` or `recording`.
    table: &'static str,
    /// The row it names.
    row: u32,
    /// The rows there are.
    rows: usize,
  },

  /// A value of a fit table that is not finite.
  #[error("fit table `{table}` holds a value that is not finite (NaN or infinity)")]
  NotFinite {
    /// The table.
    table: &'static str,
  },
}

/// One step as device tensors; identical for the resident and the streamed feed.
#[derive(Clone, Debug)]
pub struct DeviceBatch {
  /// The temporal stage, one tile per ladder shape.
  pub tiles: Vec<Tile>,
  /// `[B * L]`: the row of the step's word table each word slot takes, or the table's zero row.
  pub place: Tensor<1, Int>,
  /// `[B, L]`: the word slots that hold a word.
  pub word_mask: Tensor<2, Bool>,
  /// `[B]`: the readings' dropout row ids (their unit rows).
  pub keys: Tensor<1, Int>,
  /// Readings in the batch, `B`.
  pub rows: usize,
  /// Word slots per reading, `L`.
  pub words: usize,
  /// The update index of the step.
  pub update: u64,
  /// The run's seed.
  pub seed: u64,
  /// Host-made mask tensors, or `Device` to build them from the keys.
  pub masks: MaskSource,
}

impl DeviceBatch {
  /// The dropout context of tile `index`.
  ///
  /// # Panics
  ///
  /// If there is no tile `index`.
  #[must_use]
  pub fn tile_cx(&self, index: usize, mode: Mode) -> DropCx<'_> {
    DropCx {
      mode,
      seed: self.seed,
      update: self.update,
      keys: &self.tiles[index].keys,
      source: &self.masks,
      group: Group::Tile(index),
    }
  }

  /// The dropout context of the readings: the word stack, the pools above it and the head.
  #[must_use]
  pub fn readings_cx(&self, mode: Mode) -> DropCx<'_> {
    DropCx {
      mode,
      seed: self.seed,
      update: self.update,
      keys: &self.keys,
      source: &self.masks,
      group: Group::Readings,
    }
  }
}

/// The windows of one ladder shape.
#[derive(Clone, Debug)]
pub struct Tile {
  /// `[W, s n + k - s, C]` f32 samples for a stem of kernel `k` and stride `s`, the fit not applied, zero padded.
  pub samples: Tensor<3>,
  /// `[W, s n + k - s]`: sample validity, false in padding.
  pub valid: Tensor<2, Bool>,
  /// `[W]`: each window's row of the fit and good-channel tables (its class).
  pub class: Tensor<1, Int>,
  /// `[W]`: each window's dropout row id (its epoch row).
  pub keys: Tensor<1, Int>,
  /// Tokens per window, `n`.
  pub tokens: usize,
  /// Windows in the tile, `W`.
  pub windows: usize,
}

impl Tile {
  /// The kernel of the default stem, in samples.
  pub const DEFAULT_KERNEL: usize = 25;

  /// The stride of the default stem, in samples.
  pub const DEFAULT_STRIDE: usize = 4;

  /// Samples per window for `tokens` tokens under the default stem (kernel 25, stride 4): `4 n + 21`, the stem's
  /// padding included. [`samples_with`](Self::samples_with) gives any other stem's.
  #[must_use]
  pub const fn samples_for(tokens: usize) -> usize {
    Self::samples_with(tokens, Self::DEFAULT_KERNEL, Self::DEFAULT_STRIDE)
  }

  /// Samples per window for `tokens` tokens under a stem of kernel `kernel` and stride `stride`: `s n + k - s`, the
  /// stem's padding included, as [`Stem::rows_for`](crate::encoder::Stem::rows_for) gives it.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_nn::batch::Tile;
  ///
  /// assert_eq!(Tile::samples_with(8, 25, 4), Tile::samples_for(8));
  /// assert_eq!(Tile::samples_with(8, 21, 4), 4 * 8 + 17);
  /// ```
  #[must_use]
  pub const fn samples_with(tokens: usize, kernel: usize, stride: usize) -> usize {
    (stride * tokens + kernel).saturating_sub(stride)
  }
}

#[cfg(test)]
mod tests;
