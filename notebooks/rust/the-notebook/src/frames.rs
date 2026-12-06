//! Small frame builders the other modules share.

use polars::prelude::{Column, DataFrame};

use crate::error::NbResult;

/// A frame of equal-length `columns`.
///
/// # Errors
///
/// A polars error when the columns differ in length or repeat a name.
pub(crate) fn frame(columns: Vec<Column>) -> NbResult<DataFrame> {
  let height = columns.first().map_or(0, Column::len);

  Ok(DataFrame::new(height, columns)?)
}

/// The first 16 hex digits of a 64-digit key: the run id the CLI prints.
#[must_use]
pub fn short(key: &str) -> &str {
  key.get(..16).unwrap_or(key)
}
