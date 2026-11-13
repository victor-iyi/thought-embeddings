//! NPY tables: an array read as rows of a fixed width, checked against its shape and element type.

mod common;

use common::{TestResult, assert_entry_matches_disk};
use the_store::{Npy, NpyTable, NpyWriter, StoreError};

/// Whether `result` is an NPY error whose reason contains `why`.
fn refused<T: std::fmt::Debug>(result: &Result<T, StoreError>, why: &str) -> bool {
  matches!(result, Err(StoreError::Npy { reason, .. }) if reason.contains(why))
}

#[test]
fn rows_written_as_a_table_read_back_as_the_same_rows() -> TestResult {
  let dir = tempfile::tempdir()?;
  let rows = [[1_i64, -2, 3], [4, -5, 6], [7, -8, 9], [10, -11, 12]];
  let entry = NpyWriter::write_rows(dir.path(), "tables/spans.npy", &rows)?;

  assert_eq!(entry.path, "tables/spans.npy");

  assert_entry_matches_disk(dir.path(), &entry)?;

  let npy = Npy::open(dir.path().join("tables/spans.npy"))?;

  assert_eq!(npy.shape(), [4, 3]);
  assert_eq!(npy.rows::<i64, 3>()?, rows);

  // The same file as `write_array` gives for the same shape.
  let flat = NpyWriter::write_array(dir.path(), "flat.npy", &[4, 3], rows.as_flattened())?;

  assert_eq!((flat.bytes, flat.blake3), (entry.bytes, entry.blake3));

  Ok(())
}

#[test]
fn a_shape_or_type_that_is_not_the_rows_asked_for_is_refused_by_name() -> TestResult {
  let dir = tempfile::tempdir()?;
  NpyWriter::write_rows(dir.path(), "table.npy", &[[1_u16, 2, 3], [4, 5, 6]])?;
  NpyWriter::write_array(dir.path(), "cube.npy", &[1, 2, 3], &[0_u16; 6])?;

  let table = Npy::open(dir.path().join("table.npy"))?;

  // Six values are two rows of three, never three rows of two or six rows of one.
  let narrower = table.rows::<u16, 2>();

  assert!(
    refused(&narrower, "shape [2, 3] is not rows of 2 elements"),
    "{narrower:?}"
  );

  let single = table.rows::<u16, 1>();
  assert!(refused(&single, "(n, 1)"), "{single:?}");

  let wrong_type = table.rows::<i16, 3>();
  assert!(refused(&wrong_type, "holds <u2, not <i2"), "{wrong_type:?}");

  let cube = Npy::open(dir.path().join("cube.npy"))?.rows::<u16, 3>().map(<[_]>::len);
  assert!(refused(&cube, "shape [1, 2, 3]"), "{cube:?}");

  assert!(refused(
    &table.into_table::<u16, 6>().map(|table| table.len()),
    "rows of 6"
  ));

  Ok(())
}

#[test]
fn a_one_dimensional_array_is_rows_of_one_and_an_empty_table_has_no_rows() -> TestResult {
  let dir = tempfile::tempdir()?;
  let entry = NpyWriter::write_vec(dir.path(), "ids.npy", &[7_u32, 8, 9])?;

  assert_entry_matches_disk(dir.path(), &entry)?;

  let ids = Npy::open(dir.path().join("ids.npy"))?;

  assert_eq!(ids.shape(), [3]);
  assert_eq!(ids.rows::<u32, 1>()?, [[7], [8], [9]]);

  assert!(
    refused(&ids.rows::<u32, 3>(), "shape [3]"),
    "three values are not one row of three"
  );

  NpyWriter::write_rows::<5>(dir.path(), "empty.npy", &[] as &[[f32; 5]])?;

  let empty: NpyTable<f32, 5> = Npy::open(dir.path().join("empty.npy"))?.into_table()?;

  assert_eq!(empty.npy().shape(), [0, 5]);
  assert!(empty.is_empty() && empty.rows().is_empty());
  assert_eq!(empty.len(), 0);

  // A table of rows that hold nothing has no leading dimension to count.
  let widthless = NpyWriter::write_rows::<0>(dir.path(), "widthless.npy", &[[0_u8; 0]; 3]);
  assert!(refused(&widthless, "zero"), "{widthless:?}");

  Ok(())
}

#[test]
fn a_checked_table_hands_out_its_rows_without_a_result() -> TestResult {
  let dir = tempfile::tempdir()?;
  let rows: Vec<[f64; 2]> = (0..1000).map(|i| [f64::from(i), f64::from(i) * 0.5]).collect();
  NpyWriter::write_rows(dir.path(), "points.npy", &rows)?;

  let table: NpyTable<f64, 2> = Npy::open(dir.path().join("points.npy"))?.into_table()?;

  assert_eq!(table.len(), 1000);
  assert!(!table.is_empty());
  assert_eq!(table.rows(), rows.as_slice());
  assert_eq!(table.rows()[999], [999.0, 499.5]);
  assert_eq!(table.npy().shape(), [1000, 2]);

  let shown = format!("{table:?}");

  assert!(
    shown.starts_with("NpyTable") && shown.contains("points.npy") && shown.contains("rows: 1000"),
    "{shown}"
  );

  Ok(())
}
