//! Tests of reading whole datasets from a file: which buffers a read uses, and that it gives them back.

use std::io::Cursor as Bytes;

use super::*;
use crate::hdf5::object::Object;
use crate::hdf5::scratch::RAW_BATCH;
use crate::mat::{Data, Numeric, Value};
use crate::mat73::testing::{WriteOptions, write_mat73};

/// A `columns x rows` double matrix (HDF5 shape `rows x columns`) of values that barely compress.
fn noisy(columns: u32, rows: u32) -> Value {
  let mut state = 0x9e37_79b9_7f4a_7c15_u64;

  let values = (0..columns * rows)
    .map(|_| {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;

      f64::from_bits((state >> 12) | 0x3ff0_0000_0000_0000)
    })
    .collect();

  Value::Numeric(Numeric::new([columns, rows], Data::F64(values)))
}

/// The bytes of a numeric `value`, as its dataset holds them.
fn bytes_of(value: &Value) -> &[u8] {
  value.as_numeric().map_or(&[], |numeric| numeric.real.as_bytes())
}

/// A file holding `value` as its one variable, written with `options`, and the variable's object.
fn file_of(value: &Value, options: WriteOptions) -> (Hdf5File<Bytes<Vec<u8>>>, Object) {
  let bytes = write_mat73(&[("v", value)], options).unwrap_or_else(|e| panic!("{e}"));

  open_v(bytes)
}

/// The file `bytes` holds, and the object of its variable `v`.
fn open_v(bytes: Vec<u8>) -> (Hdf5File<Bytes<Vec<u8>>>, Object) {
  let mut file = Hdf5File::open(Bytes::new(bytes)).unwrap_or_else(|e| panic!("{e}"));
  let root = file.object(file.root()).unwrap_or_else(|e| panic!("{e}"));
  let group = root.as_group().unwrap_or_else(|| panic!("the root is a group"));
  let address = file.child(group, "v").unwrap_or_else(|e| panic!("{e}"));
  let object = file
    .object(address.unwrap_or_default())
    .unwrap_or_else(|e| panic!("{e}"));

  (file, object)
}

/// Every dataset chunked, in chunks of `chunk`.
fn chunked(chunk: [u64; 2]) -> WriteOptions {
  WriteOptions {
    compact_up_to: 0,
    chunk: Some(chunk),
    ..WriteOptions::default()
  }
}

#[test]
fn the_last_rows_of_a_dataset_are_inflated_with_the_batch_and_never_copied() {
  // 100 rows in chunks of 76: one whole chunk, and one with 24 of its rows inside the dataset.
  let value = noisy(105, 100);
  let (mut file, object) = file_of(&value, chunked([76, 105]));
  let dataset = object.as_dataset().unwrap_or_else(|| panic!("a matrix is a dataset"));

  assert_eq!(file.read(dataset).ok().as_deref(), Some(bytes_of(&value)));

  // Both chunks went through the batch: the buffers of the one-chunk-at-a-time path were never needed.
  let chunks = &file.scratch.chunks;

  assert!(
    chunks.raw.capacity() > 0,
    "the chunks were queued to be inflated together"
  );

  assert_eq!(chunks.chunk_raw.capacity(), 0, "a chunk was read to be decoded alone");
  assert_eq!(chunks.chunk.capacity(), 0, "a chunk was decoded alone and copied");
}

#[test]
fn chunks_stored_unfiltered_are_read_into_their_rows_through_no_buffer_at_all() {
  let value = noisy(105, 100);

  let options = WriteOptions {
    plain_every: Some(1),
    ..chunked([76, 105])
  };

  let (mut file, object) = file_of(&value, options);
  let dataset = object.as_dataset().unwrap_or_else(|| panic!("a matrix is a dataset"));

  assert_eq!(file.read(dataset).ok().as_deref(), Some(bytes_of(&value)));

  let chunks = &file.scratch.chunks;

  assert_eq!(
    (
      chunks.raw.capacity(),
      chunks.chunk_raw.capacity(),
      chunks.chunk.capacity()
    ),
    (0, 0, 0)
  );
}

#[test]
fn a_chunk_that_claims_more_bytes_than_the_file_holds_is_refused_before_its_buffer_is_made() {
  let value = noisy(105, 300);
  let mut bytes = write_mat73(&[("v", &value)], chunked([76, 105])).unwrap_or_else(|e| panic!("{e}"));

  // The chunk B-tree's one leaf node; after its 24-byte head each entry is 40 bytes, starting with the stored size.
  let node = bytes
    .windows(6)
    .position(|w| w == b"TREE\x01\x00")
    .unwrap_or_else(|| panic!("a chunk B-tree"));

  // The second chunk claims a mebibyte more than the whole file: well under a batch, so a buffer would be kept.
  let forged = u32::try_from(bytes.len() + (1 << 20)).unwrap_or(u32::MAX);
  let size = node + 24 + 40;
  bytes[size..size + 4].copy_from_slice(&forged.to_le_bytes());

  let (mut file, object) = open_v(bytes);
  let dataset = object.as_dataset().unwrap_or_else(|| panic!("a matrix is a dataset"));
  let result = file.read(dataset);

  assert!(
    matches!(&result, Err(Hdf5Error::Malformed { what, .. }) if what.contains("past the end")),
    "{result:?}"
  );

  // Only the first chunk reached the batch's buffer.
  let raw = file.scratch.chunks.raw.capacity();

  assert!(raw < 1 << 20, "{raw} bytes were made room for");
}

#[test]
fn a_second_read_reuses_the_first_ones_chunk_list_and_buffers() {
  let value = noisy(105, 400);
  let (mut file, object) = file_of(&value, chunked([76, 105]));
  let dataset = object.as_dataset().unwrap_or_else(|| panic!("a matrix is a dataset"));

  assert_eq!(file.read(dataset).ok().as_deref(), Some(bytes_of(&value)));

  let kept = (
    file.scratch.leaves.as_ptr(),
    file.scratch.leaves.capacity(),
    file.scratch.chunks.claimed.as_ptr(),
    file.scratch.chunks.raw.as_ptr(),
    file.scratch.chunks.pending.as_ptr(),
  );

  assert!(kept.1 >= 6, "room for the dataset's six chunks was kept");
  assert_eq!(file.read(dataset).ok().as_deref(), Some(bytes_of(&value)));

  let again = (
    file.scratch.leaves.as_ptr(),
    file.scratch.leaves.capacity(),
    file.scratch.chunks.claimed.as_ptr(),
    file.scratch.chunks.raw.as_ptr(),
    file.scratch.chunks.pending.as_ptr(),
  );

  assert_eq!(again, kept, "the second read allocated a working buffer of its own");
}

#[test]
fn the_working_buffers_a_read_keeps_are_bounded_whatever_the_dataset() {
  assert_eq!(KEPT_LEAVES * size_of::<ChunkEntry>(), 256 << 10);

  // One value to a chunk: more chunks than the list keeps room for.
  let count = u32::try_from(KEPT_LEAVES).unwrap_or(u32::MAX) + 500;
  let values = (0..count).map(f64::from).collect();
  let value = Value::Numeric(Numeric::new([1, count], Data::F64(values)));
  let (mut file, object) = file_of(&value, chunked([1, 1]));
  let dataset = object.as_dataset().unwrap_or_else(|| panic!("a matrix is a dataset"));

  assert_eq!(file.read(dataset).ok().as_deref(), Some(bytes_of(&value)));

  let scratch = &file.scratch;

  assert!(
    scratch.leaves.capacity() <= KEPT_LEAVES,
    "{} chunk entries kept",
    scratch.leaves.capacity()
  );

  assert!(scratch.leaves.is_empty() || scratch.leaves.len() <= KEPT_LEAVES);
  assert!(scratch.chunks.raw.capacity() <= RAW_BATCH);
  assert!(scratch.chunks.pending.is_empty() && scratch.chunks.raw.is_empty());
}

#[test]
fn a_dataset_of_references_is_read_as_addresses_and_any_other_is_refused() {
  let cell = Value::Cell(crate::mat::Cell {
    dims: [1, 3].into(),
    items: vec![Value::Empty, noisy(2, 2), Value::Empty],
  });

  let (mut file, object) = file_of(&cell, WriteOptions::default());
  let dataset = object.as_dataset().unwrap_or_else(|| panic!("a cell is a dataset"));

  let references = file.read_references(dataset).unwrap_or_else(|e| panic!("{e}"));
  let data = file.read(dataset).unwrap_or_else(|e| panic!("{e}"));

  // The same addresses the two-step form gives; the two never-assigned items share one object.
  assert_eq!(file.references(&data, 0).ok().as_ref(), Some(&references));
  assert_eq!(references.len(), 3);
  assert_eq!(references[0], references[2]);
  assert_ne!(references[0], references[1]);

  let (mut file, object) = file_of(&noisy(2, 2), WriteOptions::default());
  let dataset = object.as_dataset().unwrap_or_else(|| panic!("a matrix is a dataset"));

  assert!(matches!(
    file.read_references(dataset),
    Err(Hdf5Error::Malformed { .. })
  ));
}
