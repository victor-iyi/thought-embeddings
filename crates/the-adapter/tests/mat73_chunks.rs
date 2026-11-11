//! Chunked v7.3 datasets decode to the same values whichever path a chunk takes: inflated straight into its rows
//! (several at once on threads when the dataset is large), or decoded alone and copied (an edge chunk, a shuffled
//! one, one that does not span whole rows), and whether or not the source is read in order.

#![allow(clippy::unwrap_used, reason = "a test fails loudly on any error")]

use std::io::Cursor;

use the_adapter::mat::{Data, Numeric, Value};
use the_adapter::mat73::Mat73File;
use the_adapter::mat73::testing::{WriteOptions, write_mat73};

/// `n` pseudo-random 64-bit words (xorshift), which do not compress.
fn words(n: u32) -> impl Iterator<Item = u64> {
  let mut state = 0x9e37_79b9_7f4a_7c15_u64;

  (0..n).map(move |_| {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;

    state
  })
}

/// A `105 x samples` double matrix of values in [1, 2) that barely compress.
fn noisy(samples: u32) -> Value {
  let values = words(105 * samples)
    .map(|w| f64::from_bits((w >> 12) | 0x3ff0_0000_0000_0000))
    .collect();

  Value::Numeric(Numeric::new([105, samples], Data::F64(values)))
}

/// `value` written with `options`, then read back whole, in order and out of order.
fn read_both_ways(value: &Value, options: WriteOptions) -> [Value; 2] {
  let bytes = write_mat73(&[("v", value)], options).unwrap();

  [true, false].map(|in_order| {
    let mut file = Mat73File::open_with(Cursor::new(bytes.clone()), in_order).unwrap();
    file.read("v").unwrap().unwrap()
  })
}

/// Chunks of whole rows (HDF5 shape `samples x 105`), MATLAB's own layout.
fn rows(rows: u64, shuffle: bool) -> WriteOptions {
  WriteOptions {
    compact_up_to: 0,
    chunk: Some([rows, 105]),
    shuffle,
  }
}

#[test]
fn a_large_matrix_of_whole_row_chunks_with_an_edge_chunk_reads_back_as_written() {
  // 2,000 samples in chunks of 76: 26 whole chunks (1.6 MB, inflated on threads) and one edge chunk of 24 rows.
  let value = noisy(2000);

  for read in read_both_ways(&value, rows(76, false)) {
    assert_eq!(read, value);
  }
}

#[test]
fn a_small_matrix_of_whole_row_chunks_inflates_on_one_thread_and_reads_back() {
  let value = noisy(100);

  for read in read_both_ways(&value, rows(76, false)) {
    assert_eq!(read, value);
  }
}

#[test]
fn shuffled_chunks_and_chunks_narrower_than_a_row_are_decoded_alone_and_read_back() {
  let value = noisy(700);

  for options in [rows(76, true), rows(64, true), WriteOptions::default()] {
    for read in read_both_ways(&value, options) {
      assert_eq!(read, value, "{options:?}");
    }
  }
}

#[test]
fn chunks_storing_more_than_one_batch_are_inflated_in_several_and_read_back() {
  // 37.8 MB of incompressible words: more stored bytes than one 32 MiB batch holds.
  let value = Value::Numeric(Numeric::new([105, 45_000], Data::U64(words(105 * 45_000).collect())));

  for read in read_both_ways(&value, rows(200, false)) {
    assert_eq!(read, value);
  }
}

#[test]
fn every_whole_value_reads_the_same_in_order_or_not() {
  let value = Value::Cell(the_adapter::mat::Cell {
    dims: [1, 3].into(),
    items: vec![noisy(3), Value::Empty, noisy(300)],
  });

  let [ordered, unordered] = read_both_ways(&value, rows(76, false));
  assert_eq!(ordered, value);
  assert_eq!(unordered, value);
}
