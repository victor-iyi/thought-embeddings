//! Chunked v7.3 datasets decode to the same values whichever path a chunk takes.
//!
//! Inflated straight into its rows (several at once on the caller's pool when the dataset is large), read straight into
//! them (a chunk stored unfiltered), or decoded alone and copied (a shuffled chunk, one that does not span whole rows);
//! whatever the shape of the B-tree that lists the chunks; and whether or not the source is read in order.

#![expect(clippy::unwrap_used, reason = "a test fails loudly on any error")]

use std::io::Cursor;

use the_adapter::hdf5::Hdf5Error;
use the_adapter::mat::{Cell, Data, Dims, Numeric, Value};
use the_adapter::mat73::testing::{WriteOptions, write_mat73};
use the_adapter::mat73::{Mat73Error, Mat73File};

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

/// An array of `dims` (MATLAB order) whose `i`-th value is `i`, as 32-bit integers.
fn counting(dims: &[u32]) -> Value {
  let values = (0..dims.iter().product::<u32>().cast_signed()).collect();

  Value::Numeric(Numeric::new(Dims::new(dims), Data::I32(values)))
}

/// `value` written with `options`, then read back whole, in order and out of order.
fn read_both_ways(value: &Value, options: WriteOptions) -> [Value; 2] {
  let bytes = write_mat73(&[("v", value)], options).unwrap();

  [true, false].map(|in_order| {
    let mut file = Mat73File::open_with(Cursor::new(bytes.clone()), in_order).unwrap();
    file.read("v").unwrap().unwrap()
  })
}

/// Every dataset chunked, `rows` rows of 105 values to a chunk.
///
/// Chunks of whole rows of a `105 x n` matrix (HDF5 shape `n x 105`), MATLAB's own layout.
fn rows(rows: u64, shuffle: bool) -> WriteOptions {
  WriteOptions {
    compact_up_to: 0,
    chunk: Some([rows, 105]),
    shuffle,
    ..WriteOptions::default()
  }
}

/// Each chunk of the one chunked dataset in `bytes`, as (absolute offset, stored length), in the tree's order.
///
/// The file must have one B-tree node per tree and 2-D chunks.
fn chunks_of(bytes: &[u8]) -> Vec<(usize, usize)> {
  // A chunk B-tree leaf node: its signature, node type 1, level 0.
  let node = bytes.windows(6).position(|w| w == b"TREE\x01\x00").unwrap();
  let count = usize::from(u16::from_le_bytes([bytes[node + 6], bytes[node + 7]]));
  let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());

  // After the 24-byte node head, each entry is a 32-byte key (stored size, mask, three offsets) and an address
  // relative to the 512-byte MATLAB header.
  (0..count)
    .map(|i| {
      let entry = node + 24 + i * 40;
      let stored = u32::from_le_bytes(bytes[entry..entry + 4].try_into().unwrap());

      (usize::try_from(word(entry + 32)).unwrap() + 512, stored as usize)
    })
    .collect()
}

#[test]
fn a_large_matrix_of_whole_row_chunks_with_an_edge_chunk_reads_back_as_written() {
  // 2,000 samples in chunks of 76: 26 whole chunks and one of 24 rows, 1.7 MB inflated together on the pool.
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
  let value = Value::Cell(Cell {
    dims: [1, 3].into(),
    items: vec![noisy(3), Value::Empty, noisy(300)],
  });

  let [ordered, unordered] = read_both_ways(&value, rows(76, false));
  assert_eq!(ordered, value);
  assert_eq!(unordered, value);
}

#[test]
fn a_matrix_reads_the_same_on_a_pool_of_any_size() {
  let value = noisy(2000);
  let bytes = write_mat73(&[("v", &value)], rows(76, false)).unwrap();

  for threads in [1, 2, 7] {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();

    let read = pool.install(|| {
      let mut file = Mat73File::open(Cursor::new(&bytes)).unwrap();
      file.read("v").unwrap().unwrap()
    });

    assert_eq!(read, value, "{threads} threads");
  }
}

#[test]
fn chunks_stored_unfiltered_are_read_straight_into_place_whole_or_cut_at_the_last_row() {
  // 100 rows in chunks of 30: the fourth chunk has 10 rows inside the dataset. With every chunk stored plain, then
  // every second one, the last chunk is plain; with every third, it is deflated between plain ones.
  let value = noisy(100);

  for plain_every in [1, 2, 3] {
    let options = WriteOptions {
      plain_every: Some(plain_every),
      ..rows(30, false)
    };

    for read in read_both_ways(&value, options) {
      assert_eq!(read, value, "every {plain_every}");
    }

    // The same chunks, narrower than a row or shuffled, take the copying path.
    for narrow in [
      WriteOptions {
        chunk: Some([30, 64]),
        ..options
      },
      WriteOptions {
        shuffle: true,
        ..options
      },
    ] {
      for read in read_both_ways(&value, narrow) {
        assert_eq!(read, value, "{narrow:?}");
      }
    }
  }
}

#[test]
fn chunks_listed_by_a_b_tree_of_several_levels_read_back_in_their_order() {
  // 27 chunks: with 3 entries to a node, 9 leaf nodes under 3 nodes under a root; with 2, five levels.
  let value = noisy(27 * 8);

  for fanout in [2, 3, 5, 26, 27] {
    let options = WriteOptions {
      fanout: Some(fanout),
      ..rows(8, false)
    };

    for read in read_both_ways(&value, options) {
      assert_eq!(read, value, "{fanout} entries to a node");
    }
  }
}

#[test]
fn chunked_arrays_of_one_three_and_four_dimensions_read_back() {
  let chunked = |chunk: [u64; 2], shuffle: bool| WriteOptions {
    compact_up_to: 0,
    chunk: Some(chunk),
    chunk_any_rank: true,
    shuffle,
    fanout: Some(4),
    ..WriteOptions::default()
  };

  // MATLAB dims are HDF5's reversed: a `4 x 5 x 30` array has the HDF5 shape `30 x 5 x 4`.
  let cases = [
    // Whole-row chunks of 7 rows: four of them and one of 2 rows.
    (counting(&[4, 5, 30]), chunked([7, 8], false)),
    // The same, stored plain every second chunk.
    (
      counting(&[4, 5, 30]),
      WriteOptions {
        plain_every: Some(2),
        ..chunked([7, 8], false)
      },
    ),
    // Chunks of 7 x 3 x 3: cut at the end of every dimension.
    (counting(&[4, 5, 30]), chunked([7, 3], false)),
    (counting(&[4, 5, 30]), chunked([7, 3], true)),
    // Four dimensions, and a chunk as large as the whole array.
    (counting(&[3, 2, 4, 5]), chunked([2, 3], false)),
    (counting(&[3, 2, 4, 5]), chunked([9, 9], true)),
    // One element in every dimension but one.
    (counting(&[1, 1, 50]), chunked([8, 1], false)),
    (counting(&[50, 1]), chunked([1, 8], false)),
  ];

  for (value, options) in cases {
    for read in read_both_ways(&value, options) {
      assert_eq!(read, value, "{options:?}");
    }
  }
}

#[test]
fn a_damaged_chunk_is_an_error_naming_the_first_one_in_the_dataset_on_any_pool() {
  let value = noisy(2000);
  let bytes = write_mat73(&[("v", &value)], rows(76, false)).unwrap();
  let chunks = chunks_of(&bytes);

  assert_eq!(chunks.len(), 27);

  // Chunks 6 and 21 are damaged in the middle; chunk 6 comes first in the dataset.
  let mut damaged = bytes.clone();

  for &(at, len) in [&chunks[6], &chunks[21]] {
    damaged[at + len / 2] ^= 0xff;
  }

  for threads in [1, 2, 7] {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();

    for in_order in [true, false] {
      let result = pool.install(|| {
        let mut file = Mat73File::open_with(Cursor::new(&damaged), in_order).unwrap();
        file.read("v")
      });

      let first = chunks[6].0 as u64;

      assert!(
        matches!(&result, Err(Mat73Error::Hdf5(Hdf5Error::Malformed { offset, .. })) if *offset == first),
        "{threads} threads, in order {in_order}: {result:?}"
      );
    }
  }

  // The last chunk has 24 of its 76 rows inside the dataset. Damage past those rows is still caught: the chunk is
  // inflated to its end, where its checksum is.
  let (at, len) = chunks[26];
  let mut damaged = bytes.clone();
  damaged[at + len - 100] ^= 0xff;

  let result = Mat73File::open(Cursor::new(&damaged)).unwrap().read("v");

  assert!(
    matches!(&result, Err(Mat73Error::Hdf5(Hdf5Error::Malformed { offset, .. })) if *offset == at as u64),
    "{result:?}"
  );
}

#[test]
fn a_chunk_that_claims_more_bytes_than_the_file_holds_is_malformed() {
  let value = noisy(300);
  let bytes = write_mat73(&[("v", &value)], rows(76, false)).unwrap();
  let node = bytes.windows(6).position(|w| w == b"TREE\x01\x00").unwrap();

  // The second chunk's stored size, forged: far past the end of the file.
  let mut forged = bytes.clone();
  let size = node + 24 + 40;
  forged[size..size + 4].copy_from_slice(&0x7fff_ff00_u32.to_le_bytes());

  for in_order in [true, false] {
    let result = Mat73File::open_with(Cursor::new(&forged), in_order).unwrap().read("v");

    assert!(
      matches!(&result, Err(Mat73Error::Hdf5(Hdf5Error::Malformed { what, .. })) if what.contains("past the end")),
      "{result:?}"
    );
  }
}

#[test]
fn a_dataset_with_a_missing_or_repeated_chunk_is_refused_before_any_chunk_is_read() {
  let value = noisy(300);
  let bytes = write_mat73(&[("v", &value)], rows(76, false)).unwrap();
  let node = bytes.windows(6).position(|w| w == b"TREE\x01\x00").unwrap();
  let chunks = chunks_of(&bytes);

  assert_eq!(chunks.len(), 4);

  // The first chunk's bytes are damaged too: an error from reading it would come first if chunks were read.
  let damage = |file: &mut Vec<u8>| file[chunks[0].0 + chunks[0].1 / 2] ^= 0xff;

  // One chunk fewer: the node's entry count, lowered (its last key then names the dropped chunk, which is ignored).
  let mut missing = bytes.clone();
  missing[node + 6] = 3;
  damage(&mut missing);

  let result = Mat73File::open(Cursor::new(&missing)).unwrap().read("v");

  assert!(
    matches!(&result, Err(Mat73Error::Hdf5(Hdf5Error::Unsupported { what, .. })) if what.contains("fill value")),
    "{result:?}"
  );

  // The third chunk given the second one's place: its first offset (row 152) overwritten with row 76.
  let mut repeated = bytes.clone();
  let offset = node + 24 + 2 * 40 + 8;
  repeated[offset..offset + 8].copy_from_slice(&76_u64.to_le_bytes());
  damage(&mut repeated);

  let result = Mat73File::open(Cursor::new(&repeated)).unwrap().read("v");

  assert!(
    matches!(&result, Err(Mat73Error::Hdf5(Hdf5Error::Malformed { what, .. })) if what.starts_with("two chunks at")),
    "{result:?}"
  );
}

/// Chunks narrower than a row: 16 rows by 52 of the 105 columns, MATLAB's own shape for a small file.
fn narrow(shuffle: bool) -> WriteOptions {
  WriteOptions {
    compact_up_to: 0,
    chunk: Some([16, 52]),
    shuffle,
    ..WriteOptions::default()
  }
}

#[test]
fn a_large_matrix_of_chunks_narrower_than_a_row_reads_back_on_a_pool_of_any_size() {
  // 4760 x 105 doubles in 894 chunks, with edge chunks in both directions.
  let value = noisy(4760);

  for shuffle in [false, true] {
    let bytes = write_mat73(&[("v", &value)], narrow(shuffle)).unwrap();

    for threads in [1, 2, 7] {
      let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();

      for in_order in [true, false] {
        let read = pool.install(|| {
          let mut file = Mat73File::open_with(Cursor::new(&bytes), in_order).unwrap();
          file.read("v").unwrap().unwrap()
        });

        assert!(
          read == value,
          "shuffle {shuffle}, {threads} threads, in order {in_order}"
        );
      }
    }
  }
}

#[test]
fn a_damaged_chunk_narrower_than_a_row_is_an_error_naming_the_first_one_in_the_dataset_on_any_pool() {
  let value = noisy(1200);

  for shuffle in [false, true] {
    let bytes = write_mat73(&[("v", &value)], narrow(shuffle)).unwrap();
    let chunks = chunks_of(&bytes);

    assert!(chunks.len() > 200, "{} chunks", chunks.len());

    let mut damaged = bytes.clone();

    for &(at, len) in [&chunks[6], &chunks[200]] {
      damaged[at + len / 2] ^= 0xff;
    }

    for threads in [1, 2, 7] {
      let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();

      let result = pool.install(|| Mat73File::open(Cursor::new(&damaged)).unwrap().read("v"));
      let first = chunks[6].0 as u64;

      assert!(
        matches!(&result, Err(Mat73Error::Hdf5(Hdf5Error::Malformed { offset, .. })) if *offset == first),
        "shuffle {shuffle}, {threads} threads: {result:?}"
      );
    }
  }
}
