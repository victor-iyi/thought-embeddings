//! Tests of the chunk grid: which sets of chunks tile a dataset, and where a chunk's elements land in it.

use std::io::Cursor as Bytes;

use super::*;
use crate::hdf5::message::{Dtype, Filter, Layout, Space};
use crate::mat::Value;
use crate::mat73::testing::{WriteOptions, write_mat73};

/// A chunk at `offsets`, stored anywhere: the grid check reads only where a chunk lies.
fn leaf(offsets: &[u64]) -> ChunkEntry {
  ChunkEntry {
    bytes: 1,
    mask: 0,
    offsets: Shape::from_slice(offsets),
    address: 0,
  }
}

/// The grid of a dataset of `shape` cut into `chunk`-shaped chunks of one-byte elements.
fn grid<'a>(shape: &'a [u64], chunk: &'a [u64]) -> Grid<'a> {
  Grid {
    shape,
    chunk,
    esize: 1,
    chunk_bytes: chunk.iter().product(),
    rows: chunk[1..] == shape[1..],
    row_bytes: shape[1..].iter().product(),
  }
}

/// One chunk for every cell of the grid of `shape` and `chunk`, first dimension slowest.
fn tiling(shape: &[u64], chunk: &[u64]) -> Vec<ChunkEntry> {
  let mut offsets = vec![0; shape.len()];
  let mut leaves = Vec::new();

  loop {
    leaves.push(leaf(&offsets));

    // The next cell: the last dimension moves fastest.
    let mut d = shape.len();

    loop {
      if d == 0 {
        return leaves;
      }

      d -= 1;
      offsets[d] += chunk[d];

      if offsets[d] < shape[d] {
        break;
      }

      offsets[d] = 0;
    }
  }
}

/// Whether `leaves` tile the dataset of `shape` and `chunk`, as [`check_grid`] judges it.
fn check(leaves: &[ChunkEntry], shape: &[u64], chunk: &[u64]) -> Result<()> {
  check_grid(leaves, &grid(shape, chunk), 0, &mut Vec::new(), 7)
}

/// The bytes of the `chunk`-shaped chunk at `offsets` of `data`, with zeros where it runs past the dataset.
///
/// `data` is a dataset of `shape` with `esize`-byte elements.
fn cut(data: &[u8], shape: &[u64], chunk: &[u64], offsets: &[u64], esize: usize) -> Vec<u8> {
  let cells: u64 = chunk.iter().product();
  let mut out = vec![0; to_usize(cells) * esize];

  for cell in 0..cells {
    // The cell's coordinates in the chunk, then in the dataset.
    let (mut rest, mut at, mut inside) = (cell, 0, true);
    let mut coordinates = vec![0; shape.len()];

    for d in (0..shape.len()).rev() {
      coordinates[d] = offsets[d] + rest % chunk[d];
      rest /= chunk[d];
      inside &= coordinates[d] < shape[d];
    }

    if !inside {
      continue;
    }

    for d in 0..shape.len() {
      at = at * shape[d] + coordinates[d];
    }

    let (from, to) = (to_usize(at) * esize, to_usize(cell) * esize);
    out[to..to + esize].copy_from_slice(&data[from..from + esize]);
  }

  out
}

#[test]
fn a_chunk_off_the_chunk_grid_or_outside_the_dataset_is_malformed() {
  assert!(check_offsets(&[76, 0], &[200, 105], &[76, 105], 0).is_ok());

  assert!(
    check_offsets(&[10, 0], &[200, 105], &[76, 105], 0).is_err(),
    "would overlap its neighbour"
  );

  assert!(check_offsets(&[228, 0], &[200, 105], &[76, 105], 0).is_err(), "outside");

  assert!(
    check_offsets(&[2, 0], &[2, 2], &[2, 2], 0).is_err(),
    "just past the last row"
  );

  assert!(check_offsets(&[0], &[2, 2], &[2, 2], 0).is_err(), "of another rank");
}

#[test]
fn chunks_tile_a_dataset_when_every_cell_of_its_grid_has_exactly_one() {
  // 75 cells, so the bitmap spans two words; listed in the tree's order and backwards.
  let (shape, chunk) = ([50, 6, 2], [2, 2, 2]);
  let mut leaves = tiling(&shape, &chunk);

  assert_eq!(leaves.len(), 75);
  assert!(check(&leaves, &shape, &chunk).is_ok());

  leaves.reverse();
  assert!(check(&leaves, &shape, &chunk).is_ok());

  // A dataset that is one chunk, and one whose chunks are larger than it.
  assert!(check(&[leaf(&[0, 0])], &[3, 5], &[3, 5]).is_ok());
  assert!(check(&[leaf(&[0, 0])], &[3, 5], &[8, 8]).is_ok());
}

#[test]
fn a_cell_without_a_chunk_is_a_fill_value_this_reader_does_not_read() {
  let (shape, chunk) = ([50, 6, 2], [2, 2, 2]);

  for missing in [0, 37, 64, 74] {
    let mut leaves = tiling(&shape, &chunk);
    leaves.remove(missing);

    assert!(
      matches!(
        check(&leaves, &shape, &chunk),
        Err(Hdf5Error::Unsupported { offset: 7, .. })
      ),
      "cell {missing} missing"
    );
  }

  assert!(matches!(
    check(&[], &[3, 5], &[3, 5]),
    Err(Hdf5Error::Unsupported { .. })
  ));

  // A forged shape with more cells than a count can hold is refused the same way, before anything is allocated.
  let mut claimed = Vec::new();
  let forged = check_grid(&[], &grid(&[u64::MAX, u64::MAX], &[1, 1]), 0, &mut claimed, 7);

  assert!(matches!(forged, Err(Hdf5Error::Unsupported { .. })));
  assert_eq!(claimed.capacity(), 0);
}

#[test]
fn two_chunks_in_one_cell_are_malformed_even_when_the_count_is_right() {
  let (shape, chunk) = ([50, 6, 2], [2, 2, 2]);

  // One chunk listed twice in place of another: as many chunks as cells, yet a cell is empty.
  for (twice, missing) in [(0, 74), (70, 3), (64, 65), (10, 11)] {
    let mut leaves = tiling(&shape, &chunk);
    leaves[missing] = leaf(&leaves[twice].offsets.clone());

    let result = check(&leaves, &shape, &chunk);

    assert!(
      matches!(&result, Err(Hdf5Error::Malformed { offset: 7, what }) if what.starts_with("two chunks at")),
      "{twice} twice: {result:?}"
    );
  }

  // More chunks than cells: one is always a repeat or lies outside, and the bitmap stays as small as the list.
  let mut leaves = tiling(&shape, &chunk);
  leaves.push(leaf(&[48, 4, 0]));

  let mut claimed = Vec::new();
  let result = check_grid(&leaves, &grid(&shape, &chunk), 0, &mut claimed, 7);

  assert!(matches!(result, Err(Hdf5Error::Malformed { .. })), "{result:?}");
  assert_eq!(claimed.len(), 76_usize.div_ceil(64));

  let mut leaves = tiling(&shape, &chunk);
  leaves.push(leaf(&[50, 0, 0]));

  assert!(matches!(
    check(&leaves, &shape, &chunk),
    Err(Hdf5Error::Malformed { .. })
  ));
}

#[test]
fn a_chunk_off_the_grid_never_stands_in_for_the_one_that_is_missing() {
  let (shape, chunk) = ([6, 6], [2, 3]);
  let mut leaves = tiling(&shape, &chunk);

  assert_eq!(leaves.len(), 6);

  leaves[4] = leaf(&[3, 3]);

  let result = check(&leaves, &shape, &chunk);

  assert!(
    matches!(&result, Err(Hdf5Error::Malformed { what, .. }) if what.contains("off the grid")),
    "{result:?}"
  );
}

#[test]
fn an_edge_chunk_is_clipped_to_the_dataset() {
  // A 3 x 3 dataset of bytes, chunks of 2 x 2: the chunk at (2, 2) holds one real element.
  let mut out = vec![0; 9];
  let chunk = [1, 2, 3, 4];

  place_chunk(&mut out, &chunk, &[3, 3], &[2, 2], &[2, 2], 1);
  assert_eq!(out, [0, 0, 0, 0, 0, 0, 0, 0, 1]);

  place_chunk(&mut out, &chunk, &[3, 3], &[2, 2], &[0, 2], 1);
  assert_eq!(out, [0, 0, 1, 0, 0, 3, 0, 0, 1]);
}

#[test]
fn the_chunks_of_a_tiling_put_every_element_of_a_dataset_of_any_rank_in_its_place() {
  let cases: [(&[u64], &[u64], usize); 6] = [
    (&[7], &[3], 1),
    (&[3, 3], &[2, 2], 1),
    (&[5, 4], &[2, 4], 8),
    (&[4, 3, 5], &[3, 2, 2], 2),
    (&[3, 3, 2], &[2, 2, 2], 4),
    (&[2, 3, 2, 3], &[1, 2, 2, 2], 1),
  ];

  for (shape, chunk, esize) in cases {
    let elements: u64 = shape.iter().product();

    #[expect(clippy::cast_possible_truncation, reason = "modulo 251")]
    let data: Vec<u8> = (0..to_usize(elements) * esize).map(|i| (i % 251) as u8 + 1).collect();

    let mut out = vec![0; data.len()];
    let leaves = tiling(shape, chunk);

    assert!(check(&leaves, shape, chunk).is_ok(), "{shape:?} in {chunk:?}");

    for leaf in &leaves {
      let bytes = cut(&data, shape, chunk, &leaf.offsets, esize);

      place_chunk(&mut out, &bytes, shape, chunk, &leaf.offsets, esize as u64);
    }

    assert_eq!(out, data, "{shape:?} in {chunk:?}, {esize}-byte elements");
  }
}

#[test]
fn the_chunks_of_a_dataset_with_no_elements_are_not_read() {
  // Any open file will do: nothing is read from it.
  let bytes = write_mat73(&[("v", &Value::Empty)], WriteOptions::default()).unwrap_or_else(|e| panic!("{e}"));
  let mut file = Hdf5File::open(Bytes::new(bytes)).unwrap_or_else(|e| panic!("{e}"));

  let dataset = |shape: &[u64]| Dataset {
    space: Space {
      shape: Shape::from_slice(shape),
      null: false,
    },
    dtype: Dtype::Float { size: 8 },
    layout: Layout::Chunked {
      btree: Some(0),
      chunk: Shape::from_slice(&[76, 105]),
      element: 8,
    },
    filters: vec![Filter::Deflate],
    at: 0,
  };

  // A megabyte of chunk far past the end of the file: reading it would fail.
  let leaves = [ChunkEntry {
    bytes: 1 << 20,
    mask: 0,
    offsets: Shape::from_slice(&[0, 0]),
    address: u64::MAX / 2,
  }];

  let chunk = Shape::from_slice(&[76, 105]);
  let empty = dataset(&[0, 105]);

  assert!(file.read_chunked(&empty, &leaves, &chunk, 8, &mut []).is_ok());

  // With elements to read, the same chunk is looked at, and refused.
  let mut out = vec![0; 76 * 105 * 8];

  assert!(matches!(
    file.read_chunked(&dataset(&[76, 105]), &leaves, &chunk, 8, &mut out),
    Err(Hdf5Error::Malformed { .. })
  ));

  // The chunk shape is checked even when there is nothing to read: another rank, a zero, or no dimension at all.
  for (shape, chunk) in [(&[0, 105][..], &[76][..]), (&[0, 105], &[0, 105]), (&[], &[])] {
    let refused = file.read_chunked(&dataset(shape), &leaves, &Shape::from_slice(chunk), 8, &mut []);

    assert!(
      matches!(refused, Err(Hdf5Error::Malformed { .. })),
      "{shape:?} in {chunk:?}"
    );
  }
}
