//! A payload read in pieces ends in a buffer of exactly its length, and a forged length runs out of input first.

use std::io::Cursor;

use super::values::room;
use super::*;

/// A stream over `bytes` as an uncompressed element's data in native byte order.
fn stream(bytes: Vec<u8>) -> Stream<Cursor<Vec<u8>>> {
  Stream::new(Cursor::new(bytes), ByteOrder::NATIVE, 0, false)
}

#[test]
fn a_payload_read_in_pieces_ends_in_a_buffer_of_exactly_its_length() {
  // Every length from none to several doublings of the buffer, in pieces that do and do not divide it.
  for n in 0..=70_usize {
    for piece in [1, 3, 8, 100] {
      let bytes: Vec<u8> = (0..n).map(|i| u8::try_from(i).unwrap_or(0)).collect();
      let mut stream = stream(bytes.clone());

      let values: Vec<u8> = stream
        .read_in_pieces(n, piece)
        .unwrap_or_else(|error| panic!("{n} values in pieces of {piece}: {error}"));

      assert_eq!(values, bytes, "{n} values in pieces of {piece}");
      assert_eq!(values.capacity(), n, "{n} values in pieces of {piece}");
      assert_eq!(stream.pos(), n as u64);
    }
  }
}

#[test]
fn wider_values_read_in_pieces_keep_their_bytes() {
  let values: Vec<u32> = (0..37).map(|i| i * 0x0101_0101).collect();
  let mut stream = stream(bytemuck::cast_slice(&values).to_vec());

  let read: Vec<u32> = stream
    .read_in_pieces(values.len(), 5)
    .unwrap_or_else(|error| panic!("37 values in pieces of 5: {error}"));

  assert_eq!(read, values);
  assert_eq!(read.capacity(), values.len());
}

#[test]
fn a_forged_length_runs_out_of_input_long_before_it_runs_out_of_memory() {
  // Ten bytes of input behind a length no machine has the memory for: the buffer grows only as bytes arrive, so the
  // read ends at the input's end.
  let mut stream = stream(vec![0; 10]);
  let error = stream.read_in_pieces::<u8>(usize::MAX / 2, 4).err();

  assert!(matches!(error, Some(MatError::Truncated { .. })), "{error:?}");
  assert_eq!(stream.pos(), 8, "two whole pieces arrived");
}

#[test]
fn room_doubles_when_it_runs_out_and_never_passes_the_length() {
  // A 23-value payload read 2 values at a time: room for 2, 4, 8, 16, then for the length itself.
  let (n, piece) = (23, 2);
  let (mut len, mut capacity) = (0, 0);
  let mut capacities = Vec::new();

  while len < n {
    if len == capacity {
      capacity += room(len, piece, n);
      capacities.push(capacity);
    }

    assert!(
      capacity <= (2 * len).max(piece),
      "room for {capacity} with {len} values read"
    );

    len += piece.min(n - len);
  }

  assert_eq!(capacities, [2, 4, 8, 16, 23]);

  // A buffer one value short of a length gets room for that value, not for as many again.
  assert_eq!(room(64, 8, 65), 1);
  // An empty buffer starts with one piece, or with the whole length when that is shorter.
  assert_eq!((room(0, 8, 100), room(0, 8, 5)), (8, 5));
}
