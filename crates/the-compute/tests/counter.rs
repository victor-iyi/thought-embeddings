//! `counter::draw` is the store's function and `lowbias32` equals a committed table.

use the_compute::counter::{self, lowbias32, stream};

// Worked from the definition (two multiply-xorshift rounds, constants 0x7feb352d and 0x846ca68b) by an independent
// Python implementation, not by this crate: a change to any constant or shift breaks a row, and with it every
// dropout mask a checkpoint expects.
/// `(x, lowbias32(x))`, the bytes the mix must keep.
const LOWBIAS32: [(u32, u32); 16] = [
  (0x0000_0000, 0x0000_0000),
  (0x0000_0001, 0x6889_90c0),
  (0x0000_0002, 0xd113_2181),
  (0x0000_0003, 0x53f1_e9dd),
  (0x0000_00ff, 0xb344_3e84),
  (0x0000_0100, 0xc983_f70d),
  (0x0000_ffff, 0x33ca_d8ba),
  (0x0001_0000, 0xdcaf_ae10),
  (0x1234_5678, 0xf5e7_1c96),
  (0x9e37_79b9, 0x01fc_e552),
  (0x7fff_ffff, 0x8d29_ffb8),
  (0x8000_0000, 0xcc4b_4124),
  (0xdead_beef, 0xe628_c683),
  (0xcafe_babe, 0x8e52_963d),
  (0xffff_fffe, 0x97a1_065a),
  (0xffff_ffff, 0x6768_824a),
];

/// Sixteen `(seed, stream, index)` inputs spread over the edges and the middle of each argument's range.
const DRAW_INPUTS: [(u64, u64, u64); 16] = [
  (0, 0, 0),
  (0, 0, 1),
  (0, 1, 0),
  (1, 0, 0),
  (42, stream::INIT, 0),
  (42, stream::SAMPLER, 7),
  (42, stream::DROPOUT, 1 << 32),
  (u64::MAX, 0, 0),
  (0, u64::MAX, 0),
  (0, 0, u64::MAX),
  (u64::MAX, u64::MAX, u64::MAX),
  (0x9e37_79b9_7f4a_7c15, 3, 5),
  (12_345, 2, 0x1_0000_0000),
  (7, 3, 0x5_0000_0009),
  (2026, 1, 123_456_789),
  (1 << 63, 1 << 62, 1 << 61),
];

#[test]
fn the_draw_is_the_stores_function() {
  for (seed, stream, index) in DRAW_INPUTS {
    assert_eq!(
      counter::draw(seed, stream, index),
      the_store::counter::draw(seed, stream, index),
      "draw({seed:#x}, {stream:#x}, {index:#x})"
    );
  }
}

#[test]
fn lowbias32_keeps_the_bytes_of_its_committed_table() {
  for (x, want) in LOWBIAS32 {
    assert_eq!(lowbias32(x), want, "lowbias32({x:#010x})");
  }
}

#[test]
fn the_streams_are_distinct() {
  let streams = [stream::INIT, stream::SAMPLER, stream::DROPOUT, stream::DROPOUT_SITE];

  for (i, a) in streams.iter().enumerate() {
    for b in &streams[i + 1..] {
      assert_ne!(a, b, "two uses must never share a stream");
    }
  }
}
