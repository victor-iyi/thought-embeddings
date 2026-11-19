//! The workspace's one counter-based draw: every value is a pure function of (seed, stream, index), so work split
//! over any number of threads, machines or restarts draws the same numbers, and there is no state to save.

/// `SplitMix64`'s increment, the odd constant nearest 2^64 over the golden ratio.
const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// A second odd constant, so a stream number and an index never cancel each other.
const STREAM_GAMMA: u64 = 0xd1b5_4a32_d192_ed03;

/// `SplitMix64`'s finaliser: a bijection on u64 whose output bits each depend on every input bit.
const fn mix(mut z: u64) -> u64 {
  z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
  z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);

  z ^ (z >> 31)
}

/// Draw number `index` of stream `stream` under `seed`: `SplitMix64` of the three.
///
/// A piece of work that reads its own stream draws the same values whichever thread computes it, and in whatever
/// order.
///
/// # Examples
///
/// ```
/// use the_store::counter::draw;
///
/// assert_eq!(draw(0, 3, 7), draw(0, 3, 7));
/// assert_ne!(draw(0, 3, 7), draw(0, 4, 7));
/// assert_ne!(draw(1, 3, 7), draw(0, 3, 7));
/// ```
#[must_use]
pub const fn draw(seed: u64, stream: u64, index: u64) -> u64 {
  draw_keyed(stream_key(seed, stream), index)
}

/// The part of [`draw`] that depends only on the seed and the stream, so a stream computes it once.
///
/// # Examples
///
/// ```
/// use the_store::counter::{draw, draw_keyed, stream_key};
///
/// let key = stream_key(42, 3);
/// assert_eq!(draw_keyed(key, 9), draw(42, 3, 9));
/// ```
#[must_use]
pub const fn stream_key(seed: u64, stream: u64) -> u64 {
  mix(mix(seed.wrapping_add(GOLDEN_GAMMA)) ^ stream.wrapping_mul(STREAM_GAMMA))
}

/// Draw number `index` of the stream whose [`stream_key`] is `key`.
#[must_use]
pub const fn draw_keyed(key: u64, index: u64) -> u64 {
  mix(key.wrapping_add(index.wrapping_mul(GOLDEN_GAMMA)))
}

#[cfg(test)]
mod tests {
  use super::*;

  // Taken from the function as it stood in the-verdict before it moved here: a change to any constant or step of the
  // draw breaks a row, and every seeded result published under the old bytes with it.
  /// `(seed, stream, index, draw)`, the bytes the draw must keep.
  const TABLE: [(u64, u64, u64, u64); 16] = [
    (0x0, 0x0, 0x0, 0x33fe_8bd4_f9c5_7863),
    (0x0, 0x0, 0x1, 0x568a_9b0b_1a2c_05ec),
    (0x0, 0x1, 0x0, 0xf536_73d6_46f5_b4fb),
    (0x1, 0x0, 0x0, 0x0a38_5ef2_4fa6_a992),
    (0x2a, 0x0, 0x0, 0x6b9a_f544_17d0_bf75),
    (0x2a, 0x0, 0x1, 0xc5a5_7e81_72f0_a9d2),
    (0x2a, 0x1, 0x0, 0x74dc_7851_ea78_d0fd),
    (0x2a, 0x7, 0x3e8, 0x39c9_ac05_5eb1_2e6e),
    (u64::MAX, 0x0, 0x0, 0x179f_01f0_d2fb_a97a),
    (0x0, u64::MAX, 0x0, 0x650e_b070_66aa_0df6),
    (0x0, 0x0, u64::MAX, 0xff84_39ca_3650_5205),
    (u64::MAX, u64::MAX, u64::MAX, 0xd247_cd78_b49d_fa5b),
    (0x9e37_79b9_7f4a_7c15, 0x3, 0x5, 0x03d6_cf9b_77c1_0ed0),
    (0x3039, 0x2, 0x1_0000_0000, 0x5b5a_19b1_3e32_676c),
    (0x7, 0x3, 0x5_0000_0009, 0x90a7_9c98_a40f_61b9),
    (0x7ea, 0x1, 0x075b_cd15, 0x272d_0d24_1200_5f0d),
  ];

  #[test]
  fn the_draw_keeps_the_bytes_of_its_committed_table() {
    for (seed, stream, index, want) in TABLE {
      assert_eq!(
        draw(seed, stream, index),
        want,
        "draw({seed:#x}, {stream:#x}, {index:#x})"
      );
      assert_eq!(draw_keyed(stream_key(seed, stream), index), want);
    }
  }
}
