//! A counter-based RNG: every draw is a pure function of (seed, stream, index), so work split over any number of
//! threads draws the same numbers.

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

/// Draw number `index` of stream `stream` under `seed`.
///
/// Resample `b` of a bootstrap or permutation `b` of a test reads stream `b`, so its draws do not depend on which
/// thread computes it or in what order.
///
/// # Examples
///
/// ```
/// use the_verdict::draw;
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
const fn stream_key(seed: u64, stream: u64) -> u64 {
  mix(mix(seed.wrapping_add(GOLDEN_GAMMA)) ^ stream.wrapping_mul(STREAM_GAMMA))
}

/// Draw number `index` of the stream whose [`stream_key`] is `key`.
const fn draw_keyed(key: u64, index: u64) -> u64 {
  mix(key.wrapping_add(index.wrapping_mul(GOLDEN_GAMMA)))
}

/// A non-zero bound with its rejection threshold computed once, for loops that draw many values below it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bound {
  /// The exclusive upper bound, never 0.
  bound: u64,
  /// `2^64 mod bound`: low halves below it are redrawn.
  threshold: u64,
}

impl Bound {
  /// The bound `bound`, or `None` for 0.
  pub(crate) const fn new(bound: u64) -> Option<Self> {
    if bound == 0 {
      return None;
    }

    Some(Self {
      bound,
      threshold: bound.wrapping_neg() % bound,
    })
  }
}

/// The draws of one stream in order, with bounded integers and unit floats on top.
///
/// # Examples
///
/// ```
/// use the_verdict::Stream;
///
/// let mut stream = Stream::new(42, 0);
/// let roll = stream.below(6);
///
/// assert!(roll < 6);
/// assert!((0.0..1.0).contains(&stream.unit()));
/// ```
#[derive(Clone, Debug)]
pub struct Stream {
  /// The seed and stream number folded into one key, so a draw is a single mix of the key and the index.
  key: u64,
  /// The index of the next draw.
  next: u64,
}

impl Stream {
  /// Stream `stream` under `seed`, at its first draw.
  #[must_use]
  pub const fn new(seed: u64, stream: u64) -> Self {
    Self {
      key: stream_key(seed, stream),
      next: 0,
    }
  }

  /// The next raw 64-bit draw.
  pub const fn next_u64(&mut self) -> u64 {
    let value = draw_keyed(self.key, self.next);
    self.next = self.next.wrapping_add(1);

    value
  }

  /// A uniform integer in `0..bound` by Lemire's multiply-and-reject, with no modulo bias; 0 when `bound` is 0.
  pub fn below(&mut self, bound: u64) -> u64 {
    if bound == 0 {
      return 0;
    }

    // The low half of the product is uniform except for the first `2^64 mod bound` values, which are redrawn.
    let threshold = bound.wrapping_neg() % bound;

    loop {
      let product = u128::from(self.next_u64()) * u128::from(bound);

      #[expect(
        clippy::cast_possible_truncation,
        reason = "the low 64 bits of the product, by design"
      )]
      let low = product as u64;

      if low >= threshold {
        return (product >> 64) as u64;
      }
    }
  }

  /// A uniform integer below a [`Bound`], the same draws as [`Stream::below`] without its per-call division.
  pub(crate) fn below_bound(&mut self, bound: Bound) -> u64 {
    loop {
      let product = u128::from(self.next_u64()) * u128::from(bound.bound);

      #[expect(
        clippy::cast_possible_truncation,
        reason = "the low 64 bits of the product, by design"
      )]
      let low = product as u64;

      if low >= bound.threshold {
        return (product >> 64) as u64;
      }
    }
  }

  /// A uniform index in `0..bound`.
  pub fn index(&mut self, bound: usize) -> usize {
    let value = self.below(bound as u64);

    // `value < bound`, which is a usize.
    usize::try_from(value).unwrap_or(0)
  }

  /// A uniform float in `[0, 1)` with 53 random bits.
  pub fn unit(&mut self) -> f64 {
    #[expect(clippy::cast_precision_loss, reason = "53 bits convert exactly")]
    let bits = (self.next_u64() >> 11) as f64;

    bits * (1.0 / 9_007_199_254_740_992.0)
  }

  /// One fair coin.
  pub fn coin(&mut self) -> bool {
    self.next_u64() >> 63 == 1
  }
}
