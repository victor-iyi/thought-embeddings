//! A counter-based RNG: every draw is a pure function of (seed, stream, index), so work split over any number of
//! threads draws the same numbers. The draw itself is the store's; [`Stream`] reads it in order.

// The draw lives in the store so every crate that resamples, shuffles or samples draws the same numbers from the same
// (seed, stream, index); this crate's bootstraps and permutation tests read it from there.
pub use the_store::counter::draw;
use the_store::counter::{draw_keyed, stream_key};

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

/// At most `keep` of `items`, drawn without replacement from stream 0 of `seed` by a partial Fisher-Yates and sorted;
/// `items` sorted whole when there are no more than `keep`.
///
/// The same `items`, `keep` and `seed` give the same draw on every machine, so a bounded sample is reproducible.
///
/// # Examples
///
/// ```
/// use the_verdict::draw_sorted;
///
/// let kept = draw_sorted((0..100).collect(), 10, 7);
///
/// assert_eq!(kept.len(), 10);
/// assert!(kept.is_sorted(), "{kept:?}");
/// assert_eq!(kept, draw_sorted((0..100).collect(), 10, 7), "the same seed draws the same rows");
/// assert_eq!(draw_sorted(vec![3, 1, 2], 10, 7), [1, 2, 3], "too few to draw: all of them, sorted");
/// ```
#[must_use]
pub fn draw_sorted<T: Ord>(mut items: Vec<T>, keep: usize, seed: u64) -> Vec<T> {
  if items.len() > keep {
    let mut stream = Stream::new(seed, 0);

    for at in 0..keep {
      let pick = at + stream.index(items.len() - at);
      items.swap(at, pick);
    }

    items.truncate(keep);
  }

  items.sort_unstable();

  items
}
