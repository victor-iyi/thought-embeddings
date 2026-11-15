//! numpy's `default_rng(seed)` (`SeedSequence` feeding `PCG64`), its `Generator.integers` and the reference's
//! percentile bootstrap, ported so parity reproduces the reference's intervals bit for bit.
//!
//! Parity only: one sequential stream cannot be split over threads, so real metrics use the counter-based
//! [`draw`](super::draw).

use super::{as_f64, quantile};

/// PCG64's 128-bit LCG multiplier.
const MULTIPLIER: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;

/// `SeedSequence`'s first hash constant, which seeds the entropy pool.
const INIT_A: u32 = 0x43b0_d7e5;

/// The multiplier that advances [`INIT_A`].
const MULT_A: u32 = 0x931e_8875;

/// `SeedSequence`'s second hash constant, which draws words from the pool.
const INIT_B: u32 = 0x8b51_f9dd;

/// The multiplier that advances [`INIT_B`].
const MULT_B: u32 = 0x58f3_8ded;

/// The left multiplier of the pool's mixing function.
const MIX_MULT_L: u32 = 0xca01_f9dd;

/// The right multiplier of the pool's mixing function.
const MIX_MULT_R: u32 = 0x4973_f715;

/// Half the bits of a pool word: the xor-shift of every hash.
const XSHIFT: u32 = 16;

/// `SeedSequence`'s default pool size, in 32-bit words.
const POOL_SIZE: usize = 4;

/// The elements numpy's buffered reduction hands its pairwise sum at once.
const REDUCE_BUFFER: usize = 8192;

/// The block below which numpy's pairwise sum adds in a plain loop, and its unroll factor.
const PAIRWISE_UNROLL: usize = 8;

/// The block numpy's pairwise sum adds with eight accumulators before splitting in two.
const PAIRWISE_BLOCK: usize = 128;

/// numpy's `np.random.default_rng(seed)` for a non-negative integer seed: `PCG64` (XSL-RR output) seeded through
/// `SeedSequence`, with the bit generator's buffered 32-bit draws.
///
/// # Examples
///
/// ```
/// use the_verdict::NumpyRng;
///
/// // `np.random.default_rng(0).integers(0, 240, size=6)`
/// let mut rng = NumpyRng::new(0);
/// let draws: Vec<u64> = (0..6).map(|_| rng.integer(240)).collect();
///
/// assert_eq!(draws, vec![204, 152, 122, 64, 73, 9]);
/// ```
#[derive(Clone, Debug)]
pub struct NumpyRng {
  /// The LCG state.
  state: u128,
  /// The LCG increment (odd).
  increment: u128,
  /// The high half of the last 64-bit draw, served by the next 32-bit draw.
  buffered: Option<u32>,
}

impl NumpyRng {
  /// The generator `np.random.default_rng(seed)` returns.
  #[must_use]
  pub fn new(seed: u64) -> Self {
    let words = generate_state(&seed_pool(seed));
    let word = |index: usize| u64::from(words[2 * index]) | (u64::from(words[2 * index + 1]) << 32);
    let initial = (u128::from(word(0)) << 64) | u128::from(word(1));
    let sequence = (u128::from(word(2)) << 64) | u128::from(word(3));

    let mut rng = Self {
      state: 0,
      increment: (sequence << 1) | 1,
      buffered: None,
    };

    rng.step();
    rng.state = rng.state.wrapping_add(initial);
    rng.step();

    rng
  }

  /// The LCG state and increment, as `bit_generator.state` prints them.
  #[must_use]
  pub const fn state(&self) -> (u128, u128) {
    (self.state, self.increment)
  }

  /// Advances the LCG one step.
  const fn step(&mut self) {
    self.state = self.state.wrapping_mul(MULTIPLIER).wrapping_add(self.increment);
  }

  /// The next 64-bit draw (`random_raw`).
  pub const fn next_u64(&mut self) -> u64 {
    self.step();

    #[expect(
      clippy::cast_possible_truncation,
      reason = "XSL-RR folds the two halves of the state"
    )]
    let folded = ((self.state >> 64) as u64) ^ (self.state as u64);
    let rotation = (self.state >> 122) as u32;

    folded.rotate_right(rotation)
  }

  /// The next 32-bit draw: the low half of a fresh 64-bit draw, then its high half.
  pub const fn next_u32(&mut self) -> u32 {
    if let Some(high) = self.buffered.take() {
      return high;
    }

    let next = self.next_u64();
    self.buffered = Some((next >> 32) as u32);

    #[expect(clippy::cast_possible_truncation, reason = "the low half, by design")]
    let low = next as u32;

    low
  }

  /// One value of `Generator.integers(0, bound)` (int64, `endpoint=False`): Lemire's bounded generation as numpy
  /// writes it, on 32-bit draws when the range fits in 32 bits; 0 when `bound` is 0 or 1.
  pub fn integer(&mut self, bound: u64) -> u64 {
    let range = bound.saturating_sub(1);

    if range == 0 {
      return 0;
    }

    if range == u64::from(u32::MAX) {
      return u64::from(self.next_u32());
    }

    if let Ok(range) = u32::try_from(range) {
      return u64::from(self.lemire_u32(range));
    }

    if range == u64::MAX {
      return self.next_u64();
    }

    self.lemire_u64(range)
  }

  /// A uniform index in `0..bound`, as [`NumpyRng::integer`] draws it.
  pub fn index(&mut self, bound: usize) -> usize {
    let value = self.integer(bound as u64);

    // `value < bound`, which is a usize.
    usize::try_from(value).unwrap_or(0)
  }

  /// numpy's `buffered_bounded_lemire_uint32`: a value in `0..=range`, `range` below `u32::MAX`.
  fn lemire_u32(&mut self, range: u32) -> u32 {
    let excluded = range + 1;
    let mut product = u64::from(self.next_u32()) * u64::from(excluded);

    #[expect(clippy::cast_possible_truncation, reason = "the low half of the product, by design")]
    let mut leftover = product as u32;

    if leftover < excluded {
      let threshold = (u32::MAX - range) % excluded;

      while leftover < threshold {
        product = u64::from(self.next_u32()) * u64::from(excluded);

        #[expect(clippy::cast_possible_truncation, reason = "the low half of the product, by design")]
        let low = product as u32;
        leftover = low;
      }
    }

    (product >> 32) as u32
  }

  /// numpy's `bounded_lemire_uint64`: a value in `0..=range`, `range` below `u64::MAX`.
  fn lemire_u64(&mut self, range: u64) -> u64 {
    let excluded = range + 1;
    let mut product = u128::from(self.next_u64()) * u128::from(excluded);

    #[expect(clippy::cast_possible_truncation, reason = "the low half of the product, by design")]
    let mut leftover = product as u64;

    if leftover < excluded {
      let threshold = (u64::MAX - range) % excluded;

      while leftover < threshold {
        product = u128::from(self.next_u64()) * u128::from(excluded);

        #[expect(clippy::cast_possible_truncation, reason = "the low half of the product, by design")]
        let low = product as u64;
        leftover = low;
      }
    }

    (product >> 64) as u64
  }
}

/// `SeedSequence`'s hash of one word, advancing the hash constant.
const fn hashmix(value: u32, constant: &mut u32) -> u32 {
  let mut value = value ^ *constant;
  *constant = constant.wrapping_mul(MULT_A);
  value = value.wrapping_mul(*constant);

  value ^ (value >> XSHIFT)
}

/// `SeedSequence`'s mix of two pool words.
const fn mix(x: u32, y: u32) -> u32 {
  let result = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));

  result ^ (result >> XSHIFT)
}

/// The entropy pool `SeedSequence(seed)` builds: the seed's 32-bit words, least significant first, hashed and mixed.
fn seed_pool(seed: u64) -> [u32; POOL_SIZE] {
  #[expect(clippy::cast_possible_truncation, reason = "the seed's 32-bit words, by design")]
  let entropy: Vec<u32> = if seed >> 32 == 0 {
    vec![seed as u32]
  } else {
    vec![seed as u32, (seed >> 32) as u32]
  };

  let mut constant = INIT_A;
  let mut pool = [0; POOL_SIZE];

  for (index, slot) in pool.iter_mut().enumerate() {
    *slot = hashmix(entropy.get(index).copied().unwrap_or(0), &mut constant);
  }

  for source in 0..POOL_SIZE {
    for target in 0..POOL_SIZE {
      if source != target {
        pool[target] = mix(pool[target], hashmix(pool[source], &mut constant));
      }
    }
  }

  pool
}

/// `generate_state(4, np.uint64)` as eight 32-bit words, each 64-bit word's low half first.
fn generate_state(pool: &[u32; POOL_SIZE]) -> [u32; 8] {
  let mut constant = INIT_B;
  let mut words = [0; 8];

  for (index, word) in words.iter_mut().enumerate() {
    let mut value = pool[index % POOL_SIZE] ^ constant;
    constant = constant.wrapping_mul(MULT_B);
    value = value.wrapping_mul(constant);
    *word = value ^ (value >> XSHIFT);
  }

  words
}

/// numpy's pairwise sum of one contiguous block: a plain loop below eight values, eight accumulators up to 128,
/// halves (cut at a multiple of eight) above.
fn pairwise_block(values: &[f64]) -> f64 {
  let n = values.len();

  if n < PAIRWISE_UNROLL {
    return values.iter().fold(0.0, |sum, value| sum + value);
  }

  if n <= PAIRWISE_BLOCK {
    let mut lanes = [0.0; PAIRWISE_UNROLL];
    lanes.copy_from_slice(&values[..PAIRWISE_UNROLL]);

    let whole = n - n % PAIRWISE_UNROLL;

    for chunk in values[PAIRWISE_UNROLL..whole].as_chunks::<PAIRWISE_UNROLL>().0 {
      for (lane, value) in lanes.iter_mut().zip(chunk) {
        *lane += value;
      }
    }

    let mut sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));

    for value in &values[whole..] {
      sum += value;
    }

    return sum;
  }

  let mut half = n / 2;
  half -= half % PAIRWISE_UNROLL;

  pairwise_block(&values[..half]) + pairwise_block(&values[half..])
}

/// numpy's `np.add.reduce` of a contiguous row: from 0, the pairwise sum of each buffer-sized block in turn.
#[must_use]
pub(crate) fn numpy_sum(values: &[f64]) -> f64 {
  values
    .chunks(REDUCE_BUFFER)
    .fold(0.0, |sum, block| sum + pairwise_block(block))
}

/// The reference's percentile bootstrap, `(mean, low, high)`, reproduced bit for bit: `default_rng(seed)`, an
/// `integers(0, n, size=(resamples, n))` draw consumed row by row, each row's mean as numpy sums it, and the
/// `alpha / 2` and `1 - alpha / 2` quantiles by linear interpolation. NaN throughout for no values.
///
/// Parity only: it runs on one thread, since the generator is one sequential stream.
///
/// # Examples
///
/// ```
/// use the_verdict::numpy_bootstrap_ci;
///
/// let (mean, low, high) = numpy_bootstrap_ci(&[0.25; 10], 2000, 0.05, 0);
///
/// assert_eq!((mean, low, high), (0.25, 0.25, 0.25));
/// ```
#[must_use]
pub fn numpy_bootstrap_ci(values: &[f64], resamples: usize, alpha: f64, seed: u64) -> (f64, f64, f64) {
  if values.is_empty() {
    return (f64::NAN, f64::NAN, f64::NAN);
  }

  let n = values.len();
  let mut rng = NumpyRng::new(seed);
  let mut resample = vec![0.0; n];
  let mut means = Vec::with_capacity(resamples);

  // Sequential on purpose: each row continues the one stream where the row before stopped.
  for _ in 0..resamples {
    for slot in &mut resample {
      *slot = values[rng.index(n)];
    }

    means.push(numpy_sum(&resample) / as_f64(n));
  }

  means.sort_unstable_by(f64::total_cmp);

  (
    numpy_sum(values) / as_f64(n),
    quantile(&means, alpha / 2.0),
    quantile(&means, 1.0 - alpha / 2.0),
  )
}
