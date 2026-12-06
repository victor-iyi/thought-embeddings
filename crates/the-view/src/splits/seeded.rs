//! The seeded choices a protocol makes: a splitmix64 stream, its shuffle, a seeded share of a subject's stimuli, and
//! the bucket a content id hashes into.

/// A seeded stream of 64-bit values (splitmix64): tiny, deterministic across platforms, and enough for shuffles.
#[derive(Debug, Clone)]
pub(super) struct Seeded(pub(super) u64);

impl Seeded {
  /// A stream for the split's `seed`, mixed with `salt` (a subject, a purpose) so each fold and purpose draws its own.
  pub(super) fn new(seed: u64, salt: &str) -> Self {
    // FNV-1a of the salt: stable everywhere, and no hashing crate in this crate's closure.
    let salted = salt.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
      (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });

    Self(seed ^ salted)
  }

  /// The next value.
  pub(super) fn next(&mut self) -> u64 {
    self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);

    let mut z = self.0;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);

    z ^ (z >> 31)
  }

  /// `items` shuffled (Fisher-Yates).
  pub(super) fn shuffled<T>(&mut self, mut items: Vec<T>) -> Vec<T> {
    for i in (1..items.len()).rev() {
      let j = usize::try_from(self.next() % (i as u64 + 1)).unwrap_or(0);
      items.swap(i, j);
    }

    items
  }
}

/// `percent` of `stimuli`, chosen with the stream of `seed` salted by `salt`, sorted.
///
/// At least one is chosen and at most all but one; a single stimulus is chosen whole.
///
/// # Arguments
///
/// * `stimuli` - the subject's distinct stimuli, sorted.
pub(super) fn share(stimuli: &[u32], percent: u8, seed: u64, salt: &str) -> Vec<u32> {
  let total = stimuli.len();

  let wanted = (total * usize::from(percent))
    .div_ceil(100)
    .clamp(1, total.saturating_sub(1).max(1));

  let mut chosen: Vec<u32> = Seeded::new(seed, salt)
    .shuffled(stimuli.to_vec())
    .into_iter()
    .take(wanted)
    .collect();

  chosen.sort_unstable();

  chosen
}

/// Buckets a content id hashes into: a share is a whole number of hundredths of a percent.
pub(super) const BUCKETS: u64 = 10_000;

/// The bucket (`0..BUCKETS`) the content id `id` hashes into under `seed`: the same for every subject and dataset
/// that holds the id, and independent of which other stimuli exist.
pub(super) fn bucket(seed: u64, id: u64) -> u64 {
  let Seeded(salted) = Seeded::new(seed, "hold_out_stimuli");

  Seeded(salted ^ id).next() % BUCKETS
}
