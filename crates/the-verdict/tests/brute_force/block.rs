//! Where the first positive of a tied block lands, in three independent forms: every ordering enumerated, exact
//! binomial ratios in `u128`, and survival products; plus the tie rule that decides which candidates form the block,
//! the block of a 0-or-1 floor and the piece signatures a floor matches on.
//!
//! The file needs nothing but `std`, so the floors' unit tests include it as well.

/// Score difference at or below which a candidate ties with the best positive, as the kernel documents it.
pub const TOLERANCE: f64 = 1e-6;

/// The block size up to which every `C(t, k)` fits a `u128` whatever `k` is.
pub const EXACT_MAX: usize = 60;

/// What a ranked query expects: the first positive's rank, its reciprocal, and one hit probability per cut-off.
#[derive(Clone, Debug, PartialEq)]
pub struct Expected {
  /// The expected rank of the first positive.
  pub rank: f64,
  /// The expected reciprocal of that rank.
  pub reciprocal: f64,
  /// For each cut-off, the probability that the first positive is within it.
  pub hits: Vec<f64>,
}

/// One query's block: candidates strictly ahead of the best positive, the block tied with it, and its positives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
  /// Candidates ranked above the whole block.
  pub ahead: usize,
  /// Candidates in the block, the best positive included.
  pub tied: usize,
  /// Positives in the block.
  pub positives: usize,
}

/// An exact count as a float; counts here stay far below 2^53 except the binomials, whose ratio is what matters.
#[expect(clippy::cast_precision_loss, reason = "the nearest float of an exact count")]
pub fn real(count: u128) -> f64 {
  count as f64
}

/// A small count as a float, exactly.
pub fn real_usize(count: usize) -> f64 {
  real(count as u128)
}

/// `C(n, k)` in `u128`, `None` when it does not fit.
pub fn binomial(n: usize, k: usize) -> Option<u128> {
  if k > n {
    return Some(0);
  }

  let k = k.min(n - k);
  let mut value: u128 = 1;

  // After step `i` the value is `C(n - k + i + 1, i + 1)`, an integer, so the division is exact.
  for i in 0..k {
    value = value.checked_mul((n - k + i + 1) as u128)? / (i as u128 + 1);
  }

  Some(value)
}

/// The block of one query by the rule the kernel documents: NaN is negative infinity, `best` is the best positive's
/// score, a candidate ties when `|s - best| <= TOLERANCE` (on either side) or, when `best` is not finite, when its bits
/// equal `best`'s, and it is ahead when `s > best + TOLERANCE`. `None` without a positive.
pub fn block_of(scores: &[f64], positives: &[bool]) -> Option<Block> {
  let score = |s: f64| if s.is_nan() { f64::NEG_INFINITY } else { s };
  let mut best: Option<f64> = None;

  for (&s, &positive) in scores.iter().zip(positives) {
    if positive {
      let s = score(s);
      best = Some(best.map_or(s, |b| if s > b { s } else { b }));
    }
  }

  let best = best?;
  let mut block = Block {
    ahead: 0,
    tied: 0,
    positives: 0,
  };

  for (&s, &positive) in scores.iter().zip(positives) {
    let s = score(s);
    let tied = if best.is_finite() {
      (s - best).abs() <= TOLERANCE
    } else {
      s.to_bits() == best.to_bits()
    };

    if s > best + TOLERANCE {
      block.ahead += 1;
    } else if tied {
      block.tied += 1;
      block.positives += usize::from(positive);
    }
  }

  Some(block)
}

/// The expectation over every ordering of the block, enumerated: `t!` orderings of `t` distinct items, `k` of them
/// positive, each counted at the position of its first positive.
///
/// # Panics
///
/// When the block is empty, has no positive, or is larger than 9 (9! orderings).
pub fn by_enumeration(block: Block, ks: &[u32]) -> Expected {
  let Block { ahead, tied, positives } = block;
  assert!(
    tied >= 1 && positives >= 1 && positives <= tied && tied <= 9,
    "{block:?}"
  );

  // `firsts[j - 1]`: orderings whose first positive sits at block position `j`.
  let mut firsts = vec![0_u128; tied];
  let mut order: Vec<usize> = (0..tied).collect();
  let mut total: u128 = 0;

  permute(&mut order, tied, &mut |ordering| {
    let first = ordering.iter().position(|&item| item < positives).unwrap_or(tied);
    firsts[first] += 1;
    total += 1;
  });

  expectation(ahead, &firsts, total, ks)
}

/// Calls `visit` on every permutation of `items[..size]` (Heap's algorithm).
fn permute(items: &mut [usize], size: usize, visit: &mut impl FnMut(&[usize])) {
  if size <= 1 {
    visit(items);

    return;
  }

  permute(items, size - 1, visit);

  for i in 0..size - 1 {
    if size.is_multiple_of(2) {
      items.swap(i, size - 1);
    } else {
      items.swap(0, size - 1);
    }

    permute(items, size - 1, visit);
  }
}

/// The expectation from exact binomial ratios: the first positive sits at block position `j` with probability
/// `C(t - j, k - 1) / C(t, k)`. `None` when a coefficient or a weighted sum does not fit a `u128`.
pub fn by_binomials(block: Block, ks: &[u32]) -> Option<Expected> {
  let Block { ahead, tied, positives } = block;

  if positives == 0 || positives > tied {
    return None;
  }

  let total = binomial(tied, positives)?;
  let mut firsts = Vec::with_capacity(tied);

  for j in 1..=tied {
    firsts.push(binomial(tied - j, positives - 1)?);
  }

  // The weighted sum of the rank must fit too.
  let mut weighted: u128 = 0;

  for (j, &count) in (1_u128..).zip(&firsts) {
    weighted = weighted.checked_add(count.checked_mul(j)?)?;
  }

  let mut expected = expectation(ahead, &firsts, total, ks);
  expected.rank = real_usize(ahead) + real(weighted) / real(total);

  Some(expected)
}

/// Rank, reciprocal and hits from the count of orderings whose first positive sits at each block position.
fn expectation(ahead: usize, firsts: &[u128], total: u128, ks: &[u32]) -> Expected {
  let mut rank = 0_u128;
  let mut reciprocal = 0.0;
  let mut hits = vec![0_u128; ks.len()];

  for (j, &count) in (1..).zip(firsts) {
    let position = ahead + j;
    rank += count * j as u128;
    reciprocal += real(count) / real_usize(position);

    for (hit, &cut) in hits.iter_mut().zip(ks) {
      if position <= cut as usize {
        *hit += count;
      }
    }
  }

  Expected {
    rank: real_usize(ahead) + real(rank) / real(total),
    reciprocal: reciprocal / real(total),
    hits: hits.into_iter().map(|hit| real(hit) / real(total)).collect(),
  }
}

/// `S(j)`, the probability that the first positive sits after block position `j`:
/// `prod_{i < k} (t - j - i) / (t - i)`, 0 when `t - j < k`.
pub fn survival(tied: usize, positives: usize, j: usize) -> f64 {
  if j > tied || tied - j < positives {
    return 0.0;
  }

  (0..positives)
    .map(|i| real_usize(tied - j - i) / real_usize(tied - i))
    .product()
}

/// The expectation from survival products, for blocks of any size: `P(j) = S(j - 1) - S(j)`, rank
/// `ahead + sum_j j P(j)`, reciprocal `sum_j P(j) / (ahead + j)`, and hit@K `1 - S(K - ahead)` (0 when
/// `ahead >= K`, 1 when `K - ahead >= t - k + 1`).
pub fn by_survival(block: Block, ks: &[u32]) -> Expected {
  let Block { ahead, tied, positives } = block;
  let (mut rank, mut reciprocal) = (real_usize(ahead), 0.0);

  for j in 1..=tied + 1 - positives {
    let probability = survival(tied, positives, j - 1) - survival(tied, positives, j);
    rank += real_usize(j) * probability;
    reciprocal += probability / real_usize(ahead + j);
  }

  let hits = ks
    .iter()
    .map(|&cut| {
      let cut = cut as usize;

      if ahead >= cut {
        0.0
      } else if cut - ahead >= tied + 1 - positives {
        1.0
      } else {
        1.0 - survival(tied, positives, cut - ahead)
      }
    })
    .collect();

  Expected { rank, reciprocal, hits }
}

/// The block of a 0-or-1 floor by its definition: when a positive matches, nothing ranks ahead and the matched
/// candidates tie with it; otherwise every matched candidate ranks ahead and the unmatched ones tie with the
/// positives. `None` without a positive.
pub fn floor_block(matched: &[bool], positives: &[bool]) -> Option<Block> {
  let count = |keep: &dyn Fn(bool, bool) -> bool| matched.iter().zip(positives).filter(|&(&m, &p)| keep(m, p)).count();
  let all_positives = count(&|_, p| p);

  if all_positives == 0 {
    return None;
  }

  let matched_positives = count(&|m, p| m && p);
  let all_matched = count(&|m, _| m);

  Some(if matched_positives > 0 {
    Block {
      ahead: 0,
      tied: all_matched,
      positives: matched_positives,
    }
  } else {
    Block {
      ahead: all_matched,
      tied: matched.len() - all_matched,
      positives: all_positives,
    }
  })
}

/// A text's three piece signatures by their definition, from its piece counts with the zeros dropped: the total, the
/// counts sorted (the multiset) and the counts in order (the profile).
pub fn signatures(counts: &[u32]) -> [Vec<u32>; 3] {
  let profile: Vec<u32> = counts.iter().copied().filter(|&count| count > 0).collect();
  let mut multiset = profile.clone();
  multiset.sort_unstable();

  [vec![profile.iter().sum()], multiset, profile]
}
