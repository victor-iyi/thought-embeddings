//! The galleries and floors of the brute force: which galleries are ranked, a text query's candidates, a text's piece
//! signature, the floor queries and the bootstrap, each from its definition.

use the_verdict::{Bootstrap, GallerySpec, KS, RANKED, SignatureKind, Stream};

use crate::archive::{Archive, Query, expect_block, rank_query};
use crate::block::{Block, Expected, block_of, floor_block, real_usize, signatures};

/// The reader galleries every holdout is ranked in.
pub const READER_GALLERIES: [GallerySpec; 4] = [
  GallerySpec::CrossReader,
  GallerySpec::CrossReaderLengthBand { tol: 0 },
  GallerySpec::CrossReaderLengthBand { tol: 1 },
  GallerySpec::CrossReaderLengthBand { tol: 2 },
];

/// The text galleries every holdout is ranked in.
pub const TEXT_GALLERIES: [GallerySpec; 4] = [
  GallerySpec::Text,
  GallerySpec::TextLengthBand { tol: 0 },
  GallerySpec::TextLengthBand { tol: 1 },
  GallerySpec::TextLengthBand { tol: 2 },
];

/// Whether two lengths, both known, fall in one length bin: equal at `tol` 0, else the same `floor(length / (2 tol +
/// 1))`.
pub fn same_bin(a: f64, b: f64, tol: u32) -> bool {
  if !a.is_finite() || !b.is_finite() {
    return false;
  }

  if tol == 0 {
    return a.to_bits() == b.to_bits();
  }

  let width = f64::from(2 * tol + 1);

  (a / width).floor().to_bits() == (b / width).floor().to_bits()
}

/// The median word count of stimulus `content` over its readings of known length, by sorting; NaN when none is known
/// and for no stimulus (id 0).
pub fn stimulus_median(case: &Archive, content: u64) -> f64 {
  if content == 0 {
    return f64::NAN;
  }

  let mut counts: Vec<f64> = (0..case.len())
    .filter(|&row| case.content_id[row] == content)
    .map(|row| case.length(row))
    .filter(|length| length.is_finite())
    .collect();
  counts.sort_by(f64::total_cmp);

  let middle = counts.len() / 2;

  match counts.len() {
    0 => f64::NAN,
    n if n % 2 == 1 => counts[middle],
    _ => f64::midpoint(counts[middle - 1], counts[middle]),
  }
}

/// A reader query's chance from its definition: for every candidate stimulus (never id 0) read by the same multiset
/// of candidate subjects as the query's own, the expectation of its block under these scores, averaged.
pub fn exchangeable(subjects: &[&str], stimuli: &[u64], scores: &[f64], own: u64) -> Expected {
  let readers = |stimulus: u64| {
    let mut names: Vec<&str> = (0..stimuli.len())
      .filter(|&at| stimuli[at] == stimulus)
      .map(|at| subjects[at])
      .collect();
    names.sort_unstable();

    names
  };
  let mut distinct: Vec<u64> = stimuli.iter().copied().filter(|&stimulus| stimulus != 0).collect();
  distinct.sort_unstable();
  distinct.dedup();

  let wanted = readers(own);
  let mut total = Expected {
    rank: 0.0,
    reciprocal: 0.0,
    hits: vec![0.0; KS.len()],
  };
  let mut class = 0;

  for stimulus in distinct.into_iter().filter(|&stimulus| readers(stimulus) == wanted) {
    let positives: Vec<bool> = stimuli.iter().map(|&other| other == stimulus).collect();
    let block = block_of(scores, &positives).unwrap_or_else(|| panic!("stimulus {stimulus} has a reading"));
    let expected = expect_block(block, &KS);

    total.rank += expected.rank;
    total.reciprocal += expected.reciprocal;

    for (sum, hit) in total.hits.iter_mut().zip(expected.hits) {
      *sum += hit;
    }

    class += 1;
  }

  let size = real_usize(class);
  total.rank /= size;
  total.reciprocal /= size;
  total.hits.iter_mut().for_each(|hit| *hit /= size);

  total
}

/// The brute-force ranking of one text-gallery query: candidates are every text whose gallery length is in the bin
/// of the query's (its own text's gallery length, or its word count when that is unknown), scored by `score`.
pub fn text_query(
  case: &Archive,
  lengths: &[f64],
  band: Option<u32>,
  query: usize,
  score: &dyn Fn(usize) -> f64,
) -> Option<Query> {
  let own = case
    .text_ids
    .iter()
    .position(|&text| text == case.content_id[query])
    .map(|text| lengths[text])
    .filter(|length| length.is_finite())
    .unwrap_or_else(|| case.length(query));
  let (mut scores, mut positives) = (Vec::new(), Vec::new());

  for (text, &length) in lengths.iter().enumerate() {
    if band.is_none_or(|tol| same_bin(own, length, tol)) {
      scores.push(score(text));
      positives.push(case.text_ids[text] == case.content_id[query]);
    }
  }

  rank_query(query, &scores, &positives, 2, &KS)
}

/// A text's piece signature from its first reading's `word_pieces` row: counts clamped into `u16`, zeros dropped,
/// then summed, sorted or kept in order. `None` when no reading has the text.
pub fn signature(case: &Archive, text: u64, kind: SignatureKind) -> Option<Vec<u32>> {
  let row = (0..case.len()).find(|&row| case.content_id[row] == text)?;
  let counts: Vec<u32> = case.word_pieces[row]
    .iter()
    .map(|&count| u32::try_from(count.clamp(0, 65_535)).unwrap_or(0))
    .collect();
  let [total, multiset, profile] = signatures(&counts);

  Some(match kind {
    SignatureKind::Total => total,
    SignatureKind::Multiset => multiset,
    SignatureKind::Profile => profile,
  })
}

/// Brute-force floor queries: every reading against every text, `is_match(query, text)` scoring 1, else 0.
pub fn floor_queries(case: &Archive, is_match: &dyn Fn(usize, usize) -> bool) -> (Vec<Query>, usize) {
  let (mut queries, mut excluded) = (Vec::new(), 0);
  let texts = case.text_ids.len();

  for query in 0..case.len() {
    let matched: Vec<bool> = (0..texts).map(|text| is_match(query, text)).collect();
    let positives: Vec<bool> = case
      .text_ids
      .iter()
      .map(|&text| text == case.content_id[query])
      .collect();

    match floor_block(&matched, &positives).filter(|_| texts >= 2) {
      Some(block) => queries.push(Query {
        row: query,
        candidates: texts,
        positives: positives.iter().filter(|&&positive| positive).count(),
        block,
        // A floor ranks at every cut a scorecard's bits bound reads, not only the top-K ones.
        expected: expect_block(block, &RANKED),
        chance: expect_block(
          Block {
            ahead: 0,
            tied: texts,
            positives: 1,
          },
          &RANKED,
        ),
      }),
      None => excluded += 1,
    }
  }

  (queries, excluded)
}

/// The percentile bootstrap of the mean, from the documented draws: resample `b` reads stream `b` under the seed,
/// takes `n` indexes below `n` in order and sums their values in draw order; the bounds are the `(1 - level) / 2`
/// and `(1 + level) / 2` quantiles of the sorted means by linear interpolation.
pub fn brute_bootstrap(values: &[f64], options: &Bootstrap) -> (f64, f64) {
  let n = values.len();

  if n == 0 || options.resamples == 0 {
    return (f64::NAN, f64::NAN);
  }

  let mut means: Vec<f64> = (0..options.resamples)
    .map(|resample| {
      let mut stream = Stream::new(options.seed, u64::from(resample));
      let mut sum = 0.0;

      for _ in 0..n {
        sum += values[stream.index(n)];
      }

      sum / real_usize(n)
    })
    .collect();
  means.sort_by(f64::total_cmp);

  let last = means.len() - 1;
  let at = |q: f64| {
    let position = real_usize(last) * q;

    #[expect(
      clippy::cast_possible_truncation,
      clippy::cast_sign_loss,
      reason = "the floor of a position inside 0..=last"
    )]
    let below = (position.floor() as usize).min(last);
    let above = (below + 1).min(last);

    means[below] + (means[above] - means[below]) * (position - position.floor())
  };
  let tail = (1.0 - options.level) / 2.0;

  (at(tail), at(1.0 - tail))
}
