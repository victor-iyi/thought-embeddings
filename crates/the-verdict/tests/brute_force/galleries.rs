//! The galleries and floors of the brute force: which galleries are ranked, a text query's candidates, a text's piece
//! signature, the floor queries and the bootstrap, each from its definition.

use the_verdict::{Bootstrap, GallerySpec, KS, SignatureKind, Stream};

use crate::archive::{Archive, Query, expect_block, rank_query, within};
use crate::block::{Block, floor_block, real_usize, signatures};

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

/// The brute-force ranking of one text-gallery query: candidates are every text whose gallery length is in the band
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
    if band.is_none_or(|tol| within(own, length, tol)) {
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
        expected: expect_block(block, &KS),
        chance: expect_block(
          Block {
            ahead: 0,
            tied: texts,
            positives: 1,
          },
          &KS,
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
