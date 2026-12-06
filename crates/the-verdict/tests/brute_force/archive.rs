//! A committed synthetic case as plain columns, read member by member, and the brute-force retrieval written from
//! the gallery definitions: candidates, positives and cosine scores by plain loops.

use std::error::Error;
use std::path::PathBuf;

use the_verdict::{Npz, NpzReadings};

use crate::block::{Block, Expected, block_of, by_binomials, real_usize};

/// The result of a test.
pub type TestResult = Result<(), Box<dyn Error>>;

/// The norm a cosine adds before dividing, as the scorer documents it.
const NORM_EPSILON: f64 = 1e-12;

/// The two committed cases.
pub const CASES: [&str; 2] = ["case-main.npz", "case-ties.npz"];

/// A committed case under `tests/fixtures/cases`.
pub fn case_path(name: &str) -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    .join("tests/fixtures/cases")
    .join(name)
}

/// A case's columns as numpy wrote them, with no interpretation beyond the dtype.
pub struct Archive {
  /// The case read through the library's reader, for the calls under test.
  pub read: NpzReadings,
  /// Each reading's subject name.
  pub subject: Vec<String>,
  /// Each reading's text id.
  pub content_id: Vec<u64>,
  /// Each reading's word count.
  pub n_words: Vec<i64>,
  /// Each reading's embedding, widened to f64.
  pub embeddings: Vec<Vec<f64>>,
  /// Each reading's piece counts per word, zero-padded.
  pub word_pieces: Vec<Vec<i64>>,
  /// Each text's id.
  pub text_ids: Vec<u64>,
  /// Each text's vector, widened to f64.
  pub text_vectors: Vec<Vec<f64>>,
  /// Each text's median word count over its readings, as the archive records it.
  pub text_median: Vec<f64>,
}

impl Archive {
  /// Reads a committed case.
  pub fn open(name: &str) -> Result<Self, Box<dyn Error>> {
    let path = case_path(name);
    let npz = Npz::open(&path)?;
    let ints = |member: &str| -> Result<Vec<i64>, Box<dyn Error>> {
      Ok(npz.array(member)?.to_i64().ok_or(format!("{member} is not integer"))?)
    };
    let ids = |member: &str| -> Result<Vec<u64>, Box<dyn Error>> {
      Ok(ints(member)?.into_iter().map(u64::try_from).collect::<Result<_, _>>()?)
    };
    let rows = |member: &str| -> Result<Vec<Vec<f64>>, Box<dyn Error>> {
      let (shape, values) = npz.floats(member)?;

      Ok(values.chunks_exact(shape[1]).map(<[f64]>::to_vec).collect())
    };
    let pieces = npz.array("word_pieces")?;
    let width = pieces.shape[1];

    Ok(Self {
      read: NpzReadings::open(&path)?,
      subject: npz.array("subject")?.to_strings().ok_or("subject is not text")?,
      content_id: ids("content_id")?,
      n_words: ints("n_words")?,
      embeddings: rows("embeddings")?,
      word_pieces: pieces
        .to_i64()
        .ok_or("word_pieces is not integer")?
        .chunks_exact(width)
        .map(<[i64]>::to_vec)
        .collect(),
      text_ids: ids("text_content_id")?,
      text_vectors: rows("text_vectors")?,
      text_median: npz.floats("text_n_words_median")?.1,
    })
  }

  /// The number of readings.
  pub fn len(&self) -> usize {
    self.subject.len()
  }

  /// Every distinct subject name, sorted.
  pub fn subjects(&self) -> Vec<String> {
    let mut names = self.subject.clone();
    names.sort();
    names.dedup();

    names
  }

  /// The rows a subject read, in row order.
  pub fn rows_of(&self, name: &str) -> Vec<usize> {
    (0..self.len()).filter(|&row| self.subject[row] == name).collect()
  }

  /// A reading's word count as a length, NaN when 0 or less (unknown).
  pub fn length(&self, row: usize) -> f64 {
    let count = self.n_words[row];

    if count > 0 {
      real_usize(usize::try_from(count).unwrap_or(0))
    } else {
      f64::NAN
    }
  }

  /// Each text's median word count over its readings of known length, by sorting; NaN when none is known.
  pub fn median_lengths(&self) -> Vec<f64> {
    self
      .text_ids
      .iter()
      .map(|&text| {
        let mut counts: Vec<f64> = (0..self.len())
          .filter(|&row| self.content_id[row] == text)
          .map(|row| self.length(row))
          .filter(|length| length.is_finite())
          .collect();
        counts.sort_by(f64::total_cmp);

        let middle = counts.len() / 2;

        match counts.len() {
          0 => f64::NAN,
          n if n % 2 == 1 => counts[middle],
          _ => f64::midpoint(counts[middle - 1], counts[middle]),
        }
      })
      .collect()
  }

  /// Each text's length as its first reading (lowest row) gives it, NaN when no reading has the text.
  pub fn first_reading_lengths(&self) -> Vec<f64> {
    self
      .text_ids
      .iter()
      .map(|&text| {
        (0..self.len())
          .find(|&row| self.content_id[row] == text)
          .map_or(f64::NAN, |row| self.length(row))
      })
      .collect()
  }
}

/// Cosine of two vectors, each divided by its L2 norm plus [`NORM_EPSILON`], by plain loops.
pub fn cosine(a: &[f64], b: &[f64]) -> f64 {
  let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt() + NORM_EPSILON;
  let (na, nb) = (norm(a), norm(b));

  a.iter().zip(b).map(|(x, y)| (x / na) * (y / nb)).sum()
}

/// Whether two lengths are both known and at most `tol` apart.
pub fn within(a: f64, b: f64, tol: u32) -> bool {
  (a - b).abs() <= f64::from(tol)
}

/// What one scored query expects, beside what identifies it.
pub struct Query {
  /// Its reading row.
  pub row: usize,
  /// Its candidates.
  pub candidates: usize,
  /// The positives among them.
  pub positives: usize,
  /// Its tied block.
  pub block: Block,
  /// Its rank, reciprocal and hits.
  pub expected: Expected,
  /// What a uniformly random ranking of its candidates expects.
  pub chance: Expected,
}

/// The expectation of a block from the exact binomial ratios.
///
/// # Panics
///
/// When a coefficient of the block does not fit a `u128`.
pub fn expect_block(block: Block, ks: &[u32]) -> Expected {
  by_binomials(block, ks).unwrap_or_else(|| panic!("{block:?} is past the u128 oracle"))
}

/// Ranks one query from its candidates' scores and positive flags, or `None` when it is excluded (fewer than
/// `min_candidates`, or no positive).
pub fn rank_query(row: usize, scores: &[f64], positives: &[bool], min_candidates: usize, ks: &[u32]) -> Option<Query> {
  let candidates = scores.len();
  let count = positives.iter().filter(|&&positive| positive).count();

  if candidates < min_candidates || count == 0 {
    return None;
  }

  let block = block_of(scores, positives)?;
  let whole = Block {
    ahead: 0,
    tied: candidates,
    positives: count,
  };

  Some(Query {
    row,
    candidates,
    positives: count,
    block,
    expected: expect_block(block, ks),
    chance: expect_block(whole, ks),
  })
}

/// A query's rank percentile: 1 for a first positive ranked first, 0 for one ranked last of `n`.
pub fn percentile(rank: f64, n: usize) -> f64 {
  1.0 - (rank - 1.0) / real_usize(n.saturating_sub(1).max(1))
}

/// Counts every value compared, and fails on the first that differs by more than the tolerance.
#[derive(Default)]
pub struct Tally {
  /// The values compared so far.
  pub compared: usize,
  /// Tied blocks of more than one candidate met so far.
  pub tied_blocks: usize,
}

impl Tally {
  /// Asserts two values agree within `tolerance` (NaN agreeing with NaN only).
  pub fn close(&mut self, found: f64, want: f64, tolerance: f64, what: &dyn Fn() -> String) {
    let agree = (found.is_nan() && want.is_nan()) || (found - want).abs() <= tolerance;
    assert!(agree, "{}: {found} against {want}", what());

    self.compared += 1;
  }

  /// Asserts two counts are equal.
  pub fn equal(&mut self, found: usize, want: usize, what: &dyn Fn() -> String) {
    assert_eq!(found, want, "{}", what());

    self.compared += 1;
  }

  /// Compares a ranking with the brute-force queries and exclusions, value by value at 1e-12.
  pub fn ranking(&mut self, ranking: &the_verdict::Ranking, queries: &[Query], excluded: usize, what: &str) {
    let tolerance = 1e-12;

    self.equal(ranking.excluded_no_positive, excluded, &|| format!("{what}: excluded"));
    self.equal(ranking.scored(), queries.len(), &|| format!("{what}: scored"));

    for (index, query) in queries.iter().enumerate() {
      let at = |field: &str| format!("{what}: query row {}, {field}", query.row);
      let n = query.candidates;

      self.equal(ranking.rows[index] as usize, query.row, &|| at("row"));
      self.equal(ranking.candidates[index] as usize, n, &|| at("candidates"));
      self.equal(ranking.positives[index] as usize, query.positives, &|| at("positives"));
      self.close(ranking.rank[index], query.expected.rank, tolerance, &|| at("rank"));
      self.close(ranking.reciprocal[index], query.expected.reciprocal, tolerance, &|| {
        at("reciprocal")
      });
      self.close(
        ranking.rank_percentile[index],
        percentile(query.expected.rank, n),
        tolerance,
        &|| at("percentile"),
      );
      self.close(
        ranking.chance.reciprocal[index],
        query.chance.reciprocal,
        tolerance,
        &|| at("chance reciprocal"),
      );
      self.close(
        ranking.chance.rank_percentile[index],
        percentile(query.chance.rank, n),
        tolerance,
        &|| at("chance percentile"),
      );

      for (cut, (&hit, &chance)) in ranking
        .ks
        .iter()
        .zip(query.expected.hits.iter().zip(&query.chance.hits))
      {
        let found = ranking.hits(*cut).map_or(f64::NAN, |hits| hits[index]);
        let found_chance = ranking.chance_hits(*cut).map_or(f64::NAN, |hits| hits[index]);

        self.close(found, hit, tolerance, &|| at(&format!("hit@{cut}")));
        self.close(found_chance, chance, tolerance, &|| at(&format!("chance hit@{cut}")));
      }

      self.tied_blocks += usize::from(query.block.tied > 1);
    }
  }
}
