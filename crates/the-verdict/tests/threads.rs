//! Results do not depend on the thread count, blocked cosine ranking equals a plain per-query computation, and the
//! seeded draw is the store's.

mod common;

use common::on_pool;
use proptest::prelude::*;
use the_store::Cancel;
use the_verdict::{
  Cosine, Embeddings, FloorInputs, FloorSpec, Gallery, GallerySpec, KS, ReadingColumns, Readings, ScoringContext,
  Stream, VerdictError, evaluate, first_hit_under_ties, rank,
};

/// Readings of `subjects` subjects over `stimuli` stimuli in turn, with lengths cycling 3 to 6 per trial, so every
/// subject's reading of one trial has one length and a band of tolerance 0 still has positives.
fn readings(n: usize, subjects: u32, stimuli: u64) -> Readings {
  let rows = 0..n;
  let columns = ReadingColumns {
    subjects: (0..subjects).map(|subject| format!("S{subject}")).collect(),
    tasks: vec!["t".into()],
    subject: rows
      .clone()
      .map(|row| u32::try_from(row).unwrap_or(0) % subjects)
      .collect(),
    task: vec![0; n],
    stimulus: rows
      .clone()
      .map(|row| (row as u64 / u64::from(subjects)) % stimuli + 1)
      .collect(),
    length: rows
      .map(|row| 3 + u32::try_from((row / subjects as usize) % 4).unwrap_or(0))
      .collect(),
    recording: None,
  };

  Readings::new(columns).unwrap_or_else(|error| panic!("{error}"))
}

proptest! {
  #![proptest_config(ProptestConfig::with_cases(12))]

  #[test]
  fn rankings_and_scorecards_are_the_same_on_one_thread_and_on_four(
    subjects in 2_u32..4,
    stimuli in 2_u64..7,
    dim in 2_usize..6,
    seed in any::<u64>(),
    tol in 0_u32..3,
  ) {
    // At least 300 queries: several blocks of the scorer and more than one super-block.
    let n = 300 * subjects as usize;
    let readings = readings(n, subjects, stimuli);
    let mut grid = Stream::new(seed, 0);

    // Values on a coarse grid, so exact ties between candidates are common.
    let values: Vec<f64> = (0..n * dim).map(|_| (f64::from(u32::try_from(grid.below(7)).unwrap_or(0)) - 3.0) / 3.0).collect();
    let embeddings = Embeddings::new(values, dim).unwrap_or_else(|error| panic!("{error}"));

    let run = || {
      let spec = GallerySpec::CrossReaderLengthBand { tol };
      let gallery = Gallery::cross_reader(spec, &readings, &readings.rows_of(0), &readings.all_rows())?;
      let cosine = Cosine::new(&gallery, &embeddings, &embeddings)?;
      let floors = FloorSpec::defaults(&FloorInputs::default());
      let context = ScoringContext { dataset: "threads".into(), ..ScoringContext::default() };

      let ranking = rank(&gallery, &cosine, &KS, &Cancel::new())?;
      let card = evaluate(&gallery, &readings, &cosine, &floors, &FloorInputs::default(), &context, &Cancel::new())?;

      Ok::<_, VerdictError>((ranking, card))
    };

    let one = on_pool(1, run);
    let four = on_pool(4, run);

    // A run that scored nothing would compare two errors; require a ranking.
    let (one, four) = match (one, four) {
      (Ok(one), Ok(four)) => (one, four),
      (one, four) => return Err(TestCaseError::fail(format!("{:?} and {:?}", one.err(), four.err()))),
    };

    prop_assert!(one.0.scored() > 256, "{} scored queries", one.0.scored());
    prop_assert_eq!(one, four);
  }
}

#[test]
fn blocked_cosine_ranking_equals_plain_per_query_ranking_across_many_blocks() -> Result<(), Box<dyn std::error::Error>>
{
  // 700 queries span several blocks of the scorer; every query is ranked against 700 others.
  let n = 1_400;
  let readings = readings(n, 2, 90);
  let mut stream = Stream::new(5, 0);
  let values: Vec<f64> = (0..n * 6).map(|_| stream.unit() - 0.5).collect();
  let embeddings = Embeddings::new(values, 6)?;

  let queries = readings.rows_of(0);
  let gallery = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &queries, &readings.all_rows())?;
  let cosine = Cosine::new(&gallery, &embeddings, &embeddings)?;
  let ranking = on_pool(4, || rank(&gallery, &cosine, &KS, &Cancel::new()))?;

  let unit = |row: usize| {
    let vector = embeddings.row(row);
    let norm = vector.iter().map(|x| x * x).sum::<f64>().sqrt() + the_verdict::NORM_EPSILON;

    vector.iter().map(|x| x / norm).collect::<Vec<f64>>()
  };

  assert_eq!(ranking.scored(), queries.len());

  for (index, &query) in queries.iter().enumerate() {
    let own = unit(query);
    let candidates: Vec<usize> = (0..n)
      .filter(|&row| readings.subject(row) != readings.subject(query))
      .collect();
    let scores: Vec<f64> = candidates
      .iter()
      .map(|&row| unit(row).iter().zip(&own).map(|(a, b)| a * b).sum())
      .collect();
    let positives: Vec<bool> = candidates
      .iter()
      .map(|&row| readings.stimulus(row) == readings.stimulus(query))
      .collect();
    let plain = first_hit_under_ties(&scores, &positives, &KS)?;

    assert_eq!(ranking.rows[index] as usize, query);
    assert!((ranking.rank[index] - plain.rank).abs() < 1e-12, "query {query}");
    assert!(
      (ranking.reciprocal[index] - plain.reciprocal).abs() < 1e-12,
      "query {query}"
    );
  }

  Ok(())
}

/// `SplitMix64`'s increment, as the old draw had it.
const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// The old draw's stream constant.
const STREAM_GAMMA: u64 = 0xd1b5_4a32_d192_ed03;

/// The old draw's finaliser.
const fn mix(mut z: u64) -> u64 {
  z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
  z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);

  z ^ (z >> 31)
}

/// A private copy of the draw as this crate defined it before it became the store's.
const fn old_draw(seed: u64, stream: u64, index: u64) -> u64 {
  let key = mix(mix(seed.wrapping_add(GOLDEN_GAMMA)) ^ stream.wrapping_mul(STREAM_GAMMA));

  mix(key.wrapping_add(index.wrapping_mul(GOLDEN_GAMMA)))
}

#[test]
fn the_draw_is_the_stores() {
  let mut inputs = the_verdict::Stream::new(2_026, 11);

  for _ in 0..1_000 {
    let (seed, stream, index) = (inputs.next_u64(), inputs.next_u64() % 4_096, inputs.next_u64());

    assert_eq!(the_verdict::draw(seed, stream, index), old_draw(seed, stream, index));
    assert_eq!(
      the_verdict::draw(seed, stream, index),
      the_store::counter::draw(seed, stream, index)
    );
  }
}
