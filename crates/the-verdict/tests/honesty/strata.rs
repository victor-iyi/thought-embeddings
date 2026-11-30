//! Chance that a scorer without stimulus content cannot beat: fixed length bins on text galleries, and the
//! exchangeable-stimulus chance of reader galleries whose subjects' blocks differ in size.

use the_store::Cancel;
use the_verdict::{
  Cosine, Embeddings, Fit, FloorInputs, FloorSpec, Gallery, GallerySpec, KS, Precomputed, Ranking, ReadingColumns,
  Readings, Stream, floor_ranking, rank,
};

use crate::common::fold::TestResult;

/// Texts per length, and the lengths 5 to 16 words.
const PER_LENGTH: u64 = 50;

/// The twelve lengths of the text case.
const LENGTHS: u64 = 12;

/// A text case: its readings, the text ids and their gallery lengths.
type TextCase = (Readings, Vec<u64>, Vec<f64>);

/// One reader of `PER_LENGTH` texts at each length from 5 to 16 words, the text gallery's universe.
fn texts() -> Result<TextCase, Box<dyn std::error::Error>> {
  let count = PER_LENGTH * LENGTHS;
  let length = |text: u64| 5 + u32::try_from(text % LENGTHS).unwrap_or(0);

  let readings = Readings::new(ReadingColumns {
    subjects: vec!["A".into()],
    tasks: vec!["read".into()],
    subject: vec![0; usize::try_from(count)?],
    task: vec![0; usize::try_from(count)?],
    stimulus: (1..=count).collect(),
    length: (0..count).map(length).collect(),
    recording: None,
  })?;
  let ids: Vec<u64> = (1..=count).collect();
  let lengths = Gallery::text_lengths(&readings, &ids);

  Ok((readings, ids, lengths))
}

/// The mean top-1 and the mean chance of a ranking.
fn top1_and_chance(ranking: &Ranking) -> (f64, f64) {
  let mean = |values: &[f64]| values.iter().sum::<f64>() / f64::from(u32::try_from(values.len()).unwrap_or(1));

  (
    mean(ranking.hits(1).unwrap_or(&[])),
    mean(ranking.chance_hits(1).unwrap_or(&[])),
  )
}

/// A scorer that reads only the gallery: it ranks first the candidates whose length is nearest the middle of the
/// query's candidate lengths, which a window centred on the query's own length gives away.
fn middle_of_the_candidates(lengths: &[f64], candidates: &[Vec<u32>]) -> Vec<f64> {
  let mut scores = vec![0.0; candidates.len() * lengths.len()];

  for (query, listed) in candidates.iter().enumerate() {
    let (low, high) = listed
      .iter()
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &text| {
        (low.min(lengths[text as usize]), high.max(lengths[text as usize]))
      });
    let middle = f64::midpoint(low, high);

    for (text, &length) in lengths.iter().enumerate() {
      scores[query * lengths.len() + text] = -(length - middle).abs();
    }
  }

  scores
}

// The leak this replaces: with a window of +-1 word centred on the query's length, the scorer above found 2.54 times
// the reported chance (top-1 0.0037 against 0.0014) without reading a brain, a lift with a small binomial p.
#[test]
fn a_scorer_that_reads_only_the_gallery_scores_exactly_at_chance_in_every_length_bin() -> TestResult {
  let (readings, ids, lengths) = texts()?;
  let queries = readings.all_rows();

  // The centred window, written out: its candidates and its chance, 1 / (texts in the window).
  let centred: Vec<Vec<u32>> = queries
    .iter()
    .map(|&query| {
      (0..lengths.len())
        .filter(|&text| (lengths[text] - lengths[query]).abs() <= 1.0)
        .filter_map(|text| u32::try_from(text).ok())
        .collect()
    })
    .collect();
  let scores = middle_of_the_candidates(&lengths, &centred);
  let leaked: f64 = centred
    .iter()
    .enumerate()
    .map(|(query, listed)| {
      let best = listed
        .iter()
        .map(|&text| scores[query * lengths.len() + text as usize])
        .fold(f64::NEG_INFINITY, f64::max);
      let tied = listed
        .iter()
        .filter(|&&text| scores[query * lengths.len() + text as usize].to_bits() == best.to_bits())
        .count();
      let own_first = scores[query * lengths.len() + query].to_bits() == best.to_bits();

      if own_first {
        1.0 / f64::from(u32::try_from(tied).unwrap_or(u32::MAX))
      } else {
        0.0
      }
    })
    .sum::<f64>()
    / f64::from(u32::try_from(queries.len())?);
  let window_chance = centred
    .iter()
    .map(|listed| 1.0 / f64::from(u32::try_from(listed.len()).unwrap_or(1)))
    .sum::<f64>()
    / f64::from(u32::try_from(queries.len())?);

  assert!(
    (leaked / window_chance - 2.538_461_538).abs() < 1e-6,
    "{}",
    leaked / window_chance
  );

  // The fixed bins: the same scorer, fed each query's own candidates, is at chance on every tolerance.
  for tol in 0..=3 {
    let spec = GallerySpec::TextLengthBand { tol };
    let gallery = Gallery::text(spec, &readings, &queries, &ids, &lengths)?;
    let listed: Vec<Vec<u32>> = (0..gallery.query_count())
      .map(|query| {
        let mut out = Vec::new();
        gallery.candidates(query, &mut out);
        out
      })
      .collect();
    let scores = Precomputed::new(middle_of_the_candidates(&lengths, &listed), lengths.len())?;
    let (top1, chance) = top1_and_chance(&rank(&gallery, &scores, &KS, &Cancel::new())?);

    assert!((top1 / chance - 1.0).abs() < 1e-9, "{spec}: {top1} against {chance}");
  }

  Ok(())
}

#[test]
fn the_exact_length_floor_compares_on_the_binned_gallery_at_the_exact_length_chance() -> TestResult {
  let (readings, ids, lengths) = texts()?;
  let queries = readings.all_rows();
  let gallery = Gallery::text(
    GallerySpec::TextLengthBand { tol: 1 },
    &readings,
    &queries,
    &ids,
    &lengths,
  )?;
  let model = rank(
    &gallery,
    &Precomputed::new(vec![0.0; queries.len() * ids.len()], ids.len())?,
    &KS,
    &Cancel::new(),
  )?;
  let floor = floor_ranking(
    &FloorSpec::Length { tol: 0 },
    &gallery,
    &FloorInputs::default(),
    &Fit::None,
    &Cancel::new(),
  )?;
  let (top1, _) = top1_and_chance(&floor);

  model.check_paired(&floor)?;
  assert!(
    (top1 - 1.0 / 50.0).abs() < 1e-12,
    "one text among the 50 of its exact length: {top1}"
  );

  Ok(())
}

/// A standard normal draw, by Box-Muller on two of `stream`'s uniforms.
fn normal(stream: &mut Stream) -> f64 {
  let (u, v) = (stream.unit().max(f64::MIN_POSITIVE), stream.unit());

  (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// Draws one reader cohort with no stimulus content: each subject's readings are its offset plus noise, and subject 1
/// (whose offset is near subject 0's) misses about half the stimuli.
fn no_content(seed: u64, stimuli: u64, dim: usize) -> Result<(Readings, Embeddings), Box<dyn std::error::Error>> {
  let mut draw = Stream::new(seed, 0);
  let mut offsets: Vec<Vec<f64>> = (0..4)
    .map(|_| (0..dim).map(|_| 2.0 * normal(&mut draw)).collect())
    .collect();
  offsets[1] = offsets[0].iter().map(|x| x + 0.3 * normal(&mut draw)).collect();

  let mut columns = ReadingColumns {
    subjects: (0..4).map(|subject| format!("S{subject}")).collect(),
    tasks: vec!["read".into()],
    ..ReadingColumns::default()
  };
  let mut values = Vec::new();

  for subject in 0..4_u32 {
    for stimulus in 1..=stimuli {
      if subject == 1 && draw.coin() {
        continue;
      }

      columns.subject.push(subject);
      columns.task.push(0);
      columns.stimulus.push(stimulus);
      columns.length.push(0);
      values.extend(offsets[subject as usize].iter().map(|x| x + normal(&mut draw)));
    }
  }

  Ok((Readings::new(columns)?, Embeddings::new(values, dim)?))
}

/// The mean and the standard error of `values`.
fn mean_and_error(values: &[f64]) -> (f64, f64) {
  let n = f64::from(u32::try_from(values.len()).unwrap_or(1));
  let mean = values.iter().sum::<f64>() / n;
  let variance = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);

  (mean, (variance / n).sqrt())
}

/// One scored query of a reader ranking at one cut-off: its hit, its reported chance, a uniformly random ranking's
/// chance, and its positives.
struct Seen {
  /// The hit probability.
  hit: f64,
  /// The chance the ranking reports.
  chance: f64,
  /// No positive among the first `k` of `n` candidates holding `p`, the chance of a uniformly random ranking.
  uniform: f64,
  /// The positives.
  positives: u32,
}

#[test]
fn a_no_content_scorer_on_uneven_reader_blocks_scores_at_the_reported_chance() -> TestResult {
  let (stimuli, dim, reps) = (40, 16, 250);
  let mut seen: [Vec<Seen>; 2] = [Vec::new(), Vec::new()];

  for seed in 0..reps {
    let (readings, embeddings) = no_content(seed, stimuli, dim)?;
    let gallery = Gallery::cross_reader(
      GallerySpec::CrossReader,
      &readings,
      &readings.rows_of(0),
      &readings.all_rows(),
    )?;
    let ranking = rank(
      &gallery,
      &Cosine::new(&gallery, &embeddings, &embeddings)?,
      &KS,
      &Cancel::new(),
    )?;

    for (at, k) in [(0, 1_u32), (1, 10)] {
      let (hits, chance) = (ranking.hits(k).unwrap_or(&[]), ranking.chance_hits(k).unwrap_or(&[]));

      for query in 0..ranking.scored() {
        let n = f64::from(ranking.candidates[query]);
        let missed: f64 = (0..ranking.positives[query])
          .map(|j| (n - f64::from(k) - f64::from(j)).max(0.0) / (n - f64::from(j)))
          .product();

        seen[at].push(Seen {
          hit: hits[query],
          chance: chance[query],
          uniform: 1.0 - missed,
          positives: ranking.positives[query],
        });
      }
    }
  }

  for (at, k) in [(0, 1), (1, 10)] {
    // Every query, and the queries whose stimulus the short block also read (three positives), on their own.
    for subset in [None, Some(3)] {
      let kept: Vec<&Seen> = seen[at]
        .iter()
        .filter(|one| subset.is_none_or(|p| one.positives == p))
        .collect();
      let differences: Vec<f64> = kept.iter().map(|one| one.hit - one.chance).collect();
      let (mean, error) = mean_and_error(&differences);

      println!(
        "top-{k}, positives {subset:?}: {} queries, hits minus chance {mean:.5} (error {error:.5})",
        kept.len()
      );
      assert!(
        mean.abs() < 4.0 * error,
        "top-{k} {subset:?}: hits minus chance {mean}, error {error}"
      );
    }
  }

  // Where the short block read the stimulus, a uniformly random ranking's chance sits well below the hits.
  let short: Vec<&Seen> = seen[1].iter().filter(|one| one.positives == 3).collect();
  let (hits, uniform) = short
    .iter()
    .fold((0.0, 0.0), |(h, u), one| (h + one.hit, u + one.uniform));

  println!(
    "top-10 where the short block read the stimulus: {:.2}x the uniform chance",
    hits / uniform
  );
  assert!(
    hits / uniform > 1.2,
    "top-10 against the uniform chance: {}",
    hits / uniform
  );

  Ok(())
}
