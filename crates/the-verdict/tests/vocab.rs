//! The vocabulary gallery, the balanced top-K and the word floors, checked against brute force.

use std::sync::Arc;

use the_store::Cancel;
use the_verdict::{
  Balanced, Bootstrap, Fit, FloorInputs, FloorSpec, Frequencies, Gallery, GallerySpec, KS, Precomputed, ReadingColumns,
  Readings, Resampled, Scorecard, ScoringContext, VerdictError, WordFacts, WordFloor, evaluate, word_floor_ranking,
};

/// Readings of one subject whose stimuli are `stimulus` (0: none).
fn readings(stimulus: Vec<u64>) -> Result<Readings, VerdictError> {
  let n = stimulus.len();

  Readings::new(ReadingColumns {
    subjects: vec!["A".into()],
    tasks: vec!["read".into()],
    subject: vec![0; n],
    task: vec![0; n],
    stimulus,
    length: vec![1; n],
    recording: None,
  })
}

/// `n` as a float; the counts here are tiny.
fn real(n: usize) -> f64 {
  f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// Every ordering of `0..n`.
fn permutations(n: usize) -> Vec<Vec<usize>> {
  if n == 0 {
    return vec![Vec::new()];
  }

  let mut all = Vec::new();

  for rest in permutations(n - 1) {
    for at in 0..=rest.len() {
      let mut order = rest.clone();
      order.insert(at, n - 1);
      all.push(order);
    }
  }

  all
}

/// Training reads words 1..=4 four, three, two and one times; the test reads 1, 1, 2, 3, 4, 5 and a reading without
/// a word; word 5 was never read in training.
fn words() -> Result<(Readings, Vec<usize>, Frequencies), VerdictError> {
  let readings = readings(vec![1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 1, 1, 2, 3, 4, 5, 0])?;
  let frequencies = Frequencies::of(&readings, &(0..10).collect::<Vec<_>>());

  Ok((readings, (10..17).collect(), frequencies))
}

#[test]
fn a_vocabulary_keeps_the_most_frequent_training_words_and_counts_the_test_readings_outside_it()
-> Result<(), VerdictError> {
  let (readings, test, frequencies) = words()?;
  let texts = [5, 4, 3, 2, 1];

  let gallery = Gallery::vocab(GallerySpec::Vocab { top: 3 }, &readings, &test, &texts, &frequencies)?;
  let kept: Vec<u64> = (0..gallery.universe_len())
    .map(|c| gallery.universe_stimulus(c))
    .collect();

  assert_eq!(kept, [3, 2, 1], "words 1, 2 and 3, in the order of the texts given");
  assert_eq!(gallery.query_count(), 4, "two readings of 1, one of 2, one of 3");
  assert_eq!(gallery.outside_vocabulary(), 2, "words 4 and 5");
  assert_eq!(gallery.unlabelled(), 1);
  assert!(Gallery::vocab(GallerySpec::Vocab { top: 1 }, &readings, &test, &texts, &frequencies).is_err());
  assert!(Gallery::vocab(GallerySpec::Text, &readings, &test, &texts, &frequencies).is_err());

  Ok(())
}

#[test]
fn every_word_is_the_text_gallery_labelled_vocab_all() {
  assert_eq!("vocab:all".parse(), Ok(GallerySpec::Text));
  assert_eq!("vocab:7".parse(), Ok(GallerySpec::Vocab { top: 7 }));
  assert_eq!(GallerySpec::Vocab { top: 7 }.label(), "vocab:7");
  assert!(GallerySpec::Vocab { top: 7 }.is_text());
}

#[test]
fn the_chance_levels_of_a_vocabulary_equal_the_mean_over_every_ranking_of_its_candidates() -> Result<(), VerdictError> {
  let (readings, test, frequencies) = words()?;
  let gallery = Gallery::vocab(
    GallerySpec::Vocab { top: 4 },
    &readings,
    &test,
    &[1, 2, 3, 4],
    &frequencies,
  )?;
  let (queries, n) = (gallery.query_count(), gallery.universe_len());
  let orders = permutations(n);
  let cancel = Cancel::new();

  // Every query ranks the candidates in one order: a scorer that knows nothing of the query.
  let mut mean_hits = vec![vec![0.0; queries]; KS.len()];
  let mut mean_balanced = [0.0; KS.len()];
  let mut reference = None;

  for order in &orders {
    let mut scores = vec![0.0; queries * n];

    for row in scores.chunks_exact_mut(n) {
      for (place, &candidate) in order.iter().enumerate() {
        row[candidate] = real(n - place);
      }
    }

    let ranking = the_verdict::rank(&gallery, &Precomputed::new(scores, n)?, &KS, &cancel)?;

    for (k_index, &k) in KS.iter().enumerate() {
      for (query, hit) in ranking.hits(k).unwrap_or(&[]).iter().enumerate() {
        mean_hits[k_index][query] += hit / real(orders.len());
      }

      mean_balanced[k_index] += Balanced::of(&ranking, &gallery, k)?.value / real(orders.len());
    }

    reference.get_or_insert(ranking);
  }

  let reference = reference.ok_or_else(|| VerdictError::Gallery("no ordering".into()))?;

  for (k_index, &k) in KS.iter().enumerate() {
    let chance = reference.chance_hits(k).unwrap_or(&[]);
    let balanced = Balanced::of(&reference, &gallery, k)?;

    for (query, &expected) in chance.iter().enumerate() {
      assert!(
        (mean_hits[k_index][query] - expected).abs() < 1e-12,
        "top-{k} query {query}"
      );
    }

    assert!(
      (mean_balanced[k_index] - balanced.chance).abs() < 1e-12,
      "balanced top-{k}"
    );
    assert_eq!((balanced.stimuli, balanced.queries), (4, 5));
  }

  Ok(())
}

#[test]
fn the_frequency_floor_clears_balanced_chance_when_vocabulary_words_go_unqueried() -> Result<(), VerdictError> {
  // Training reads words 1..=4; the test reads only the two most frequent, so words 3 and 4 are never queried.
  let readings = readings(vec![1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 1, 2])?;
  let frequencies = Frequencies::of(&readings, &(0..10).collect::<Vec<_>>());
  let facts = Arc::new(WordFacts::new(
    frequencies.clone(),
    [(1, "a"), (2, "bb"), (3, "cc"), (4, "ddd")],
  ));
  let gallery = Gallery::vocab(
    GallerySpec::Vocab { top: 4 },
    &readings,
    &[10, 11],
    &[1, 2, 3, 4],
    &frequencies,
  )?
  .with_words(facts);

  let ranking = word_floor_ranking(WordFloor::Frequency, &gallery, &Cancel::new())?;
  let balanced = Balanced::of(&ranking, &gallery, 1)?;

  assert_eq!(balanced.chance, 0.25, "one candidate of four");
  assert_eq!(
    balanced.value, 0.5,
    "word 1 ranked first finds one of the two queried words, with no brain"
  );
  assert_eq!(
    balanced.best_constant, 0.5,
    "one of the two queried words placed first is the most a blind ranking gets"
  );

  Ok(())
}

/// The scorecard on `vocab:3` of [`words`] of a model that ranks candidate `q mod 3` first for query `q`, beside the
/// word floors, under `fit`.
fn card(readings: &Readings, fit: Fit) -> Result<Scorecard, VerdictError> {
  let test: Vec<usize> = (10..17).collect();
  let frequencies = Frequencies::of(readings, &(0..10).collect::<Vec<_>>());
  let facts = Arc::new(WordFacts::new(
    frequencies.clone(),
    [(1, "a"), (2, "bb"), (3, "cc"), (4, "ddd"), (5, "e")],
  ));
  let gallery = Gallery::vocab(
    GallerySpec::Vocab { top: 3 },
    readings,
    &test,
    &[1, 2, 3, 4, 5],
    &frequencies,
  )?
  .with_words(facts);
  let queries = gallery.query_count();
  let mut scores = vec![0.0; queries * 3];

  for query in 0..queries {
    scores[query * 3 + query % 3] = 1.0;
  }

  let scores = Precomputed::new(scores, 3)?;
  let floors: Vec<FloorSpec> = WordFloor::defaults()
    .into_iter()
    .map(|word| FloorSpec::Word { word })
    .collect();
  let context = ScoringContext {
    dataset: "toy".into(),
    fit,
    bootstrap: Bootstrap {
      resamples: 200,
      ..Bootstrap::default()
    },
    ..ScoringContext::default()
  };

  evaluate(
    &gallery,
    readings,
    &scores,
    &floors,
    &FloorInputs::default(),
    &context,
    &Cancel::new(),
  )
}

#[test]
fn a_vocabulary_card_counts_and_prints_the_test_readings_outside_its_words() -> Result<(), VerdictError> {
  let (readings, _, _) = words()?;
  let card = card(&readings, Fit::None)?;

  for metric in &card.metrics {
    let queries = metric.basis.queries;

    assert_eq!(queries.outside_vocabulary, 2, "words 4 and 5");
    assert_eq!(queries.total, 6, "four in the vocabulary, two outside it");
    assert_eq!(queries.in_vocabulary_share(), Some(4.0 / 6.0));
    assert!(
      metric.to_string().contains("2 outside the vocabulary: 66.7% in it"),
      "{metric}"
    );
  }

  Ok(())
}

#[test]
fn balanced_top_k_has_an_interval_and_a_paired_test_against_every_floor_frequency_included() -> Result<(), VerdictError>
{
  let (readings, _, _) = words()?;
  let card = card(&readings, Fit::None)?;

  assert_eq!(card.balanced.len(), KS.len());

  for metric in &card.balanced {
    let names: Vec<&str> = metric.floors.iter().map(|floor| floor.floor.as_str()).collect();

    assert_eq!(
      names,
      ["frequency", "characters:0", "characters:1"],
      "top-{}",
      metric.top.k
    );
    assert!(
      metric.ci.low <= metric.top.value && metric.top.value <= metric.ci.high,
      "{metric}"
    );

    for floor in &metric.floors {
      assert!(
        floor.difference.low.is_finite() && floor.difference.high.is_finite(),
        "{floor}"
      );
      assert_eq!(floor.cleared, floor.difference.low > 0.0);
    }

    assert!(
      card.to_string().contains("frequency"),
      "printed beside the balanced value"
    );
  }

  Ok(())
}

#[test]
fn under_a_split_over_stimuli_every_interval_resamples_sentences() -> Result<(), VerdictError> {
  let (readings, _, _) = words()?;
  // Training reads sentences 100..=103; the test's readings come in pairs of one sentence each, 200..=203.
  let units = vec![
    100, 100, 100, 101, 101, 101, 102, 102, 103, 103, 200, 200, 201, 201, 202, 202, 203,
  ];
  let readings = readings.with_unit_stimuli(units)?;
  let fit = Fit::TrainStimuli {
    rows: (0..10).collect(),
    validated: Vec::new(),
  };

  let by_sentence = card(&readings, fit)?;
  let by_query = card(&readings, Fit::None)?;

  for metric in &by_sentence.metrics {
    // The four scored queries (two of word 1, one each of 2 and 3) sit in sentences 200 and 201.
    assert_eq!(
      metric.basis.resampled,
      Resampled::Units { clusters: 2 },
      "{}",
      metric.name
    );
    assert!(metric.to_string().contains("resampled by sentence (2 clusters)"));
  }

  for metric in &by_query.metrics {
    assert_eq!(metric.basis.resampled, Resampled::Queries);
  }

  // Two clusters of two queries move together: no resample can draw three of word 1, as one by query can.
  let width = |card: &Scorecard| {
    card
      .metric(the_verdict::MetricName::RankPercentile)
      .map(|metric| metric.ci.high - metric.ci.low)
  };

  assert_ne!(
    width(&by_sentence),
    width(&by_query),
    "the clusters change the interval"
  );

  Ok(())
}

#[test]
fn the_frequency_floor_clears_chance_unbalanced_and_sits_at_chance_balanced() -> Result<(), VerdictError> {
  let (readings, test, frequencies) = words()?;
  let facts = Arc::new(WordFacts::new(
    frequencies.clone(),
    [(1, "a"), (2, "bb"), (3, "cc"), (4, "ddd")],
  ));
  let gallery = Gallery::vocab(
    GallerySpec::Vocab { top: 4 },
    &readings,
    &test,
    &[1, 2, 3, 4],
    &frequencies,
  )?;
  let gallery = gallery.with_words(facts);

  let ranking = word_floor_ranking(WordFloor::Frequency, &gallery, &Cancel::new())?;
  let hits = ranking.hits(1).unwrap_or(&[]);
  let unbalanced = hits.iter().sum::<f64>() / real(hits.len());
  let balanced = Balanced::of(&ranking, &gallery, 1)?;

  assert_eq!(unbalanced, 0.4, "the two readings of word 1 of five");
  assert!(unbalanced > ranking.chance_hits(1).unwrap_or(&[]).iter().sum::<f64>() / 5.0);
  assert!(
    (balanced.value - balanced.chance).abs() < 1e-12,
    "every word has queries: one word of four"
  );

  Ok(())
}

#[test]
fn the_character_floor_finds_the_words_of_the_querys_length() -> Result<(), VerdictError> {
  let (readings, test, frequencies) = words()?;
  let facts = Arc::new(WordFacts::new(
    frequencies.clone(),
    [(1, "a"), (2, "bb"), (3, "cc"), (4, "ddd")],
  ));
  let gallery = Gallery::vocab(
    GallerySpec::Vocab { top: 4 },
    &readings,
    &test,
    &[1, 2, 3, 4],
    &frequencies,
  )?;

  assert!(
    word_floor_ranking(WordFloor::Characters { tol: 0 }, &gallery, &Cancel::new()).is_err(),
    "no facts"
  );

  let ranking = word_floor_ranking(
    WordFloor::Characters { tol: 0 },
    &gallery.with_words(facts),
    &Cancel::new(),
  )?;

  // Word 1 alone has one character; words 2 and 3 tie at two; word 4 alone has three.
  assert_eq!(ranking.rank, [1.0, 1.0, 1.5, 1.5, 1.0]);

  Ok(())
}
