//! Scoring end to end on synthetic cohorts: a trial gallery (class labels as stimuli, no lengths), a reading gallery
//! with length bands, text galleries with a precomputed matrix, fit honesty, printing and serialising, LOSO.

mod common;

use common::fold::TestResult;
use common::{reading_cohort, trial_cohort};
use the_store::Cancel;
use the_verdict::{
  Cosine, Fit, FloorInputs, FloorSpec, Gallery, GallerySpec, LosoSummary, MetricName, Precomputed, ReadingColumns,
  Readings, ScoreSource, Scorecard, ScoringContext, VerdictError, evaluate, rank, scorecard,
};

/// Scores the readings of `subject` against everyone else's on a cross-reader gallery with the default floors.
fn held_out(cohort: &common::Cohort, subject: &str, spec: GallerySpec, fit: Fit) -> Result<Scorecard, VerdictError> {
  let readings = &cohort.readings;
  let index = readings
    .subject_index(subject)
    .ok_or_else(|| VerdictError::Readings(format!("no {subject}")))?;
  let gallery = Gallery::cross_reader(spec, readings, &readings.rows_of(index), &readings.all_rows())?;
  let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
  let context = ScoringContext {
    dataset: "synthetic".into(),
    fit,
    ..ScoringContext::default()
  };
  let floors = FloorSpec::defaults(&FloorInputs::default());

  evaluate(
    &gallery,
    readings,
    &cosine,
    &floors,
    &FloorInputs::default(),
    &context,
    &Cancel::new(),
  )
}

#[test]
fn a_trial_gallery_scores_class_labels_as_stimuli() -> TestResult {
  let cohort = trial_cohort(3, 5, 4, 0.3)?;
  let card = held_out(&cohort, "P00", GallerySpec::CrossReader, Fit::None)?;
  let top1 = card.metric(MetricName::Top(1)).ok_or("top-1")?;

  // 20 trials of P00, each against the 40 trials of P01 and P02, 8 of which share its class.
  assert_eq!(top1.basis.denominator, 20);
  assert_eq!(top1.basis.candidates.mean, 40.0);
  assert!((top1.chance - 0.2).abs() < 1e-15);
  assert!(top1.value > 0.9, "a planted class signal: {}", top1.value);
  assert!(top1.p.is_some_and(|p| p < 1e-10));

  // No trial has a word count nor a position, so every length floor and the position floor tie all candidates and
  // score exactly chance.
  assert_eq!(top1.floors.len(), 4);

  for outcome in &top1.floors {
    assert!((outcome.value - top1.chance).abs() < 1e-12, "{outcome}");
    assert!(outcome.cleared, "{outcome}");
  }

  Ok(())
}

#[test]
fn a_reading_gallery_bins_stimulus_lengths_so_a_readers_own_count_never_loses_the_truth() -> TestResult {
  // The last subject reads sentence 0 as two words longer than everyone else; the bins take each stimulus's median.
  let cohort = reading_cohort(4, 12, 0.5)?;

  for (spec, excluded) in [
    (GallerySpec::CrossReader, 0),
    (GallerySpec::CrossReaderLengthBand { tol: 0 }, 0),
    (GallerySpec::CrossReaderLengthBand { tol: 1 }, 0),
    (GallerySpec::CrossReaderLengthBand { tol: 2 }, 0),
  ] {
    let card = held_out(&cohort, "Z03", spec, Fit::None)?;
    let percentile = card.metric(MetricName::RankPercentile).ok_or("rank percentile")?;
    let queries = percentile.basis.queries;

    assert_eq!(queries.excluded_no_positive, excluded, "{spec}");
    assert_eq!(queries.scored + excluded, 12, "{spec}: excluded, never scored zero");
    assert_eq!(percentile.basis.denominator, queries.scored);
  }

  Ok(())
}

#[test]
fn a_gallery_with_no_answerable_query_is_an_error() -> TestResult {
  let readings = Readings::new(ReadingColumns {
    subjects: vec!["A".into()],
    tasks: vec!["read".into()],
    subject: vec![0, 0],
    task: vec![0, 0],
    stimulus: vec![5, 6],
    length: vec![3, 4],
    recording: None,
  })?;

  // Neither query's text is in the gallery.
  let gallery = Gallery::text(GallerySpec::Text, &readings, &[0, 1], &[7, 8], &[3.0, 4.0])?;
  let scores = Precomputed::new(vec![0.0; 4], 2)?;
  let result = rank(&gallery, &scores, &[1], &Cancel::new());

  assert!(matches!(
    result,
    Err(VerdictError::NothingScored { total: 2, excluded: 2 })
  ));

  Ok(())
}

#[test]
fn a_text_gallery_ranks_a_precomputed_matrix_with_ties_in_expectation() -> TestResult {
  let readings = Readings::new(ReadingColumns {
    subjects: vec!["A".into()],
    tasks: vec!["read".into()],
    subject: vec![0; 3],
    task: vec![0; 3],
    stimulus: vec![1, 2, 9],
    length: vec![0; 3],
    recording: None,
  })?;
  let gallery = Gallery::text(GallerySpec::Text, &readings, &[0, 1, 2], &[1, 2, 3, 4], &[f64::NAN; 4])?;

  // Query 0: its text ties with two others at the top. Query 1: its text is second. Query 2: text 9 is absent.
  let scores = Precomputed::new(vec![0.7, 0.7, 0.1, 0.7, 0.9, 0.5, 0.2, 0.1, 0.3, 0.3, 0.3, 0.3], 4)?;
  ScoreSource::check(&scores, &gallery)?;
  let ranking = rank(&gallery, &scores, &[1, 2], &Cancel::new())?;

  assert_eq!(ranking.scored(), 2);
  assert_eq!(ranking.excluded_no_positive, 1);
  assert_eq!(
    ranking.rank,
    vec![2.0, 2.0],
    "(3 + 1) / 2 in a block of three; plainly second"
  );
  assert!((ranking.reciprocal[0] - (1.0 + 0.5 + 1.0 / 3.0) / 3.0).abs() < 1e-15);
  assert_eq!(ranking.hits(1), Some(&[1.0 / 3.0, 0.0][..]));
  assert_eq!(ranking.hits(2), Some(&[2.0 / 3.0, 1.0][..]));
  assert_eq!(ranking.chance.rank_percentile, vec![0.5, 0.5]);

  Ok(())
}

#[test]
fn a_fit_that_saw_a_scored_query_or_a_held_out_subject_is_refused() -> TestResult {
  let cohort = trial_cohort(3, 2, 2, 0.3)?;
  let held_out_row = cohort.readings.rows_of(0)[0];
  let train: Vec<usize> = cohort.readings.rows_except(0);

  let leak = held_out(
    &cohort,
    "P00",
    GallerySpec::CrossReader,
    Fit::TrainSplit {
      rows: vec![held_out_row],
    },
  );
  assert!(matches!(leak, Err(VerdictError::FitSawQueries(_))));

  let enrolled_query = held_out(
    &cohort,
    "P00",
    GallerySpec::CrossReader,
    Fit::Enrollment {
      rows: vec![held_out_row],
    },
  );
  assert!(
    matches!(enrolled_query, Err(VerdictError::FitSawQueries(_))),
    "an enrollment never includes a scored query"
  );

  let honest = held_out(
    &cohort,
    "P00",
    GallerySpec::CrossReader,
    Fit::TrainSplit { rows: train.clone() },
  )?;
  let top1 = honest.metric(MetricName::Top(1)).ok_or("top-1")?;
  assert!(
    top1
      .to_string()
      .contains(&format!("train split of {} readings", train.len()))
  );

  Ok(())
}

#[test]
fn scorecards_print_their_basis_and_round_trip_through_json() -> TestResult {
  let cohort = reading_cohort(3, 10, 0.5)?;
  let card = held_out(&cohort, "Z01", GallerySpec::CrossReaderLengthBand { tol: 1 }, Fit::None)?;
  let text = card.to_string();

  for part in [
    "top-1",
    "top-5",
    "top-10",
    "MRR",
    "rank percentile",
    "chance",
    "95% CI",
    "synthetic",
    "denominator",
    "length +-0",
  ] {
    assert!(text.contains(part), "the scorecard prints `{part}`:\n{text}");
  }

  let json = serde_json::to_string(&card)?;
  let back: Scorecard = serde_json::from_str(&json)?;
  assert_eq!(back, card);

  Ok(())
}

#[test]
fn a_scorecard_refuses_a_floor_ranked_on_other_queries() -> TestResult {
  let cohort = trial_cohort(3, 3, 2, 0.3)?;
  let readings = &cohort.readings;
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReader,
    readings,
    &readings.rows_of(0),
    &readings.all_rows(),
  )?;
  let other = Gallery::cross_reader(
    GallerySpec::CrossReader,
    readings,
    &readings.rows_of(1),
    &readings.all_rows(),
  )?;
  let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
  let elsewhere = Cosine::new(&other, &cohort.embeddings, &cohort.embeddings)?;
  let cancel = Cancel::new();

  let ranking = rank(&gallery, &cosine, &the_verdict::KS, &cancel)?;
  let unpaired = rank(&other, &elsewhere, &the_verdict::KS, &cancel)?;
  let floors = [(FloorSpec::Length { tol: 0 }, unpaired)];

  let result = scorecard(
    &gallery,
    readings,
    &ranking,
    &floors,
    &ScoringContext::default(),
    &Cancel::new(),
  );
  assert!(matches!(result, Err(VerdictError::Unpaired(_))));

  Ok(())
}

#[test]
fn a_loso_sweep_summarises_every_fold() -> TestResult {
  let cohort = trial_cohort(4, 4, 3, 0.4)?;
  let folds = ["P00", "P01", "P02", "P03"]
    .into_iter()
    .map(|subject| held_out(&cohort, subject, GallerySpec::CrossReader, Fit::None))
    .collect::<Result<Vec<_>, _>>()?;

  let summary = LosoSummary::from_folds(&folds)?;
  let top1 = summary
    .spreads
    .iter()
    .find(|spread| spread.name == MetricName::Top(1))
    .ok_or("top-1")?;

  assert_eq!(summary.folds, 4);
  assert_eq!(summary.spreads.len(), 5);
  assert_eq!(summary.top1_above_chance, 4);
  assert_eq!(top1.folds, 4);
  assert!(top1.min <= top1.mean && top1.mean <= top1.max);
  assert!(top1.sd.is_finite());
  assert_eq!(summary.per_fold.len(), 4);
  assert_eq!(
    summary.denominator,
    summary.per_fold.iter().map(|fold| fold.queries.scored).sum::<usize>()
  );

  let text = summary.to_string();
  assert!(
    text.contains("4 folds of synthetic on a cross-reader gallery"),
    "{text}"
  );
  assert!(text.contains("model fit: undeclared"), "{text}");

  Ok(())
}

#[test]
fn cancelling_stops_a_ranking() -> TestResult {
  let cohort = trial_cohort(2, 3, 2, 0.3)?;
  let readings = &cohort.readings;
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReader,
    readings,
    &readings.rows_of(0),
    &readings.all_rows(),
  )?;
  let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
  let cancel = Cancel::new();
  cancel.cancel();

  assert!(matches!(
    rank(&gallery, &cosine, &[1], &cancel),
    Err(VerdictError::Cancelled)
  ));

  Ok(())
}

#[test]
fn a_cancelled_scorecard_stops_in_its_bootstrap_and_returns_the_typed_error() -> TestResult {
  let cohort = trial_cohort(3, 4, 3, 0.4)?;
  let readings = &cohort.readings;
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReader,
    readings,
    &readings.rows_of(0),
    &readings.all_rows(),
  )?;
  let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
  let ranking = rank(&gallery, &cosine, &the_verdict::KS, &Cancel::new())?;

  let cancel = Cancel::new();
  cancel.cancel();

  let result = scorecard(&gallery, readings, &ranking, &[], &ScoringContext::default(), &cancel);

  assert!(matches!(result, Err(VerdictError::Cancelled)));

  Ok(())
}
