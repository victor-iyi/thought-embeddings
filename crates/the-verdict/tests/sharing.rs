//! Scoring shares and bounds what it holds: a score source of another shape is refused, the score memory budget never
//! changes a ranking, one normalised archive serves every fold, and floors that cannot tell candidates apart are named.

mod common;

use common::fold::TestResult;
use common::{on_pool, reading_cohort};
use the_store::Cancel;
use the_verdict::{
  Cosine, EmbeddingSide, Embeddings, Fit, FloorInputs, FloorSpec, Gallery, GallerySpec, KS, Normalised, Precomputed,
  ReadingColumns, Readings, VerdictError, floor_ranking, rank, rank_with_budget,
};

/// Subject A reads texts 1 and 2 and one unlabelled row; subject B reads texts 1 and 2.
fn readers() -> Result<Readings, VerdictError> {
  Readings::new(ReadingColumns {
    subjects: vec!["A".into(), "B".into()],
    tasks: vec!["read".into()],
    subject: vec![0, 0, 0, 1, 1],
    task: vec![0; 5],
    stimulus: vec![1, 2, 0, 1, 2],
    length: vec![0; 5],
    recording: None,
  })
}

#[test]
fn a_score_matrix_of_another_shape_is_refused_not_misaligned() -> TestResult {
  let readings = readers()?;

  // The unlabelled row is dropped from the queries, so the gallery has 2 queries although 3 rows were offered.
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReader,
    &readings,
    &readings.rows_of(0),
    &readings.all_rows(),
  )?;
  assert_eq!((gallery.query_count(), gallery.universe_len()), (2, 5));

  let one_row_per_offered_row = Precomputed::new(vec![0.5; 3 * 5], 5)?;
  let too_few_columns = Precomputed::new(vec![0.5; 2 * 4], 4)?;
  let right = Precomputed::new(vec![0.5; 2 * 5], 5)?;

  for wrong in [&one_row_per_offered_row, &too_few_columns] {
    let refused = rank(&gallery, wrong, &KS, &Cancel::new());

    assert!(matches!(refused, Err(VerdictError::Shape(_))), "{refused:?}");
  }

  assert!(rank(&gallery, &right, &KS, &Cancel::new()).is_ok());

  Ok(())
}

#[test]
fn a_cosine_made_for_another_gallery_is_refused() -> TestResult {
  let readings = readers()?;
  let embeddings = Embeddings::new(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 1.0], 2)?;

  let both = Gallery::cross_reader(
    GallerySpec::CrossReader,
    &readings,
    &readings.rows_of(0),
    &readings.all_rows(),
  )?;
  let one = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &[0], &readings.all_rows())?;
  let cosine = Cosine::new(&one, &embeddings, &embeddings)?;

  let refused = rank(&both, &cosine, &KS, &Cancel::new());

  assert!(matches!(refused, Err(VerdictError::Shape(_))), "{refused:?}");

  Ok(())
}

#[test]
fn the_score_budget_changes_no_ranking_on_any_thread_count() -> TestResult {
  let cohort = reading_cohort(4, 60, 0.4)?;
  let readings = &cohort.readings;
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReaderLengthBand { tol: 1 },
    readings,
    &readings.rows_of(0),
    &readings.all_rows(),
  )?;
  let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
  let universe_bytes = gallery.universe_len() * size_of::<f64>();

  let reference = rank(&gallery, &cosine, &KS, &Cancel::new())?;

  // One row per task, a few rows per task, and more than the default block.
  for threads in [1, 3] {
    for budget in [1, universe_bytes * 3 * threads, universe_bytes * 500 * threads] {
      let tight = on_pool(threads, || {
        rank_with_budget(&gallery, &cosine, &KS, &Cancel::new(), budget)
      })?;

      assert_eq!(tight, reference, "{threads} threads, a budget of {budget} bytes");
    }
  }

  Ok(())
}

#[test]
fn a_cancelled_ranking_stops_before_scoring() -> TestResult {
  let cohort = reading_cohort(3, 20, 0.4)?;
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
    rank(&gallery, &cosine, &KS, &cancel),
    Err(VerdictError::Cancelled)
  ));

  Ok(())
}

#[test]
fn a_shared_normalised_archive_scores_every_fold_as_a_fresh_cosine_does() -> TestResult {
  let cohort = reading_cohort(4, 30, 0.4)?;
  let readings = &cohort.readings;
  let shared = Normalised::new(cohort.embeddings.clone());

  for subject in 0..4 {
    let queries = readings.rows_of(subject);

    // A universe of every reading (shared as is) and of all but the first sentences (gathered from the shared rows).
    for universe in [readings.all_rows(), readings.all_rows().split_off(10)] {
      let gallery = Gallery::cross_reader(GallerySpec::CrossReader, readings, &queries, &universe)?;
      let fresh = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
      let reused = Cosine::from_normalised(&gallery, &shared, &shared)?;

      assert_eq!(
        rank(&gallery, &fresh, &KS, &Cancel::new())?,
        rank(&gallery, &reused, &KS, &Cancel::new())?,
        "subject {subject}, {} candidates",
        universe.len()
      );
    }
  }

  Ok(())
}

#[test]
fn a_non_finite_row_is_refused_only_where_a_gallery_uses_it() -> TestResult {
  let readings = readers()?;
  let mut values = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 1.0];
  values[6] = f64::NAN;

  let broken = Embeddings::new(values, 2)?;
  let shared = Normalised::new(broken.clone());

  // Row 3 (subject B's reading of text 1) is a candidate of every subject-A query.
  let uses = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &[0, 1], &readings.all_rows())?;
  let refused = Cosine::from_normalised(&uses, &shared, &shared);

  assert!(
    matches!(
      refused,
      Err(VerdictError::NonFinite {
        side: EmbeddingSide::Candidate,
        count: 1,
        first: 3
      })
    ),
    "{refused:?}"
  );
  assert!(matches!(
    Cosine::new(&uses, &broken, &broken),
    Err(VerdictError::NonFinite {
      side: EmbeddingSide::Candidate,
      count: 1,
      first: 3
    })
  ));

  // Without that row nothing is refused, and the shared archive still holds it.
  let skips = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &[0, 1], &[0, 1, 2, 4])?;

  assert!(Cosine::from_normalised(&skips, &shared, &shared).is_ok());

  Ok(())
}

#[test]
fn the_digest_names_the_vectors_the_archive_was_given() -> TestResult {
  let first = Embeddings::new(vec![1.0, 2.0, 3.0, 4.0], 2)?;
  let moved = Embeddings::new(vec![1.0, 2.0, 3.0, 4.5], 2)?;
  let reshaped = Embeddings::new(vec![1.0, 2.0, 3.0, 4.0], 4)?;

  assert_eq!(first.digest(), first.clone().digest());
  assert_eq!(Normalised::new(first.clone()).digest(), first.digest());
  assert_ne!(first.digest(), moved.digest());
  assert_ne!(
    first.digest(),
    reshaped.digest(),
    "the row width is part of the identity"
  );

  Ok(())
}

#[test]
fn a_length_floor_spanning_the_gallery_bin_ties_everything_and_equals_chance() -> TestResult {
  let cohort = reading_cohort(4, 40, 0.4)?;
  let readings = &cohort.readings;
  let band = GallerySpec::CrossReaderLengthBand { tol: 1 };
  let gallery = Gallery::cross_reader(band, readings, &readings.rows_of(0), &readings.all_rows())?;
  let floor = |tol| {
    floor_ranking(
      &FloorSpec::Length { tol },
      &gallery,
      &FloorInputs::default(),
      &Fit::None,
      &Cancel::new(),
    )
  };

  // Bins of 3 words: a tolerance of 3 or more matches every candidate of a bin whatever its lengths, and on these
  // whole-number lengths a tolerance of 2 does too.
  for tol in [2, 3] {
    let ranking = floor(tol)?;

    // A reader query's chance is a mean over its exchangeable stimuli, equal to its value up to rounding.
    let pairs = ranking
      .rank_percentile
      .iter()
      .zip(&ranking.chance.rank_percentile)
      .chain(
        ranking
          .hits(1)
          .unwrap_or(&[])
          .iter()
          .zip(ranking.chance_hits(1).unwrap_or(&[])),
      );

    assert_eq!(
      FloorSpec::Length { tol }.is_vacuous_on(band),
      tol == 3,
      "tolerance {tol}"
    );

    for (value, chance) in pairs {
      assert!(
        (value - chance).abs() < 1e-12,
        "tolerance {tol}: {value} against {chance}"
      );
    }
  }

  let tight = floor(0)?;

  assert!(!FloorSpec::Length { tol: 0 }.is_vacuous_on(band));
  assert!(!FloorSpec::Length { tol: 1 }.is_vacuous_on(band));
  assert!(
    !FloorSpec::Length { tol: 2 }.is_vacuous_on(band),
    "kept: a bin's medians may end in .5"
  );
  assert_ne!(
    tight.rank_percentile, tight.chance.rank_percentile,
    "a tighter floor is informative"
  );
  assert_eq!(
    FloorSpec::defaults_for(band, &FloorInputs::default()),
    vec![
      FloorSpec::Length { tol: 0 },
      FloorSpec::Length { tol: 1 },
      FloorSpec::Length { tol: 2 },
      FloorSpec::Position
    ]
  );
  assert_eq!(
    FloorSpec::defaults_for(GallerySpec::CrossReader, &FloorInputs::default()),
    FloorSpec::defaults(&FloorInputs::default()),
    "a full gallery keeps every floor"
  );

  Ok(())
}

#[test]
fn a_length_floor_narrower_than_the_bin_separates_median_lengths_that_share_it() -> TestResult {
  // Text 2 is read in 5 and 6 words, so its length is the median 5.5: it shares the bin [3, 6) with text 1's 3.
  let readings = Readings::new(ReadingColumns {
    subjects: vec!["A".into(), "B".into()],
    tasks: vec!["read".into()],
    subject: vec![0, 0, 1, 1],
    task: vec![0; 4],
    stimulus: vec![1, 2, 1, 2],
    length: vec![3, 5, 3, 6],
    recording: None,
  })?;
  let band = GallerySpec::CrossReaderLengthBand { tol: 1 };
  let gallery = Gallery::cross_reader(band, &readings, &readings.rows_of(0), &readings.all_rows())?;
  let mut candidates = Vec::new();

  gallery.candidates(0, &mut candidates);
  assert_eq!(candidates, vec![2, 3], "both texts are in the bin");

  // 3 and 5.5 are 2.5 apart: a tolerance of 2 tells them apart, so the floor is not vacuous on the band.
  let floor = floor_ranking(
    &FloorSpec::Length { tol: 2 },
    &gallery,
    &FloorInputs::default(),
    &Fit::None,
    &Cancel::new(),
  )?;

  assert!(!FloorSpec::Length { tol: 2 }.is_vacuous_on(band));
  assert_eq!(floor.hits(1), Some([1.0, 1.0].as_slice()));
  assert_eq!(floor.chance_hits(1), Some([0.5, 0.5].as_slice()));

  Ok(())
}
