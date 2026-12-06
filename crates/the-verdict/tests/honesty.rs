//! What a number must not hide: the model's declared training set, non-finite embeddings, a floor's own fit, folds
//! averaged across bases, the intervals a scorecard draws in one pass, a chance a scorer without stimulus content
//! cannot beat, and a presentation order every subject shared.

mod common;
#[path = "honesty/presentation.rs"]
mod presentation;
#[path = "honesty/strata.rs"]
mod strata;

use common::fold::TestResult;
use common::{reading_cohort, trial_cohort};
use the_store::Cancel;
use the_verdict::{
  Bootstrap, Cosine, EmbeddingSide, Embeddings, Fit, FitBasis, FloorInputs, FloorSpec, Gallery, GallerySpec, KS,
  LosoSummary, MetricName, ModelFit, NamedFeatures, Scorecard, ScoringContext, VerdictError, bootstrap_interval,
  evaluate, floor_ranking, paired_bootstrap_interval, rank, scorecard,
};

/// Scores `subject` of `cohort` against everyone on `spec` with the default floors, under `context`.
fn held_out(
  cohort: &common::Cohort,
  subject: &str,
  spec: GallerySpec,
  context: &ScoringContext,
) -> Result<Scorecard, VerdictError> {
  let readings = &cohort.readings;
  let index = readings
    .subject_index(subject)
    .ok_or_else(|| VerdictError::Readings(format!("no {subject}")))?;
  let gallery = Gallery::cross_reader(spec, readings, &readings.rows_of(index), &readings.all_rows())?;
  let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
  let floors = FloorSpec::defaults(&FloorInputs::default());

  evaluate(
    &gallery,
    readings,
    &cosine,
    &floors,
    &FloorInputs::default(),
    context,
    &Cancel::new(),
  )
}

#[test]
fn a_model_declared_trained_on_the_held_out_subject_is_refused() -> TestResult {
  let cohort = trial_cohort(3, 4, 2, 0.4)?;
  let leaked = ScoringContext {
    model: ModelFit::declared(["P00", "P01"]),
    ..ScoringContext::default()
  };
  let honest = ScoringContext {
    model: ModelFit::declared(["P01", "P02"]),
    ..ScoringContext::default()
  };

  let refused = held_out(&cohort, "P00", GallerySpec::CrossReader, &leaked);
  let card = held_out(&cohort, "P00", GallerySpec::CrossReader, &honest)?;
  let top1 = card.metric(MetricName::Top(1)).ok_or("top-1")?;

  assert!(matches!(refused, Err(VerdictError::FitSawQueries(_))), "{refused:?}");
  assert_eq!(top1.basis.model, ModelFit::declared(["P01", "P02"]));
  assert!(top1.to_string().contains("model fit: trained on 2 subjects (P01, P02)"));

  Ok(())
}

#[test]
fn an_undeclared_model_fit_prints_loudly_with_every_number() -> TestResult {
  let cohort = trial_cohort(2, 3, 2, 0.4)?;
  let card = held_out(&cohort, "P00", GallerySpec::CrossReader, &ScoringContext::default())?;

  for metric in &card.metrics {
    assert_eq!(metric.basis.model, ModelFit::Undeclared);
    assert!(
      metric.to_string().contains("model fit: undeclared (WARNING"),
      "{metric}"
    );
  }

  Ok(())
}

#[test]
fn a_non_finite_embedding_is_refused_unless_dropped_and_counted() -> TestResult {
  let cohort = trial_cohort(2, 3, 2, 0.4)?;
  let readings = &cohort.readings;
  let mut values = cohort.embeddings.as_slice().to_vec();

  // Reading 0 is a query (subject P00), reading 7 a candidate (subject P01).
  values[0] = f64::NAN;
  values[7 * cohort.embeddings.dim()] = f64::INFINITY;
  let broken = Embeddings::new(values, cohort.embeddings.dim())?;
  assert_eq!(broken.non_finite_rows(), vec![0, 7]);

  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReader,
    readings,
    &readings.rows_of(0),
    &readings.all_rows(),
  )?;
  let refused = Cosine::new(&gallery, &broken, &broken);
  assert!(
    matches!(
      refused,
      Err(VerdictError::NonFinite {
        side: EmbeddingSide::Query,
        count: 1,
        first: 0
      })
    ),
    "{refused:?}"
  );

  let kept = gallery.without_non_finite(&broken, &broken)?;
  let cosine = Cosine::new(&kept, &broken, &broken)?;
  let context = ScoringContext {
    dataset: "synthetic".into(),
    ..ScoringContext::default()
  };
  let card = evaluate(
    &kept,
    readings,
    &cosine,
    &[],
    &FloorInputs::default(),
    &context,
    &Cancel::new(),
  )?;
  let top1 = card.metric(MetricName::Top(1)).ok_or("top-1")?;

  assert_eq!(top1.basis.queries.non_finite, 1);
  assert_eq!(
    top1.basis.non_finite_candidates, 2,
    "row 0 is a candidate as well as a query"
  );
  assert_eq!(top1.basis.queries.total, gallery.query_count() - 1);
  assert_ne!(kept.key(), gallery.key());
  assert!(
    top1
      .to_string()
      .contains("dropped for non-finite embeddings: 1 queries, 2 candidates")
  );

  Ok(())
}

#[test]
fn a_features_floor_fitted_on_the_queries_is_refused_and_its_fit_is_recorded() -> TestResult {
  let cohort = reading_cohort(3, 10, 0.4)?;
  let readings = &cohort.readings;
  let queries = readings.rows_of(0);
  let gallery = Gallery::cross_reader(GallerySpec::CrossReader, readings, &queries[..5], &readings.all_rows())?;
  let inputs = FloorInputs {
    pieces: None,
    features: vec![NamedFeatures {
      name: "gaze".into(),
      values: &cohort.embeddings,
      targets: None,
    }],
  };
  let spec = FloorSpec::Features { name: "gaze".into() };
  let cancel = Cancel::new();

  let train: Vec<usize> = readings.rows_of(1).into_iter().chain(readings.rows_of(2)).collect();
  let saw_a_query = Fit::TrainSplit {
    rows: [&train[..], &queries[..1]].concat(),
  };
  // Row `queries[7]` is not queried here, but it is a gallery reading of the held-out subject.
  let saw_the_subject = Fit::TrainSplit {
    rows: [&train[..], &queries[7..8]].concat(),
  };

  for leak in [saw_a_query, saw_the_subject] {
    let refused = floor_ranking(&spec, &gallery, &inputs, &leak, &cancel);
    assert!(matches!(refused, Err(VerdictError::FitSawQueries(_))), "{refused:?}");
  }

  let fit = Fit::TrainSplit { rows: train.clone() };
  let context = ScoringContext {
    fit: fit.clone(),
    ..ScoringContext::default()
  };
  let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
  let card = evaluate(
    &gallery,
    readings,
    &cosine,
    &[FloorSpec::Length { tol: 0 }, spec.clone()],
    &inputs,
    &context,
    &cancel,
  )?;
  let top1 = card.metric(MetricName::Top(1)).ok_or("top-1")?;

  assert_eq!(top1.floors[0].fit, FitBasis::None);
  assert_eq!(top1.floors[1].fit, FitBasis::TrainSplit { rows: train.len() });

  // A features floor ranking handed to a scoring that fitted nothing is refused.
  let ranking = rank(&gallery, &cosine, &KS, &cancel)?;
  let floor = floor_ranking(&spec, &gallery, &inputs, &fit, &cancel)?;
  let unfitted = scorecard(
    &gallery,
    readings,
    &ranking,
    &[(spec, floor)],
    &ScoringContext::default(),
    &cancel,
  );
  assert!(matches!(unfitted, Err(VerdictError::Floor { .. })), "{unfitted:?}");

  Ok(())
}

#[test]
fn a_loso_summary_carries_its_basis_and_refuses_mixed_folds() -> TestResult {
  let cohort = reading_cohort(3, 8, 0.4)?;
  let context = ScoringContext {
    dataset: "trials".into(),
    ..ScoringContext::default()
  };
  let fold = |subject: &str, spec: GallerySpec, context: &ScoringContext| held_out(&cohort, subject, spec, context);

  let folds = vec![
    fold("Z00", GallerySpec::CrossReader, &context)?,
    fold("Z01", GallerySpec::CrossReader, &context)?,
  ];
  let summary = LosoSummary::from_folds(&folds)?;
  let text = summary.to_string();

  assert_eq!(summary.dataset, "trials");
  assert_eq!(summary.gallery, GallerySpec::CrossReader);
  assert_eq!(summary.per_fold[1].gallery_key, folds[1].metrics[0].basis.gallery_key);
  assert_eq!(summary.denominator, 16);
  assert!(text.contains("2 folds of trials on a cross-reader gallery"), "{text}");
  assert!(text.contains("16 scored queries in all"), "{text}");
  assert!(text.contains("fold 1: key"), "{text}");

  let other_dataset = ScoringContext {
    dataset: "elsewhere".into(),
    ..ScoringContext::default()
  };
  let declared = ScoringContext {
    dataset: "trials".into(),
    model: ModelFit::declared(["Z02"]),
    ..ScoringContext::default()
  };
  let mixtures = [
    fold("Z01", GallerySpec::CrossReader, &other_dataset)?,
    fold("Z01", GallerySpec::CrossReaderLengthBand { tol: 0 }, &context)?,
    fold("Z01", GallerySpec::CrossReader, &declared)?,
  ];

  for mixed in mixtures {
    let result = LosoSummary::from_folds(&[folds[0].clone(), mixed]);
    assert!(matches!(result, Err(VerdictError::MixedFolds(_))), "{result:?}");
  }

  Ok(())
}

#[test]
fn a_scorecard_draws_once_and_matches_each_interval_drawn_alone() -> TestResult {
  let cohort = reading_cohort(3, 12, 0.6)?;
  let context = ScoringContext {
    bootstrap: Bootstrap {
      resamples: 500,
      ..Bootstrap::default()
    },
    ..ScoringContext::default()
  };
  let card = held_out(&cohort, "Z00", GallerySpec::CrossReader, &context)?;
  let readings = &cohort.readings;
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReader,
    readings,
    &readings.rows_of(0),
    &readings.all_rows(),
  )?;
  let cancel = Cancel::new();
  let floor = floor_ranking(
    &FloorSpec::Length { tol: 1 },
    &gallery,
    &FloorInputs::default(),
    &Fit::None,
    &cancel,
  )?;

  let mrr = card.metric(MetricName::Mrr).ok_or("MRR")?;
  let alone = bootstrap_interval(&card.per_query.reciprocal, &context.bootstrap, &cancel)?;
  let paired = paired_bootstrap_interval(
    &card.per_query.reciprocal,
    &floor.reciprocal,
    &context.bootstrap,
    &cancel,
  )?;

  assert_eq!(mrr.ci, alone);
  assert_eq!(mrr.floors[1].floor, FloorSpec::Length { tol: 1 });
  assert_eq!(mrr.floors[1].difference, paired);

  Ok(())
}
