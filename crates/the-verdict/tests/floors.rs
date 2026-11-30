//! The floors beside a score: the defaults each gallery lists, the map from features to texts fitted on the train
//! split, and the ridge solve behind it.

mod common;

use common::fold::TestResult;
use common::text::text_case;
use common::{close, on_pool};
use the_store::Cancel;
use the_verdict::{
  Bootstrap, Cosine, DEFAULT_RIDGE, Embeddings, Fit, FloorInputs, FloorSpec, Gallery, GallerySpec, MetricName,
  ModelFit, NamedFeatures, PieceCounts, ScoringContext, Stream, TextTargets, VerdictError, evaluate, floor_ranking,
  ridge_map,
};

#[test]
fn a_card_scored_without_features_has_the_floors_it_had() {
  let length = |tols: &[u32]| -> Vec<FloorSpec> { tols.iter().map(|&tol| FloorSpec::Length { tol }).collect() };
  let and_position = |mut floors: Vec<FloorSpec>| {
    floors.push(FloorSpec::Position);
    floors
  };
  let none = FloorInputs::default();

  // Reader galleries add the presentation position; a bin of 2 tol + 1 words drops only the length floors of a
  // tolerance that reaches across it (2 tol + 1 or more), and a bin of one length drops them all.
  assert_eq!(
    FloorSpec::defaults_for(GallerySpec::CrossReader, &none),
    and_position(length(&[0, 1, 2]))
  );
  assert_eq!(FloorSpec::defaults_for(GallerySpec::Text, &none), length(&[0, 1, 2]));
  assert_eq!(
    FloorSpec::defaults_for(GallerySpec::CrossReaderLengthBand { tol: 1 }, &none),
    and_position(length(&[0, 1, 2]))
  );
  assert_eq!(
    FloorSpec::defaults_for(GallerySpec::CrossReaderLengthBand { tol: 0 }, &none),
    and_position(Vec::new())
  );
  assert_eq!(
    FloorSpec::defaults_for(GallerySpec::TextLengthBand { tol: 2 }, &none),
    length(&[0, 1, 2])
  );

  let pieces = PieceCounts::default();
  let signatures = FloorInputs {
    pieces: Some(&pieces),
    features: Vec::new(),
  };

  assert_eq!(
    FloorSpec::defaults(&signatures).len(),
    7,
    "length 0 to 2, the position and three signatures"
  );
}

#[test]
fn the_features_to_text_floor_ranks_texts_by_a_map_fitted_on_the_train_split() -> TestResult {
  let case = text_case(0.05)?;
  let readings = &case.readings;
  let inputs = FloorInputs {
    pieces: None,
    features: vec![NamedFeatures {
      name: "gaze".into(),
      values: &case.features,
      targets: Some(TextTargets {
        readings,
        texts: &case.texts,
      }),
    }],
  };
  let spec = FloorSpec::FeaturesToText {
    name: "gaze".into(),
    ridge: DEFAULT_RIDGE,
  };
  let lengths = Gallery::text_lengths(readings, &case.texts.ids);
  let gallery = Gallery::text(
    GallerySpec::Text,
    readings,
    &readings.rows_of(0),
    &case.texts.ids,
    &lengths,
  )?;
  let train: Vec<usize> = readings.rows_of(1).into_iter().chain(readings.rows_of(2)).collect();
  let fit = Fit::TrainSplit { rows: train };

  let ranking = floor_ranking(&spec, &gallery, &inputs, &fit, &Cancel::new())?;
  let hits = ranking.hits(1).ok_or("top-1")?;

  // Features that are their text plus noise of width 0.05: the map finds every text.
  assert!(hits.iter().all(|&hit| (hit - 1.0).abs() < f64::EPSILON));

  // The floor runs through a scorecard like any other, recording what it was fitted on.
  let cosine = Cosine::new(&gallery, &case.features, &case.texts.vectors)?;
  let context = ScoringContext {
    fit: fit.clone(),
    model: ModelFit::declared(["Z01", "Z02"]),
    bootstrap: Bootstrap {
      resamples: 100,
      ..Bootstrap::default()
    },
    ..ScoringContext::default()
  };
  let card = evaluate(
    &gallery,
    readings,
    &cosine,
    std::slice::from_ref(&spec),
    &inputs,
    &context,
    &Cancel::new(),
  )?;
  let top1 = card.metric(MetricName::Top(1)).ok_or("top-1")?;

  assert_eq!(top1.floors[0].floor, spec);
  assert_eq!(top1.floors[0].fit, fit.basis());

  Ok(())
}

#[test]
fn a_text_card_scored_with_features_but_no_targets_leaves_out_their_text_floor_and_scores() -> TestResult {
  let case = text_case(0.05)?;
  let readings = &case.readings;
  let inputs = FloorInputs {
    pieces: None,
    features: vec![NamedFeatures {
      name: "gaze".into(),
      values: &case.features,
      targets: None,
    }],
  };
  let lengths = Gallery::text_lengths(readings, &case.texts.ids);
  let gallery = Gallery::text(
    GallerySpec::Text,
    readings,
    &readings.rows_of(0),
    &case.texts.ids,
    &lengths,
  )?;
  let floors = FloorSpec::defaults_for(gallery.spec(), &inputs);

  assert!(
    !floors
      .iter()
      .any(|floor| matches!(floor, FloorSpec::FeaturesToText { .. })),
    "no targets, no features-to-text floor: {floors:?}"
  );

  let train: Vec<usize> = readings.rows_of(1).into_iter().chain(readings.rows_of(2)).collect();
  let cosine = Cosine::new(&gallery, &case.features, &case.texts.vectors)?;
  let context = ScoringContext {
    fit: Fit::TrainSplit { rows: train },
    model: ModelFit::declared(["Z01", "Z02"]),
    bootstrap: Bootstrap {
      resamples: 50,
      ..Bootstrap::default()
    },
    ..ScoringContext::default()
  };
  let card = evaluate(&gallery, readings, &cosine, &floors, &inputs, &context, &Cancel::new())?;
  let top1 = card.metric(MetricName::Top(1)).ok_or("top-1")?;

  assert_eq!(
    top1.floors.iter().map(|floor| floor.floor.clone()).collect::<Vec<_>>(),
    floors,
    "the card holds every listed floor and scores"
  );

  Ok(())
}

#[test]
fn the_ridge_solve_equals_a_case_worked_by_hand() -> TestResult {
  // F = [[1, 0], [0, 1], [1, 1]], T = [[1, 2], [2, 0], [3, 1]], ridge 1:
  //   F^T F + I = [[3, 1], [1, 3]], F^T T = [[4, 3], [5, 1]], (F^T F + I)^-1 = [[3, -1], [-1, 3]] / 8,
  //   W = [[7, 8], [11, 0]] / 8.
  let features = Embeddings::new(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 2)?;
  let targets = Embeddings::new(vec![1.0, 2.0, 2.0, 0.0, 3.0, 1.0], 2)?;

  let map = ridge_map(&features, &targets, 1.0)?;

  // Two square roots and a few divisions of numbers below 8: the solve rounds within a few units of 1e-16.
  for (found, want) in map.as_slice().iter().zip([7.0 / 8.0, 1.0, 11.0 / 8.0, 0.0]) {
    close(*found, want, 1e-12, "W");
  }

  // Without a ridge, two features that are one column twice do not span their space and are refused.
  let twins = Embeddings::new(vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0], 2)?;
  let single = Embeddings::new(vec![1.0, 2.0, 3.0], 1)?;
  assert!(matches!(ridge_map(&twins, &single, 0.0), Err(VerdictError::Shape(_))));

  Ok(())
}

#[test]
fn the_ridge_solve_is_the_same_at_one_thread_and_at_all_cores() -> TestResult {
  let mut draw = Stream::new(77, 0);
  let features = Embeddings::new((0..400 * 48).map(|_| draw.unit() - 0.5).collect(), 48)?;
  let targets = Embeddings::new((0..400 * 5).map(|_| draw.unit() - 0.5).collect(), 5)?;
  let cores = std::thread::available_parallelism().map_or(4, usize::from).max(2);

  let one = on_pool(1, || ridge_map(&features, &targets, 0.5))?;
  let all = on_pool(cores, || ridge_map(&features, &targets, 0.5))?;

  assert!(
    one
      .as_slice()
      .iter()
      .zip(all.as_slice())
      .all(|(a, b)| a.to_bits() == b.to_bits()),
    "the same bits on 1 and {cores} threads"
  );

  // The floor built on it ranks the same too.
  let case = text_case(0.4)?;
  let readings = &case.readings;
  let inputs = FloorInputs {
    pieces: None,
    features: vec![NamedFeatures {
      name: "gaze".into(),
      values: &case.features,
      targets: Some(TextTargets {
        readings,
        texts: &case.texts,
      }),
    }],
  };
  let spec = FloorSpec::FeaturesToText {
    name: "gaze".into(),
    ridge: DEFAULT_RIDGE,
  };
  let lengths = Gallery::text_lengths(readings, &case.texts.ids);
  let gallery = Gallery::text(
    GallerySpec::Text,
    readings,
    &readings.rows_of(0),
    &case.texts.ids,
    &lengths,
  )?;
  let fit = Fit::TrainSplit {
    rows: readings.rows_of(1).into_iter().chain(readings.rows_of(2)).collect(),
  };
  let rank = || floor_ranking(&spec, &gallery, &inputs, &fit, &Cancel::new());

  assert_eq!(on_pool(1, rank)?, on_pool(cores, rank)?);

  Ok(())
}
