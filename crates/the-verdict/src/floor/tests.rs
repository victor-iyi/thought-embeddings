//! Tests of the floors: the length and signature floors equal a brute-force match on a text gallery where every
//! text is a query, and the feature floor standardises on the train split only.

use std::ops::Range;

use the_store::Cancel;

use super::fixture::Cohort;
use super::sources;
use super::*;
use crate::rank::KS;
use crate::stats::as_f64;
use crate::{GallerySpec, ReadingColumns, Readings, ScoreSource};

// The tied-block oracle of the integration tests, written from the ordering law with `std` alone.
#[path = "../../tests/brute_force/block.rs"]
#[expect(
  dead_code,
  reason = "the floors use the binomial form, the floor block and the signatures only"
)]
mod block;

use block::{Block, by_binomials, floor_block, signatures};

/// One reading per text, by one subject, with the given lengths; texts are numbered from 1.
fn one_reading_per_text(lengths: &[u32]) -> Readings {
  let n = lengths.len();
  let readings = Readings::new(ReadingColumns {
    subjects: vec!["S".into()],
    tasks: vec!["read".into()],
    subject: vec![0; n],
    task: vec![0; n],
    stimulus: (1..=n as u64).collect(),
    length: lengths.to_vec(),
    recording: None,
  });

  readings.unwrap_or_else(|error| panic!("{error}"))
}

/// The text gallery of `readings` with every reading a query.
fn every_text(readings: &Readings) -> Gallery {
  let texts: Vec<u64> = (1..=readings.len() as u64).collect();
  let lengths = Gallery::text_lengths(readings, &texts);

  Gallery::text(GallerySpec::Text, readings, &readings.all_rows(), &texts, &lengths)
    .unwrap_or_else(|error| panic!("{error}"))
}

/// Compares a floor's ranking of [`every_text`] with the brute force: query `q` against text `c` scores 1 when
/// `is_match(q, c)`, else 0. When the query's own text matches, nothing ranks ahead and the matched texts tie with
/// it; otherwise every matched text ranks ahead and the unmatched ones tie with it. Returns the values compared.
fn assert_brute_force(ranking: &Ranking, texts: usize, is_match: &dyn Fn(usize, usize) -> bool, what: &str) -> usize {
  let mut compared = 0;
  let close = |found: f64, want: f64, field: &str, query: usize| {
    assert!(
      (found - want).abs() <= 1e-12,
      "{what}, query {query}, {field}: {found} against {want}"
    );
  };

  assert_eq!(ranking.excluded_no_positive, 0, "{what}");
  assert_eq!(ranking.scored(), texts, "{what}");

  for query in 0..texts {
    let matched: Vec<bool> = (0..texts).map(|text| is_match(query, text)).collect();
    let positives: Vec<bool> = (0..texts).map(|text| text == query).collect();
    let Some(block) = floor_block(&matched, &positives) else {
      panic!("{what}: query {query} is its own positive");
    };
    let chance = Block {
      ahead: 0,
      tied: texts,
      positives: 1,
    };
    let (Some(want), Some(chance)) = (by_binomials(block, &KS), by_binomials(chance, &KS)) else {
      panic!("{what}: a block of {texts} fits");
    };
    let spread = as_f64(texts - 1);

    close(ranking.rank[query], want.rank, "rank", query);
    close(ranking.reciprocal[query], want.reciprocal, "reciprocal", query);
    close(
      ranking.rank_percentile[query],
      1.0 - (want.rank - 1.0) / spread,
      "percentile",
      query,
    );
    close(
      ranking.chance.rank_percentile[query],
      1.0 - (chance.rank - 1.0) / spread,
      "chance percentile",
      query,
    );
    compared += 4;

    for (index, cut) in KS.into_iter().enumerate() {
      close(
        ranking.hits(cut).map_or(f64::NAN, |hits| hits[query]),
        want.hits[index],
        "hit",
        query,
      );
      close(
        ranking.chance_hits(cut).map_or(f64::NAN, |hits| hits[query]),
        chance.hits[index],
        "chance hit",
        query,
      );
      compared += 2;
    }
  }

  compared
}

#[test]
fn the_length_floor_on_a_text_gallery_equals_a_brute_force_length_match() -> Result<(), VerdictError> {
  let lengths = [5, 7, 6, 5, 9, 12, 7, 7, 5, 6, 8, 10, 11, 5, 6];
  let readings = one_reading_per_text(&lengths);
  let gallery = every_text(&readings);
  let mut compared = 0;

  for tol in 0..=2 {
    let ranking = floor_ranking(
      &FloorSpec::Length { tol },
      &gallery,
      &FloorInputs::default(),
      &Fit::None,
      &Cancel::new(),
    )?;
    let matches = |query: usize, text: usize| lengths[query].abs_diff(lengths[text]) <= tol;

    compared += assert_brute_force(&ranking, lengths.len(), &matches, &format!("length +-{tol}"));
  }

  println!("compared {compared} values");
  assert!(compared > 0);

  Ok(())
}

#[test]
fn the_signature_floor_on_a_text_gallery_equals_a_brute_force_signature_match() -> Result<(), VerdictError> {
  let table: [[u16; 4]; 8] = [
    [1, 2, 1, 0],
    [2, 1, 1, 0],
    [1, 1, 1, 1],
    [3, 1, 0, 0],
    [1, 2, 1, 0],
    [2, 2, 0, 0],
    [1, 1, 2, 0],
    [4, 0, 0, 0],
  ];
  let readings = one_reading_per_text(&[0; 8]);
  let gallery = every_text(&readings);
  let mut pieces = PieceCounts::default();

  for (stimulus, row) in (1..).zip(&table) {
    pieces.insert(stimulus, row);
  }

  let inputs = FloorInputs {
    pieces: Some(&pieces),
    features: Vec::new(),
  };
  let mut compared = 0;

  // Each signature by its definition, from the table's counts.
  let of_text: Vec<[Vec<u32>; 3]> = table.iter().map(|row| signatures(&row.map(u32::from))).collect();
  let kinds = [SignatureKind::Total, SignatureKind::Multiset, SignatureKind::Profile];

  for (place, kind) in kinds.into_iter().enumerate() {
    let signature = |text: usize| &of_text[text][place];

    let ranking = floor_ranking(
      &FloorSpec::Signature { kind },
      &gallery,
      &inputs,
      &Fit::None,
      &Cancel::new(),
    )?;
    let matches = |query: usize, text: usize| signature(query) == signature(text);

    compared += assert_brute_force(&ranking, table.len(), &matches, &format!("signature {kind}"));
  }

  println!("compared {compared} values");
  assert!(compared > 0);

  Ok(())
}

#[test]
fn unknown_lengths_tie_everything_so_the_length_floor_sits_at_chance() -> Result<(), VerdictError> {
  let readings = one_reading_per_text(&[0; 6]);
  let gallery = every_text(&readings);
  let ranking = floor_ranking(
    &FloorSpec::Length { tol: 2 },
    &gallery,
    &FloorInputs::default(),
    &Fit::None,
    &Cancel::new(),
  )?;

  assert_eq!(ranking.rank_percentile, ranking.chance.rank_percentile);
  assert_eq!(ranking.hits(1), ranking.chance_hits(1));

  Ok(())
}

#[test]
fn a_signature_floor_without_piece_counts_is_refused() {
  let readings = one_reading_per_text(&[3, 4]);
  let gallery = every_text(&readings);
  let spec = FloorSpec::Signature {
    kind: SignatureKind::Total,
  };

  let refused = floor_ranking(&spec, &gallery, &FloorInputs::default(), &Fit::None, &Cancel::new());

  assert!(matches!(refused, Err(VerdictError::Floor { .. })));
}

/// Four readings: A's query (row 0), B's two train readings (rows 1, 2), C's candidate (row 3).
fn feature_readings() -> Readings {
  let readings = Readings::new(ReadingColumns {
    subjects: vec!["A".into(), "B".into(), "C".into()],
    tasks: vec!["read".into()],
    subject: vec![0, 1, 1, 2],
    task: vec![0; 4],
    stimulus: vec![1, 2, 3, 1],
    length: vec![0; 4],
    recording: None,
  });

  readings.unwrap_or_else(|error| panic!("{error}"))
}

#[test]
fn features_are_standardised_on_the_train_rows_and_missing_values_become_zero() -> Result<(), VerdictError> {
  let readings = feature_readings();
  let gallery = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &[0], &readings.all_rows())?;

  // Train rows 1 and 2: dimension 0 has mean 10 and deviation 1, dimension 1 mean 2 and deviation 1.
  let values = Embeddings::new(vec![11.0, f64::NAN, 9.0, 1.0, 11.0, 3.0, 9.0, 5.0], 2)?;
  let source = sources::features(&gallery, &values, &[1, 2])?;
  let mut scores = vec![0.0; gallery.universe_len()];
  source.fill(Range { start: 0, end: 1 }, &mut scores);

  // The query standardises to (1, 0), the candidate to (-1, 3).
  let expected = -1.0 / 10.0_f64.sqrt();
  assert!((scores[3] - expected).abs() < 1e-9, "{} against {expected}", scores[3]);

  Ok(())
}

#[test]
fn the_feature_floor_needs_a_train_split_and_a_reader_gallery() -> Result<(), VerdictError> {
  let readings = feature_readings();
  let values = Embeddings::new(vec![1.0; 8], 2)?;
  let inputs = FloorInputs {
    pieces: None,
    features: vec![NamedFeatures {
      name: "gaze".into(),
      values: &values,
      targets: None,
    }],
  };
  let spec = FloorSpec::Features { name: "gaze".into() };
  let cancel = Cancel::new();

  let readers = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &[0], &readings.all_rows())?;
  let untrained = floor_ranking(&spec, &readers, &inputs, &Fit::None, &cancel);
  assert!(matches!(untrained, Err(VerdictError::Floor { .. })));

  let texts = Gallery::text(GallerySpec::Text, &readings, &[0], &[1, 2, 3], &[f64::NAN; 3])?;
  let on_texts = floor_ranking(&spec, &texts, &inputs, &Fit::TrainSplit { rows: vec![1, 2] }, &cancel);
  assert!(matches!(on_texts, Err(VerdictError::Floor { .. })));

  let trained = floor_ranking(&spec, &readers, &inputs, &Fit::TrainSplit { rows: vec![1, 2] }, &cancel)?;
  assert_eq!(trained.scored(), 1);

  Ok(())
}

#[test]
fn defaults_add_signatures_and_features_when_given() -> Result<(), VerdictError> {
  let pieces = PieceCounts::default();
  let values = Embeddings::new(vec![0.0; 2], 2)?;
  let readings = one_reading_per_text(&[3]);
  let texts = TextVectors {
    ids: vec![1],
    vectors: Embeddings::new(vec![1.0, 0.0], 2)?,
  };
  let gaze = |targets| NamedFeatures {
    name: "gaze".into(),
    values: &values,
    targets,
  };

  // Without text targets a feature set cannot be mapped to texts: only its features floor is listed.
  let untargeted = FloorSpec::defaults(&FloorInputs {
    pieces: Some(&pieces),
    features: vec![gaze(None)],
  });

  // Three lengths, the position, three signatures, then the feature floors.
  assert_eq!(untargeted.len(), 3 + 1 + 3 + 1);
  assert_eq!(untargeted[3], FloorSpec::Position);
  assert_eq!(untargeted[7..], [FloorSpec::Features { name: "gaze".into() }]);

  let floors = FloorSpec::defaults(&FloorInputs {
    pieces: Some(&pieces),
    features: vec![gaze(Some(TextTargets {
      readings: &readings,
      texts: &texts,
    }))],
  });

  // With them, each feature set gives its features floor and its features-to-text floor; `defaults_for` keeps the one
  // that runs on a gallery.
  assert_eq!(floors.len(), 3 + 1 + 3 + 2);
  assert_eq!(
    floors[7..],
    [
      FloorSpec::Features { name: "gaze".into() },
      FloorSpec::FeaturesToText {
        name: "gaze".into(),
        ridge: DEFAULT_RIDGE,
      },
    ]
  );

  Ok(())
}

#[test]
fn a_features_to_text_map_fits_on_the_train_readings_with_a_text_and_refuses_fewer_than_its_features()
-> Result<(), VerdictError> {
  let readings = Readings::new(ReadingColumns {
    subjects: vec!["S".into()],
    tasks: vec!["read".into()],
    subject: vec![0; 5],
    task: vec![0; 5],
    stimulus: vec![1, 0, 2, 3, 0],
    length: vec![4; 5],
    recording: None,
  })?;

  assert_eq!(features_to_text_rows(&readings, &[0, 1, 2, 4], 2), Ok(vec![0, 2]));
  assert_eq!(
    features_to_text_rows(&readings, &[0, 1, 2, 4], 3),
    Err(TooFewTexts { fitted: 2, dim: 3 })
  );

  Ok(())
}

#[test]
fn the_rank_workload_counts_its_candidate_passes() -> Result<(), VerdictError> {
  let cohort = Cohort::small();
  let gallery = cohort.gallery(GallerySpec::CrossReader);
  let inputs = cohort.inputs();
  let floors: Vec<FloorSpec> = FloorSpec::defaults(&inputs).into_iter().take(6).collect();
  let cancel = Cancel::new();
  let passes = std::sync::atomic::AtomicUsize::new(0);

  let cosine = crate::Cosine::from_normalised(&gallery, &cohort.vectors, &cohort.vectors)?;
  let model = crate::rank::rank_counted(
    &gallery,
    &cosine,
    &KS,
    true,
    &cancel,
    crate::rank::SCORE_BUDGET_BYTES,
    &passes,
  )?;

  for spec in &floors {
    floor_ranking_counted(spec, &gallery, &inputs, &Fit::None, &cancel, &passes)?;
  }

  let passes = passes.into_inner();

  println!(
    "rank/model+6-floors: {} queries, 1 model and {} floors, {passes} candidate passes",
    gallery.query_count(),
    floors.len()
  );
  assert_eq!(floors.len(), 6);
  assert!(model.scored() > 0);
  assert!(passes > 0);

  Ok(())
}

#[test]
fn a_folds_floors_and_scorecard_count_their_candidate_passes() -> Result<(), Box<dyn std::error::Error>> {
  let root = the_view::testing::tempdir()?;
  let store = the_store::Store::open(root.path())?;
  let cohort = Cohort::small();
  let spec = GallerySpec::CrossReaderLengthBand { tol: 1 };
  let gallery = cohort.gallery(spec);
  let inputs = cohort.inputs();
  let floors = FloorSpec::defaults_for(spec, &inputs);
  let cancel = Cancel::new();
  let passes = std::sync::atomic::AtomicUsize::new(0);

  let made =
    crate::FloorCache::new(&store).rankings_counted(&floors, &gallery, &inputs, &Fit::None, &cancel, &passes)?;
  let after_floors = passes.load(std::sync::atomic::Ordering::Relaxed);

  let (readings_key, _) = crate::column_readings(&store, &cohort.readings)?;
  let context = crate::ScoringContext::default();
  let request = crate::ScorecardRequest {
    readings_key,
    gallery: &gallery,
    readings: &cohort.readings,
    query_vectors: cohort.vectors.digest(),
    universe_vectors: cohort.vectors.digest(),
    floors: &floors,
    inputs: &inputs,
    context: &context,
  };
  let source = || crate::Cosine::from_normalised(&gallery, &cohort.vectors, &cohort.vectors);
  let card = crate::artifacts::cached_scorecard_counted(&store, &request, source, &cancel, &passes)?;

  let passes = passes.into_inner();

  println!(
    "floors/fold/cold: {} queries, {} floors made, {after_floors} candidate passes; then one scorecard: {passes} in all",
    gallery.query_count(),
    made.made
  );
  assert_eq!((made.made, card.floors_found), (floors.len(), floors.len()));
  assert!(passes > 0);

  Ok(())
}

#[test]
fn every_floor_name_and_signature_kind_keeps_its_stored_spelling() -> Result<(), Box<dyn std::error::Error>> {
  assert_eq!(SignatureKind::NAMES, ["total", "multiset", "profile"]);
  assert_eq!(
    serde_json::to_string(&SignatureKind::ALL)?,
    r#"["total","multiset","profile"]"#
  );
  assert_eq!(
    serde_json::to_string(&FloorSpec::Signature {
      kind: SignatureKind::Profile
    })?,
    r#"{"floor":"signature","kind":"profile"}"#
  );

  let named = [
    (FloorSpec::Length { tol: 1 }, "length:1"),
    (
      FloorSpec::Signature {
        kind: SignatureKind::Total,
      },
      "signature:total",
    ),
    (FloorSpec::Features { name: "gaze".into() }, "features:gaze"),
    (
      FloorSpec::FeaturesToText {
        name: "gaze".into(),
        ridge: 1000,
      },
      "features_to_text:gaze:1000",
    ),
  ];

  for (spec, name) in &named {
    assert_eq!(spec.name(), *name);
  }

  for (spec, name) in &named[..2] {
    assert_eq!(name.parse::<FloorSpec>().as_ref(), Ok(spec), "{name} reads back");
  }

  assert_eq!(
    "signature:bag".parse::<FloorSpec>().map_err(|error| error.to_string()),
    Err(r#"floor "signature:bag" has an unknown signature "bag"; choose one of total, multiset, profile"#.to_owned())
  );
  assert!(matches!(
    "length:x".parse::<FloorSpec>(),
    Err(FloorNameError::Tolerance { .. })
  ));
  assert!(matches!(
    "features:gaze".parse::<FloorSpec>(),
    Err(FloorNameError::Unknown(_))
  ));

  Ok(())
}
