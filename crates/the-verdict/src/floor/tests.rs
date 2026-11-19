//! Tests of the floors: the length and signature floors equal the reference oracles on a text gallery where every
//! text is a query, and the feature floor standardises on the train split only.

use std::ops::Range;

use the_store::Cancel;

use super::sources;
use super::*;
use crate::metric::pooled;
use crate::{GallerySpec, ReadingColumns, Readings, ScoreSource};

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

/// Pooled top-1, top-5, top-10, MRR and rank percentile of a ranking.
fn pooled_metrics(ranking: &Ranking) -> [f64; 5] {
  let hits = |k| pooled(ranking.hits(k).unwrap_or_default());

  [
    hits(1),
    hits(5),
    hits(10),
    pooled(&ranking.reciprocal),
    pooled(&ranking.rank_percentile),
  ]
}

/// Asserts two pooled metric sets agree to 1e-12.
fn assert_close(actual: [f64; 5], expected: [f64; 5], what: &str) {
  for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
    assert!((a - e).abs() < 1e-12, "{what}, metric {index}: {a} against {e}");
  }
}

#[test]
fn the_length_floor_on_a_text_gallery_is_the_reference_length_oracle() -> Result<(), VerdictError> {
  let readings = one_reading_per_text(&[5, 7, 6, 5, 9, 12, 7, 7, 5, 6, 8, 10, 11, 5, 6]);
  let gallery = every_text(&readings);

  // `length_oracle(lengths, tol=tol)` of the reference: top1, top5, top10, mrr, rank_percentile.
  let reference = [
    (
      0,
      [
        0.533_333_333_333_333_3,
        1.0,
        1.0,
        0.716_666_666_666_666_6,
        0.942_857_142_857_142_8,
      ],
    ),
    (
      1,
      [
        0.200_000_000_000_000_04,
        0.766_666_666_666_666_7,
        1.0,
        0.434_103_174_603_174_6,
        0.809_523_809_523_809_6,
      ],
    ),
    (
      2,
      [
        0.130_668_590_668_590_66,
        0.592_231_842_231_842_2,
        0.948_484_848_484_848_5,
        0.336_289_464_250_142_4,
        0.709_523_809_523_809_4,
      ],
    ),
  ];

  for (tol, expected) in reference {
    let ranking = floor_ranking(
      &FloorSpec::Length { tol },
      &gallery,
      &FloorInputs::default(),
      &Fit::None,
      &Cancel::new(),
    )?;

    assert_eq!(ranking.excluded_no_positive, 0);
    assert_close(pooled_metrics(&ranking), expected, &format!("length +-{tol}"));
  }

  Ok(())
}

#[test]
fn the_signature_floor_on_a_text_gallery_is_the_reference_signature_oracle() -> Result<(), VerdictError> {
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

  // `signature_oracle(piece_signatures(word_pieces, kind))`: top1, top5, mrr, rank_percentile.
  let reference = [
    (SignatureKind::Total, [0.125, 0.625, 0.339_732_142_857_142_8, 0.5]),
    (
      SignatureKind::Multiset,
      [0.625, 1.0, 0.760_416_666_666_666_6, 0.892_857_142_857_142_8],
    ),
    (SignatureKind::Profile, [0.875, 1.0, 0.9375, 0.982_142_857_142_857_2]),
  ];

  for (kind, [top1, top5, mrr, percentile]) in reference {
    let ranking = floor_ranking(
      &FloorSpec::Signature { kind },
      &gallery,
      &inputs,
      &Fit::None,
      &Cancel::new(),
    )?;
    let [r1, r5, _, rr, rp] = pooled_metrics(&ranking);

    assert_close(
      [r1, r5, 0.0, rr, rp],
      [top1, top5, 0.0, mrr, percentile],
      &format!("signature {kind}"),
    );
  }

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

  assert_eq!(untargeted.len(), 3 + 3 + 1);
  assert_eq!(untargeted[6..], [FloorSpec::Features { name: "gaze".into() }]);

  let floors = FloorSpec::defaults(&FloorInputs {
    pieces: Some(&pieces),
    features: vec![gaze(Some(TextTargets {
      readings: &readings,
      texts: &texts,
    }))],
  });

  // With them, each feature set gives its features floor and its features-to-text floor; `defaults_for` keeps the one
  // that runs on a gallery.
  assert_eq!(floors.len(), 3 + 3 + 2);
  assert_eq!(
    floors[6..],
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
