//! The held-out report's layout, the run-operations fixtures tied to the bytes this crate writes, a plan's summary
//! over stored reports, and the bytes an existing card and floor keep.

mod common;

use std::collections::BTreeMap;
use std::error::Error;

use common::fold::TestResult;
use the_store::{Cancel, Determinism, Key, Recipe, Store, producer};
use the_verdict::artifacts::report::{GazeNote, REPORT, Report, ReportNotes, read_report, write_report};
use the_verdict::{
  Bootstrap, Cosine, Embeddings, Fit, FloorInputs, FloorSpec, Gallery, GallerySpec, LosoSummary, MissingReason,
  ModelFit, NamedFeatures, PieceCounts, PlanCell, ProbeTarget, Scorecard, ScoringContext, evaluate, floor_ranking,
  plan_summary,
};
use the_view::testing;

/// Leave-one-subject-out cards of the reading cohort with `subjects` subjects: one per held-out subject, the model
/// declared trained on the others.
fn loso_cards(subjects: u32, seed: u64) -> Result<Vec<(String, Scorecard)>, Box<dyn Error>> {
  let cohort = common::reading_cohort(subjects, 6, 0.6)?;
  let readings = &cohort.readings;
  let mut cards = Vec::new();

  for subject in 0..subjects {
    let name = readings.subjects()[subject as usize].clone();
    let others = readings.subjects().iter().filter(|other| **other != name).cloned();
    let gallery = Gallery::cross_reader(
      GallerySpec::CrossReader,
      readings,
      &readings.rows_of(subject),
      &readings.all_rows(),
    )?;
    let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
    let context = ScoringContext {
      dataset: "synthetic".into(),
      model: ModelFit::declared(others),
      bootstrap: Bootstrap {
        resamples: 50,
        seed,
        ..Bootstrap::default()
      },
      ..ScoringContext::default()
    };
    let floors = FloorSpec::defaults_for(gallery.spec(), &FloorInputs::default());
    let card = evaluate(
      &gallery,
      readings,
      &cosine,
      &floors,
      &FloorInputs::default(),
      &context,
      &Cancel::new(),
    )?;

    cards.push((name, card));
  }

  Ok(cards)
}

/// A report holding `cards` by label, with a length probe and notes.
fn report_of(cards: BTreeMap<String, (Key, Scorecard)>) -> Report {
  Report {
    record: (Key::from(blake3::hash(b"run")), Key::from(blake3::hash(b"record"))),
    cards,
    probes: vec![the_verdict::ProbeResult {
      target: ProbeTarget::Length,
      r2: f64::NAN,
      r2_control: -0.03,
      fitted: 12,
      scored: 4,
      fit: Fit::TrainSplit { rows: vec![4, 5, 6] },
    }],
    model_fit: ModelFit::declared(["Z01", "Z02"]),
    notes: ReportNotes {
      floors_missing: vec!["signature: no piece-count tokeniser".into()],
      gaze: GazeNote::NoGazeRoute,
      parity: serde_json::json!({ "name": "tiny", "parity": "checked" }),
      gallery_only_readings: 0,
      without: BTreeMap::new(),
    },
  }
}

/// Stores `report` and returns its artifact's key.
fn store_report(store: &Store, report: &Report, name: &str) -> Result<Key, Box<dyn Error>> {
  let recipe = Recipe::new("train.report", producer!("controls-test/report", 1)).params(&name)?;
  let (artifact, _) =
    store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| Ok(write_report(dir, report)?))?;

  Ok(artifact.key())
}

#[test]
fn a_report_written_by_the_layout_module_reads_back() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  let cards = loso_cards(3, 0)?;
  let mut by_label = BTreeMap::new();

  by_label.insert(
    "cross_reader".to_owned(),
    (Key::from(blake3::hash(b"a")), cards[0].1.clone()),
  );
  by_label.insert("text".to_owned(), (Key::from(blake3::hash(b"b")), cards[1].1.clone()));

  let report = report_of(by_label);
  let key = store_report(&store, &report, "one")?;
  let artifact = store.get(&key)?.ok_or("stored")?;
  let written = std::fs::read(artifact.path(REPORT)?)?;
  let read = read_report(&artifact)?;

  // NaN is not equal to itself, so the probe is compared as written; everything else as values.
  assert!(read.probes[0].r2.is_nan());
  assert_eq!(read.cards, report.cards);
  assert_eq!(
    (read.record, &read.model_fit, &read.notes),
    (report.record, &report.model_fit, &report.notes)
  );
  assert_eq!(serde_json::to_vec(&read)?, written, "a rewrite is the same bytes");

  let json: serde_json::Value = serde_json::from_slice(&written)?;
  assert!(json["cards"]["text"]["key"].is_string() && json["cards"]["text"]["card"]["metrics"].is_array());
  assert_eq!(json["notes"]["gaze"], "no_gaze_route");
  assert_eq!(serde_json::to_value(GazeNote::Floored)?, "floored");
  assert_eq!(serde_json::to_value(GazeNote::FitNotOnTrain)?, "fit_not_on_train");
  assert_eq!(artifact.manifest.files.len(), 1, "report.json and nothing else");

  Ok(())
}

// The run-operations crate cannot depend on this one, so it reads Verdict's layouts from these committed bytes; the
// tests below tie them to what this crate writes.
/// The scorecard every synthetic run of the run-operations crate carries.
const RUNS_CARD: &str = include_str!(concat!(
  env!("CARGO_MANIFEST_DIR"),
  "/../the-runs/src/testing/fixtures/card.json"
));

/// The held-out report those synthetic runs are given, before their own record is put in.
const RUNS_REPORT: &str = include_str!(concat!(
  env!("CARGO_MANIFEST_DIR"),
  "/../the-runs/src/testing/fixtures/report.json"
));

/// The card behind [`RUNS_CARD`]: subject Z00 of a five-subject reading cohort on a cross-reader length band, with
/// the default floors and a seeded bootstrap.
fn runs_card() -> Result<Scorecard, Box<dyn Error>> {
  let cohort = common::reading_cohort(5, 12, 1.5)?;
  let readings = &cohort.readings;
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReaderLengthBand { tol: 1 },
    readings,
    &readings.rows_of(0),
    &readings.all_rows(),
  )?;
  let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
  let context = ScoringContext {
    dataset: "synthetic".into(),
    model: ModelFit::declared(readings.subjects()[1..].iter().cloned()),
    bootstrap: Bootstrap {
      resamples: 200,
      seed: 0,
      ..Bootstrap::default()
    },
    ..ScoringContext::default()
  };
  let floors = FloorSpec::defaults_for(gallery.spec(), &FloorInputs::default());

  Ok(evaluate(
    &gallery,
    readings,
    &cosine,
    &floors,
    &FloorInputs::default(),
    &context,
    &Cancel::new(),
  )?)
}

/// The report behind [`RUNS_REPORT`]: `card` under the label `synthetic`, keyed by the hash of its bytes.
fn runs_report(card: Scorecard, bytes: &str) -> Report {
  let mut cards = BTreeMap::new();
  cards.insert(
    "synthetic".to_owned(),
    (Key::from(blake3::hash(bytes.as_bytes())), card),
  );

  Report {
    record: (Key::from(blake3::hash(b"run")), Key::from(blake3::hash(b"record"))),
    cards,
    probes: vec![the_verdict::ProbeResult {
      target: ProbeTarget::Length,
      r2: 0.04,
      r2_control: -0.03,
      fitted: 48,
      scored: 12,
      fit: Fit::TrainSplit { rows: vec![12, 13, 14] },
    }],
    model_fit: ModelFit::declared(["Z01", "Z02", "Z03", "Z04"]),
    notes: ReportNotes {
      floors_missing: vec!["signature: no piece-count tokeniser".into()],
      gaze: GazeNote::NoGazeRoute,
      parity: serde_json::Value::Null,
      gallery_only_readings: 0,
      without: BTreeMap::new(),
    },
  }
}

#[test]
fn the_run_operations_fixtures_are_the_bytes_verdict_writes() -> TestResult {
  let committed = RUNS_CARD.trim_end();
  let card: Scorecard = serde_json::from_str(committed)?;

  assert_eq!(
    serde_json::to_string(&card)?,
    committed,
    "the committed card reads back and rewrites as it is"
  );

  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  let key = store_report(&store, &runs_report(card, committed), "runs")?;
  let artifact = store.get(&key)?.ok_or("stored")?;
  let written = std::fs::read_to_string(artifact.path(REPORT)?)?;

  // Printed so a new card can be committed with its report (run with `--nocapture`).
  println!("report.json: {written}");

  assert_eq!(
    written,
    RUNS_REPORT.trim_end(),
    "the committed report is what write_report writes"
  );

  Ok(())
}

/// Whether `made` and `committed` are the same JSON, numbers equal to within a few units in the last place: the
/// p-values pass through the platform's `exp` and `ln`, which may round the last bit differently elsewhere.
fn same_json(made: &serde_json::Value, committed: &serde_json::Value) -> bool {
  use serde_json::Value;

  match (made, committed) {
    (Value::Number(a), Value::Number(b)) => match (a.as_f64(), b.as_f64()) {
      (Some(a), Some(b)) => (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0),
      _ => a == b,
    },
    (Value::Array(a), Value::Array(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_json(a, b)),
    (Value::Object(a), Value::Object(b)) => {
      a.len() == b.len() && a.iter().all(|(key, a)| b.get(key).is_some_and(|b| same_json(a, b)))
    }
    _ => made == committed,
  }
}

#[test]
fn the_run_operations_card_is_what_evaluate_scores() -> TestResult {
  let made = serde_json::to_string(&runs_card()?)?;

  // Printed so a change of the scoring can be committed as the new fixture (run with `--nocapture`).
  println!("card.json: {made}");

  assert!(
    same_json(&serde_json::from_str(&made)?, &serde_json::from_str(RUNS_CARD)?),
    "the committed card is this scoring's"
  );

  Ok(())
}

#[test]
fn plan_summary_equals_a_loso_summary_built_by_hand() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  let base = loso_cards(4, 0)?;
  let fixed = loso_cards(4, 1)?;
  let mut cells = Vec::new();

  for (arm, cards) in [("base", &base), ("fixed", &fixed)] {
    for (at, (held_out, card)) in cards.iter().enumerate() {
      let mut labelled = BTreeMap::new();
      labelled.insert(
        "cross_reader".to_owned(),
        (Key::from(blake3::hash(held_out.as_bytes())), card.clone()),
      );

      // In the fixed arm the last cell is not evaluated, and the third has no card of the label.
      let report = match (arm, at) {
        ("fixed", 3) => None,
        ("fixed", 2) => Some(store_report(
          &store,
          &report_of(BTreeMap::new()),
          &format!("{arm}{at}"),
        )?),
        _ => Some(store_report(&store, &report_of(labelled), &format!("{arm}{at}"))?),
      };

      cells.push(PlanCell {
        arm: arm.into(),
        seed: 7,
        held_out: held_out.clone(),
        report,
      });
    }
  }

  let summary = plan_summary(&store, &cells, "cross_reader", &Cancel::new())?;
  let by_hand = |cards: &[(String, Scorecard)]| {
    LosoSummary::from_folds(&cards.iter().map(|(_, card)| card.clone()).collect::<Vec<_>>())
  };

  assert_eq!(summary.label, "cross_reader");
  assert_eq!(summary.groups.len(), 2);

  let (first, second) = (&summary.groups[0], &summary.groups[1]);

  assert_eq!((first.arm.as_str(), first.seed), ("base", 7));
  assert_eq!(first.summary, Some(by_hand(&base)?));
  assert_eq!(first.missing, Vec::<the_verdict::MissingCell>::new());
  assert_eq!(
    first.held_out,
    base.iter().map(|(name, _)| name.clone()).collect::<Vec<_>>()
  );
  assert_eq!(
    first.cards,
    base.iter().map(|(_, card)| card.clone()).collect::<Vec<_>>(),
    "each fold's card rides with the group, in fold order"
  );

  assert_eq!(second.arm, "fixed");
  assert_eq!(second.cards.len(), second.held_out.len());
  assert_eq!(second.summary, Some(by_hand(&fixed[..2])?));
  assert_eq!(second.held_out.len(), 2);
  assert_eq!(
    second
      .missing
      .iter()
      .map(|cell| cell.held_out.as_str())
      .collect::<Vec<_>>(),
    [fixed[2].0.as_str(), fixed[3].0.as_str()],
    "counted, not skipped"
  );
  assert!(second.missing[1].reason.contains("no report"));
  assert_eq!(second.missing[1].why, MissingReason::NoReport);
  assert!(matches!(second.missing[0].why, MissingReason::NoCard { .. }));
  assert_eq!(second.cells(), 4);

  // The cells it could not score are named with their group; the plan is not complete.
  let unscored: Vec<(&str, &str)> = summary
    .unscored()
    .map(|(group, cell)| (group.arm.as_str(), cell.held_out.as_str()))
    .collect();
  assert_eq!(
    unscored,
    [("fixed", fixed[2].0.as_str()), ("fixed", fixed[3].0.as_str())]
  );
  assert!(!summary.is_complete());

  Ok(())
}

// Printed for `reader_card` (a cross-reader card with every existing floor: length, the position, the three
// signatures and a features floor fitted on a train split) and for that features floor's ranking: the blake3 of each
// as JSON, re-taken when reader chance became the exchangeable stimuli's mean and the basis gained its presentation,
// again when the card gained its bits bound, and last when the per-query columns went back to the metrics' cut-offs
// with the bits cuts summed per subject beside them.
/// The bytes a card and a floor must keep.
const READER_CARD: &str = "c466ae5988fb75f9ee1b1a302c13ff00aa470736055702cce70bc09b79aacf52";

/// The bytes the features floor's ranking must keep.
const FEATURES_FLOOR: &str = "166d292a93a7edade632bf9e6fcbe707433b40a390fc3e5d7bec525c5eddefdc";

#[test]
fn no_existing_cards_bytes_change() -> TestResult {
  let cohort = common::reading_cohort(4, 6, 0.3)?;
  let readings = &cohort.readings;
  let queries = readings.rows_of(0);
  let gallery = Gallery::cross_reader(GallerySpec::CrossReader, readings, &queries, &readings.all_rows())?;
  let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;

  let mut pieces = PieceCounts::default();

  for sentence in 0..6_u64 {
    let counts: Vec<u16> = (0..4 + sentence % 5)
      .map(|word| u16::try_from(1 + (word + sentence) % 3).unwrap_or(1))
      .collect();

    pieces.insert(1_000 + sentence, &counts);
  }

  let values: Vec<f64> = (0..readings.len())
    .flat_map(|row| {
      [
        f64::from(readings.length(row).unwrap_or(0)),
        f64::from(u8::try_from(row % 3).unwrap_or(0)),
      ]
    })
    .collect();
  let features = Embeddings::new(values, 2)?;
  let inputs = FloorInputs {
    pieces: Some(&pieces),
    features: vec![NamedFeatures {
      name: "gaze".into(),
      values: &features,
      targets: None,
    }],
  };
  let train: Vec<usize> = readings.rows_of(1).into_iter().chain(readings.rows_of(2)).collect();
  let context = ScoringContext {
    dataset: "synthetic".into(),
    fit: Fit::TrainSplit { rows: train },
    model: ModelFit::declared(["Z01", "Z02", "Z03"]),
    bootstrap: Bootstrap {
      resamples: 64,
      level: 0.95,
      seed: 3,
    },
  };

  // The floors the card had: the defaults minus the new map, which a reader gallery does not list anyway.
  let floors: Vec<FloorSpec> = FloorSpec::defaults(&inputs)
    .into_iter()
    .filter(|floor| !matches!(floor, FloorSpec::FeaturesToText { .. }))
    .collect();
  assert_eq!(floors, FloorSpec::defaults_for(gallery.spec(), &inputs));

  let card = evaluate(&gallery, readings, &cosine, &floors, &inputs, &context, &Cancel::new())?;
  let floor = floor_ranking(
    &FloorSpec::Features { name: "gaze".into() },
    &gallery,
    &inputs,
    &context.fit,
    &Cancel::new(),
  )?;

  let digest = |json: String| blake3::hash(json.as_bytes()).to_hex().to_string();
  let (card, floor) = (
    digest(serde_json::to_string(&card)?),
    digest(serde_json::to_string(&floor)?),
  );

  // Printed so a change of the bytes can be committed as the new digests (run with `--nocapture`).
  println!("reader card: {card}\nfeatures floor: {floor}");

  assert_eq!(card, READER_CARD);
  assert_eq!(floor, FEATURES_FLOOR);

  Ok(())
}
