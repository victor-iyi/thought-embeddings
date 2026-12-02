//! Tests of a plan's summary from cards a host already read, and for several labels at once: the same summary as
//! [`plan_summary`] reading each report.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use the_store::{Cancel, Determinism, Key, Recipe, Store, producer};

use super::*;
use crate::artifacts::report::{GazeNote, Report, ReportNotes, read_report, write_report};
use crate::floor::fixture::Cohort;
use crate::{Fit, FloorSpec, Gallery, GallerySpec, ModelFit, ScoringContext, floor_ranking, scorecard};

/// What each test returns: its first error fails it.
type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The length floor's card of the fold that holds subject `subject` out.
fn card(cohort: &Cohort, subject: u32) -> Result<Scorecard, VerdictError> {
  let readings = &cohort.readings;
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReader,
    readings,
    &readings.rows_of(subject),
    &readings.all_rows(),
  )?;
  let ranking = floor_ranking(
    &FloorSpec::Length { tol: 0 },
    &gallery,
    &crate::FloorInputs::default(),
    &Fit::None,
    &Cancel::new(),
  )?;

  scorecard(
    &gallery,
    readings,
    &ranking,
    &[],
    &ScoringContext::default(),
    &Cancel::new(),
  )
}

/// A report holding `cards` by label.
fn report_of(cards: BTreeMap<String, (Key, Scorecard)>) -> Report {
  Report {
    record: (Key::from(blake3::hash(b"run")), Key::from(blake3::hash(b"record"))),
    cards,
    probes: Vec::new(),
    model_fit: ModelFit::Undeclared,
    notes: ReportNotes {
      floors_missing: Vec::new(),
      gaze: GazeNote::NoGazeRoute,
      parity: serde_json::Value::Null,
      gallery_only_readings: 0,
      without: BTreeMap::new(),
    },
  }
}

/// Stores `report` under `name` and returns its key.
fn stored(store: &Store, report: &Report, name: &str) -> Result<Key, Box<dyn std::error::Error>> {
  let recipe = Recipe::new("train.report", producer!("loso-test/report", 1)).params(&name)?;
  let (artifact, _) =
    store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| Ok(write_report(dir, report)?))?;

  Ok(artifact.key())
}

/// A cell of arm `arm`, seed 7.
fn cell(arm: &str, held_out: &str, report: Option<Key>) -> PlanCell {
  PlanCell {
    arm: arm.into(),
    seed: 7,
    held_out: held_out.into(),
    report,
  }
}

#[test]
fn a_summary_from_cards_equals_plan_summary() -> TestResult {
  let root = the_view::testing::tempdir()?;
  let store = Store::open(root.path())?;
  let cohort = Cohort::small();
  let labelled = |subject: u32| -> Result<Report, VerdictError> {
    let mut cards = BTreeMap::new();

    cards.insert(
      "cross_reader".to_owned(),
      (Key::from(blake3::hash(&subject.to_le_bytes())), card(&cohort, subject)?),
    );

    Ok(report_of(cards))
  };

  let cells = vec![
    cell("base", "S0", Some(stored(&store, &labelled(0)?, "s0")?)),
    cell("base", "S1", None),
    cell("base", "S2", Some(Key::from(blake3::hash(b"never stored")))),
    cell("base", "S3", Some(stored(&store, &report_of(BTreeMap::new()), "s3")?)),
    cell("other", "S1", Some(stored(&store, &labelled(1)?, "s1")?)),
    cell("base", "S2", Some(stored(&store, &labelled(2)?, "s2")?)),
  ];

  // The host's reading: each cell's report as it already parsed it, `None` where the store lacks it.
  let cards = cells
    .iter()
    .map(|cell| {
      let report = match cell.report {
        Some(key) => store.get(&key)?.map(|artifact| read_report(&artifact)).transpose()?,
        None => None,
      };

      Ok(plan_card(cell, report, "cross_reader"))
    })
    .collect::<Result<Vec<_>, VerdictError>>()?;

  let from_cards = plan_summary_from_cards(&cells, cards, "cross_reader")?;
  let read = plan_summary(&store, &cells, "cross_reader", &Cancel::new())?;

  // Printed, so every value compares exactly, NaN included; the cards ride outside the serialised summary.
  assert_eq!(format!("{from_cards:?}"), format!("{read:?}"));
  assert_eq!(
    format!(
      "{:?}",
      from_cards.groups.iter().map(|group| &group.cards).collect::<Vec<_>>()
    ),
    format!("{:?}", read.groups.iter().map(|group| &group.cards).collect::<Vec<_>>())
  );

  let reasons: Vec<&MissingReason> = from_cards.unscored().map(|(_, cell)| &cell.why).collect();

  assert!(matches!(
    reasons[..],
    [
      MissingReason::NoReport,
      MissingReason::ReportAbsent { .. },
      MissingReason::NoCard { .. }
    ]
  ));
  assert_eq!(from_cards.groups[0].held_out, ["S0", "S2"]);

  Ok(())
}

#[test]
fn summaries_of_several_labels_read_each_report_once_and_equal_plan_summary() -> TestResult {
  let root = the_view::testing::tempdir()?;
  let store = Store::open(root.path())?;
  let cohort = Cohort::small();
  let labelled = |subject: u32| -> Result<Report, VerdictError> {
    let mut cards = BTreeMap::new();

    for label in ["cross_reader", "second"] {
      cards.insert(
        label.to_owned(),
        (Key::from(blake3::hash(&subject.to_le_bytes())), card(&cohort, subject)?),
      );
    }

    Ok(report_of(cards))
  };

  let cells = vec![
    cell("base", "S0", Some(stored(&store, &labelled(0)?, "s0")?)),
    cell("base", "S1", None),
    cell("base", "S2", Some(Key::from(blake3::hash(b"never stored")))),
    cell("other", "S1", Some(stored(&store, &labelled(1)?, "s1")?)),
  ];
  // `second` twice: a label asked for again is summarised again, its cards still in the reports.
  let labels = ["cross_reader", "second", "absent", "second"].map(String::from);
  let reads = AtomicUsize::new(0);
  let count = |_: &Key| {
    reads.fetch_add(1, Ordering::Relaxed);
  };

  let summaries = plan_summaries(&store, &cells, &labels, &count, &Cancel::new())?;

  // One read per report the store holds, however many labels are asked for; S2's report was never stored.
  assert_eq!(reads.load(Ordering::Relaxed), 2);
  assert_eq!(summaries.len(), labels.len());

  for (label, summary) in labels.iter().zip(&summaries) {
    let alone = plan_summary(&store, &cells, label, &Cancel::new())?;

    // Printed, so every value compares exactly, NaN included, the cards with them.
    assert_eq!(format!("{summary:?}"), format!("{alone:?}"), "label {label}");
  }

  assert!(summaries[2].groups.iter().all(|group| group.summary.is_none()));

  Ok(())
}

#[test]
fn cards_of_another_length_are_refused() {
  let cells = vec![cell("base", "S0", None), cell("base", "S1", None)];

  let refused = plan_summary_from_cards(&cells, vec![Err(MissingReason::NoReport)], "cross_reader");

  assert!(matches!(refused, Err(VerdictError::Shape(_))), "{refused:?}");
}
