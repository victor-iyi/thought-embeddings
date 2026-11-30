//! Unit readings in unit order, a permuted embedding matrix refused, and the epoch readings of a frame kept
//! byte for byte.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;

use common::fold::{Fold, TestResult, fold};
use the_ir::EventKind;
use the_ir::layout::{NO_TEXT, event, event_text};
use the_store::{Cancel, Outcome};
use the_verdict::{
  Bootstrap, Cosine, Embeddings, FloorInputs, FloorSpec, Gallery, GallerySpec, MetricName, ModelFit, Readings,
  Scorecard, ScoringContext, UnitReadings, evaluate, unit_readings,
};
use the_view::{Frame, Role, Signal, epoch, testing};

/// The KaraOne-shaped cohort: trials, class labels, no gaze.
fn trials() -> Result<Fold, Box<dyn Error>> {
  fold("trials", EventKind::Trial, EventKind::Trial, |store, name| {
    Ok(testing::trial_cohort(store, name)?)
  })
}

/// The six readers: a sentence epoch per stimulus, and an aggregate recording.
fn readers() -> Result<Fold, Box<dyn Error>> {
  fold("readers", EventKind::Sentence, EventKind::Sentence, |store, name| {
    Ok(testing::readers(store, name)?)
  })
}

/// Checks that `units` holds one reading per unit of `fold` with a subject, in unit order, each carrying its unit's
/// subject, stimulus, word count and role.
fn check_unit_order(fold: &Fold, units: &UnitReadings) -> TestResult {
  let members = fold.frame.unit_members()?;
  let with_subject: Vec<u32> = members
    .units()
    .iter()
    .copied()
    .filter(|&unit| fold.frame.subject(members.of(unit)[0]).is_some())
    .collect();

  assert_eq!(
    units.units, with_subject,
    "one reading per unit with a subject, in unit order"
  );
  assert_eq!(units.readings.len(), units.units.len());
  assert_eq!(units.roles.len(), units.units.len());

  for (reading, &unit) in units.units.iter().enumerate() {
    let first = members.of(unit)[0];

    assert_eq!(Some(units.readings.subject(reading)), fold.frame.subject(first));
    let stimulus = fold
      .frame
      .stimulus(first)
      .map_or(0, |row| fold.splits.stimuli()[row as usize]);

    assert_eq!(
      units.readings.stimulus(reading),
      stimulus,
      "the split's stimulus of the unit"
    );
    assert_eq!(
      units.readings.length(reading).unwrap_or(0),
      fold.frame.unit_words(first)
    );
    assert_eq!(units.roles[reading], fold.frame.role_of(first));
  }

  Ok(())
}

#[test]
fn one_reading_per_unit_in_unit_order_on_readers() -> TestResult {
  let fold = readers()?;
  let units = Readings::from_units(&fold.view, &fold.frame, &Cancel::new())?;

  check_unit_order(&fold, &units)?;

  let epochs = Readings::from_frame(&fold.view, &fold.frame, &Cancel::new())?;

  // A sentence epoch is its unit's one member, so the two paths list the same readings; the aggregate recording's
  // sentences have no subject and are left out of both.
  assert_eq!(units.readings, epochs.readings);
  assert!(units.readings.subjects().iter().all(|subject| !subject.is_empty()));

  Ok(())
}

#[test]
fn one_reading_per_unit_in_unit_order_on_trial_cohort() -> TestResult {
  let fold = trials()?;
  let units = Readings::from_units(&fold.view, &fold.frame, &Cancel::new())?;

  check_unit_order(&fold, &units)?;

  assert!(
    (0..units.readings.len()).all(|row| units.readings.length(row).is_none() && units.readings.stimulus(row) != 0),
    "a trial has a label and no words"
  );
  assert_eq!(
    units.with_role(Role::Test).len(),
    fold.frame.role(Role::Test).len(),
    "a trial is one unit"
  );

  Ok(())
}

/// Four subjects reading, fixation epochs grouped into sentence units: a word event carries its own text there, not
/// its sentence's.
fn fixations() -> Result<Fold, Box<dyn Error>> {
  fold(
    "reading_cohort",
    EventKind::Fixation,
    EventKind::Sentence,
    |store, name| Ok(testing::reading_cohort(store, name)?),
  )
}

#[test]
fn a_fixation_anchored_sentence_unit_has_its_sentences_text_as_its_stimulus() -> TestResult {
  let fold = fixations()?;
  let units = Readings::from_units(&fold.view, &fold.frame, &Cancel::new())?;
  let members = fold.frame.unit_members()?;
  let epochs = fold.frame.epochs();
  let sentence = EventKind::Sentence.code();

  check_unit_order(&fold, &units)?;

  // Each reading's sentence, found from the events table alone: the first member's group event, then up its
  // parents to the sentence, whose text row names the sentence's content id.
  let mut by_sentence: BTreeMap<(usize, i64), u64> = BTreeMap::new();
  let mut first_word_differs = false;

  for (reading, &unit) in units.units.iter().enumerate() {
    let first = members.of(unit)[0];
    let (recording, _) = epochs.at_row(first as usize).ok_or("a held row")?;
    let (events, texts) = (recording.recording().events()?, recording.recording().event_texts()?);
    let mut at = epochs.table()[first as usize][epoch::GROUP];

    while events[usize::try_from(at)?][event::KIND] != sentence {
      at = events[usize::try_from(at)?][event::PARENT];
    }

    let expected = texts[usize::try_from(at)?][event_text::TEXT];
    let got = units.readings.stimulus(reading);

    assert_ne!(expected, NO_TEXT, "a sentence of the fixture has a text");
    assert_eq!(
      got, expected,
      "reading {reading}: the sentence's text, not its first word's"
    );
    assert_eq!(*by_sentence.entry((recording.position(), at)).or_insert(got), got);

    first_word_differs |= fold.frame.text(first) != Some(got);
  }

  // Every subject read each sentence, so several readings name one text.
  let texts: BTreeSet<u64> = (0..units.readings.len())
    .map(|row| units.readings.stimulus(row))
    .collect();

  assert!(texts.len() < units.readings.len(), "readers share sentences");
  assert!(first_word_differs, "the fixture's word events carry their own text");

  Ok(())
}

/// One embedding per epoch row of `frame`: its text's direction among `dim`, plus noise drawn for the row.
fn epoch_embedding(frame: &Frame, row: u32, dim: u64) -> Vec<f64> {
  let text = frame.text(row).unwrap_or(0);
  let mut noise = the_verdict::Stream::new(11, u64::from(row));

  (0..dim)
    .map(|at| {
      let own = if text % dim == at { 1.0 } else { 0.0 };

      own + 0.6 * (noise.unit() - 0.5)
    })
    .collect()
}

#[test]
fn an_embedding_matrix_in_unit_order_scores_the_same_as_the_epoch_path_where_a_unit_is_one_epoch() -> TestResult {
  let fold = trials()?;
  let cancel = Cancel::new();
  let members = fold.frame.unit_members()?;
  let dim = 6;

  let units = Readings::from_units(&fold.view, &fold.frame, &cancel)?;
  let epochs = Readings::from_frame(&fold.view, &fold.frame, &cancel)?;

  let by_unit: Vec<f64> = units
    .units
    .iter()
    .flat_map(|&unit| epoch_embedding(&fold.frame, members.of(unit)[0], dim))
    .collect();
  let by_epoch: Vec<f64> = epochs
    .rows
    .iter()
    .flat_map(|&row| epoch_embedding(&fold.frame, row, dim))
    .collect();

  let score = |readings: &Readings, values: Vec<f64>, queries: &[usize]| -> Result<Scorecard, Box<dyn Error>> {
    let vectors = Embeddings::new(values, 6)?;
    let gallery = Gallery::cross_reader(GallerySpec::CrossReader, readings, queries, &readings.all_rows())?;
    let cosine = Cosine::new(&gallery, &vectors, &vectors)?;
    let inputs = FloorInputs::default();
    let floors = FloorSpec::defaults_for(gallery.spec(), &inputs);
    let context = ScoringContext {
      dataset: "trials".into(),
      model: ModelFit::declared(fold.splits.folds()[0].train.iter().cloned()),
      bootstrap: Bootstrap {
        resamples: 200,
        ..Bootstrap::default()
      },
      ..ScoringContext::default()
    };

    Ok(evaluate(
      &gallery, readings, &cosine, &floors, &inputs, &context, &cancel,
    )?)
  };

  let unit_card = score(&units.readings, by_unit, &units.with_role(Role::Test))?;
  let epoch_card = score(&epochs.readings, by_epoch, &epochs.with_role(Role::Test))?;

  assert_eq!(unit_card, epoch_card);
  assert!(
    unit_card
      .metric(MetricName::Top(1))
      .is_some_and(|top1| top1.value > top1.chance)
  );

  Ok(())
}

#[test]
fn a_permuted_embedding_matrix_is_refused() -> TestResult {
  let fold = readers()?;
  let units = Readings::from_units(&fold.view, &fold.frame, &Cancel::new())?;

  assert!(units.check_order(&units.units).is_ok());

  let mut swapped = units.units.clone();
  swapped.swap(0, 1);
  assert!(matches!(
    units.check_order(&swapped),
    Err(the_verdict::VerdictError::Shape(_))
  ));

  let mut reversed = units.units.clone();
  reversed.reverse();
  assert!(units.check_order(&reversed).is_err());
  assert!(units.check_order(&units.units[1..]).is_err(), "a row short");

  Ok(())
}

#[test]
fn a_model_whose_output_encodes_the_unit_row_proves_the_map_by_content() -> TestResult {
  let fold = readers()?;
  let units = Readings::from_units(&fold.view, &fold.frame, &Cancel::new())?;
  let members = fold.frame.unit_members()?;
  let distinct: Vec<u64> = (0..units.readings.len())
    .map(|row| units.readings.stimulus(row))
    .filter(|&id| id != 0)
    .collect::<std::collections::BTreeSet<_>>()
    .into_iter()
    .collect();

  // The "model" sees only a unit row and reads that unit's own text from the frame: right only if row i is unit i.
  let embed = |unit: u32| -> Vec<f64> {
    let text = fold.frame.text(members.of(unit)[0]).unwrap_or(0);

    distinct
      .iter()
      .map(|&id| if id == text { 1.0 } else { 0.0 })
      .chain(std::iter::once(0.01))
      .collect()
  };
  let top1 = |order: &[u32]| -> Result<f64, Box<dyn Error>> {
    let vectors = Embeddings::new(order.iter().flat_map(|&unit| embed(unit)).collect(), distinct.len() + 1)?;
    let queries = units.with_role(Role::Test);
    let readings = &units.readings;
    let gallery = Gallery::cross_reader(GallerySpec::CrossReader, readings, &queries, &readings.all_rows())?;
    let cosine = Cosine::new(&gallery, &vectors, &vectors)?;
    let ranking = the_verdict::rank(&gallery, &cosine, &the_verdict::KS, &Cancel::new())?;
    let hits = ranking.hits(1).unwrap_or_default();

    Ok(hits.iter().sum::<f64>() / f64::from(u32::try_from(hits.len())?))
  };

  assert!(
    (top1(&units.units)? - 1.0).abs() < f64::EPSILON,
    "in unit order every query finds its sentence"
  );

  let mut shifted = units.units.clone();
  shifted.rotate_left(1);

  assert!(
    top1(&shifted)? < 1.0,
    "one row off, the numbers are wrong but plausible"
  );
  assert!(units.check_order(&shifted).is_err(), "and the order check refuses them");

  Ok(())
}

#[test]
fn unit_readings_are_stored_once_and_every_fold_reads_its_own_roles() -> TestResult {
  let fold = readers()?;
  let cancel = Cancel::new();

  let first = unit_readings(&fold.store, &fold.view, &fold.frame, &cancel)?;
  let again = unit_readings(&fold.store, &fold.view, &fold.frame, &cancel)?;

  assert_eq!((first.outcome, again.outcome), (Outcome::Created, Outcome::Hit));
  assert_eq!(first.readings, again.readings);
  assert_eq!(first.readings, Readings::from_units(&fold.view, &fold.frame, &cancel)?);

  let other = fold.frame.clone().fold(&fold.masks, &fold.splits, 1)?;
  let stored = unit_readings(&fold.store, &fold.view, &other, &cancel)?;

  assert_eq!(stored.outcome, Outcome::Hit, "one artifact for every fold");
  assert_eq!(stored.key, first.key);
  assert_eq!(stored.readings, Readings::from_units(&fold.view, &other, &cancel)?);
  assert_ne!(stored.readings.roles, first.readings.roles);

  // The per-epoch form of the same frame is another artifact.
  let epochs = the_verdict::frame_readings(&fold.store, &fold.view, &fold.frame, &cancel)?;
  assert_ne!(epochs.key, first.key);

  let unfolded = fold.view.frame(fold.frame.epochs(), &Signal::default())?;
  assert!(matches!(
    unit_readings(&fold.store, &fold.view, &unfolded, &cancel),
    Err(the_verdict::VerdictError::NotApplicable(_))
  ));

  Ok(())
}

// Taken from the epoch path before unit readings were added beside it, and re-taken when readings gained their
// presentation positions: the blake3 of each fixture's `FrameReadings` as JSON.
/// The digests `Readings::from_frame` must keep on the trial cohort and the readers.
const FRAME_DIGESTS: [(&str, &str); 2] = [
  (
    "trials",
    "06f3583cdec215b8de8a9f6882161c2d7cb82aad77b2d002028e8819fe9adfa7",
  ),
  (
    "readers",
    "25698ce2c93ec11eb0077a5daa347ff72b40822af3f50c23dec651cb3e53776f",
  ),
];

#[test]
fn the_epoch_readings_of_a_frame_are_the_bytes_they_were() -> TestResult {
  for (name, want) in FRAME_DIGESTS {
    let fold = if name == "trials" { trials()? } else { readers()? };
    let found = Readings::from_frame(&fold.view, &fold.frame, &Cancel::new())?;
    let json = serde_json::to_string(&found)?;

    assert_eq!(blake3::hash(json.as_bytes()).to_hex().as_str(), want, "{name}");
  }

  Ok(())
}
