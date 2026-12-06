//! A presentation order every subject shared: the stimulus-and-position-locked flag on reader scorecards, and the
//! floor that knows only presentation position, on a fixed-order and a shuffled-order fixture.

use the_store::Cancel;
use the_verdict::{
  Cosine, Embeddings, FloorInputs, FloorSpec, Gallery, GallerySpec, MetricName, Presentation, ReadingColumns, Readings,
  Scorecard, ScoringContext, evaluate,
};

use crate::common::fold::TestResult;

/// Subjects and stimuli of the fixtures.
const SUBJECTS: u32 = 3;

/// Stimuli each subject saw, at positions 0 to 7.
const STIMULI: u32 = 8;

/// Three subjects who saw eight texts, subject `s` seeing text `i` at position `order(s, i)`; embeddings are
/// noise, so nothing but the order can find a positive.
fn cohort(order: impl Fn(u32, u32) -> u32) -> Result<(Readings, Embeddings), Box<dyn std::error::Error>> {
  let mut columns = ReadingColumns {
    subjects: (0..SUBJECTS).map(|subject| format!("S{subject}")).collect(),
    tasks: vec!["read".into()],
    ..ReadingColumns::default()
  };
  let mut positions = Vec::new();

  for subject in 0..SUBJECTS {
    for text in 0..STIMULI {
      columns.subject.push(subject);
      columns.task.push(0);
      columns.stimulus.push(u64::from(text) + 1);
      columns.length.push(5);
      positions.push(order(subject, text));
    }
  }

  let mut noise = the_verdict::Stream::new(7, 0);
  let rows = (SUBJECTS * STIMULI) as usize;
  let embeddings = Embeddings::new((0..rows * 4).map(|_| noise.unit() - 0.5).collect(), 4)?;

  Ok((Readings::new(columns)?.with_positions(positions)?, embeddings))
}

/// Subject 0's scorecard on the cross-reader gallery, with every default floor.
fn card(readings: &Readings, embeddings: &Embeddings) -> Result<Scorecard, Box<dyn std::error::Error>> {
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReader,
    readings,
    &readings.rows_of(0),
    &readings.all_rows(),
  )?;
  let cosine = Cosine::new(&gallery, embeddings, embeddings)?;
  let floors = FloorSpec::defaults_for(gallery.spec(), &FloorInputs::default());

  Ok(evaluate(
    &gallery,
    readings,
    &cosine,
    &floors,
    &FloorInputs::default(),
    &ScoringContext::default(),
    &Cancel::new(),
  )?)
}

/// The position floor's top-1 on `card`.
fn position_floor(card: &Scorecard) -> Option<f64> {
  card
    .metric(MetricName::Top(1))?
    .floors
    .iter()
    .find(|outcome| outcome.floor == FloorSpec::Position)
    .map(|outcome| outcome.value)
}

#[test]
fn one_shared_order_flags_every_reader_number_and_the_position_floor_finds_every_positive() -> TestResult {
  let (readings, embeddings) = cohort(|_, text| text)?;
  let card = card(&readings, &embeddings)?;
  let top1 = card.metric(MetricName::Top(1)).ok_or("top-1")?;

  assert_eq!(top1.basis.presentation, Some(Presentation::Locked { queries: 8 }));
  assert_eq!(position_floor(&card), Some(1.0), "position alone finds every positive");
  assert!(top1.to_string().contains("STIMULUS-AND-POSITION-LOCKED"), "{top1}");
  assert!(
    serde_json::to_string(&card)?.contains(r#""presentation":{"order":"stimulus_and_position_locked","queries":8}"#)
  );

  Ok(())
}

#[test]
fn shuffled_orders_unlock_the_queries_and_bring_the_position_floor_to_chance() -> TestResult {
  // Subject s sees text i at (2s + 1) i + s mod 8: three different orders, each a permutation.
  let (readings, embeddings) = cohort(|subject, text| ((2 * subject + 1) * text + subject) % STIMULI)?;
  let card = card(&readings, &embeddings)?;
  let top1 = card.metric(MetricName::Top(1)).ok_or("top-1")?;

  let Some(Presentation::Partial { locked, queries }) = top1.basis.presentation else {
    return Err(format!("{:?}", top1.basis.presentation).into());
  };
  let floor = position_floor(&card).ok_or("the position floor")?;

  assert_eq!(queries, 8);
  assert!(locked < queries, "{locked} of {queries}");
  assert!(floor < 0.5, "position no longer identifies the stimulus: {floor}");
  assert!(top1.to_string().contains(&format!("{locked} of 8 queries")), "{top1}");

  Ok(())
}

#[test]
fn readings_without_positions_say_so_and_text_galleries_carry_no_order() -> TestResult {
  let (readings, embeddings) = cohort(|_, text| text)?;
  let plain = Readings::new(readings.columns().clone())?;
  let unordered = card(&plain, &embeddings)?;

  assert_eq!(
    unordered.metric(MetricName::Top(1)).ok_or("top-1")?.basis.presentation,
    Some(Presentation::Unrecorded)
  );

  let texts: Vec<u64> = (1..=u64::from(STIMULI)).collect();
  let lengths = Gallery::text_lengths(&readings, &texts);
  let gallery = Gallery::text(GallerySpec::Text, &readings, &readings.rows_of(0), &texts, &lengths)?;

  assert_eq!(gallery.presentation(&[0, 1]), None);

  Ok(())
}
