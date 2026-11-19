//! Unit members: they are in (word index, ordinal) order, one thread equals all cores, existing epochs keys are
//! unchanged, and each `cap_*` twin's samples equal its original's.

pub mod common;

use std::collections::BTreeMap;
use std::error::Error;
use std::time::Duration;

use common::{Fixture, TestResult, on_threads, scratch, shared, small_cohort, within};
use the_ir::EventKind;
use the_ir::layout::{NONE, event};
use the_store::Store;
use the_view::testing;
use the_view::{
  Batch, Epoch, Frame, Protocol, Signal, Split, UNSET, UnitMembers, View, ViewError, epoch, segment, unit_column,
};

/// The datasets the tests that only read share.
const SHARED: [(&str, Fixture); 5] = [
  ("cohort", small_cohort),
  ("readers", testing::readers),
  ("trials", testing::trial_cohort),
  ("reading", testing::reading),
  ("reading_cohort", testing::reading_cohort),
];

// The fixtures are keyed by the whole lock (`Producer::built_in`), so every key below moves with any change of
// `Cargo.lock`. Pin them again only when the lock is the one input that changed since they last held.
/// Every existing fixture, the epochs it is read through, and the key those epochs had before units were added.
fn pinned() -> Vec<(&'static str, Fixture, EventKind, &'static str)> {
  vec![
    (
      "trials",
      testing::trials,
      EventKind::Trial,
      "902345d225dd3f14276a327f92386fed1ffe93b0670fa13126668627a11f185f",
    ),
    (
      "trial_cohort",
      testing::trial_cohort,
      EventKind::Trial,
      "7831e9e9d7be15bc286bbb6c1e0d01d9c4585b70798da0c2f1a1192e0c7b72d3",
    ),
    (
      "reading",
      testing::reading,
      EventKind::Fixation,
      "28c5794e7594647874ddd060a52d171e9d501990cdef8ed47273dfda1a5790ee",
    ),
    (
      "readers",
      testing::readers,
      EventKind::Sentence,
      "cbc8e649b38e05e1a95c9e7b724006d40c9c94a2360f3b8c34519fca12d17e18",
    ),
    (
      "partial_readers",
      testing::partial_readers,
      EventKind::Sentence,
      "7af49d518b9d63bff5fbbffde1a383d98676d93c6d8bff3c43c6e8468388f5dd",
    ),
    (
      "shifted_readers",
      testing::shifted_readers,
      EventKind::Sentence,
      "ca1b39740bea4a68645c146e8c6f112d0b01aba14d6ef8fb9959d5786cd761f3",
    ),
    (
      "odd_readers",
      testing::odd_readers,
      EventKind::Sentence,
      "678ab12c662096c198d983bcf23c9f46f601a3f23fccafce8fcb70c14a7770e1",
    ),
    (
      "sparse_readers",
      testing::sparse_readers,
      EventKind::Sentence,
      "dceda196d1faa36cdefd96156c10fd5829b30d2220e9eea543cad4e77cd4a2a9",
    ),
    (
      "blocks",
      testing::blocks,
      EventKind::Trial,
      "382574bf011de6bf82d2b52f2c2497fd802464688f205cedddfac1748e39ce68",
    ),
    (
      "dropouts",
      testing::dropouts,
      EventKind::Trial,
      "a4fd94f29db2641eb23d7dbf971483607f6bd0c61f9d131232b6c4364f9222d8",
    ),
    (
      "cohort",
      small_cohort,
      EventKind::Fixation,
      "7d2c971d3815f04ce0bb024ee3ef73b0b7f424f4ebf120e6af7801655de3206a",
    ),
  ]
}

/// Dataset `id`'s frame over epochs anchored on `anchor`, inside fold 0 of a LOSO split of `unit`s.
fn folded(store: &Store, id: &str, anchor: EventKind, unit: EventKind) -> Result<Frame, Box<dyn Error>> {
  let view = View::open(store, id)?;
  let epochs = view.epochs(&Epoch::new(anchor, "eeg"))?;
  let masks = view.masks(&epochs, unit)?;
  let splits = view.splits(&Split::new(Protocol::Loso, unit))?;

  Ok(view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?)
}

/// The foldable shapes: fixations of a sentence (twice), whole sentences, and trials.
///
/// `reading_cohort` holds a regression: in one sentence a later word's event is written before an earlier word's, so
/// its epochs table holds that sentence's fixations out of word order, and only the frame's own sort puts them in it.
fn shapes(store: &Store) -> Result<Vec<(&'static str, Frame)>, Box<dyn Error>> {
  Ok(vec![
    (
      "cohort",
      folded(store, "cohort", EventKind::Fixation, EventKind::Sentence)?,
    ),
    (
      "readers",
      folded(store, "readers", EventKind::Sentence, EventKind::Sentence)?,
    ),
    ("trials", folded(store, "trials", EventKind::Trial, EventKind::Trial)?),
    (
      "reading_cohort",
      folded(store, "reading_cohort", EventKind::Fixation, EventKind::Sentence)?,
    ),
  ])
}

/// Every per-epoch value the unit accessors give, row by row: what must not depend on the thread count.
type Values = (UnitMembers, Vec<(Option<u32>, u32, u32, u32)>);

/// The frame's members and its per-epoch unit values.
fn values(frame: &Frame) -> Result<Values, ViewError> {
  let rows = frame
    .all()
    .iter()
    .map(|&row| {
      (
        frame.word_index(row),
        frame.ordinal(row),
        frame.unit_words(row),
        frame.task(row),
      )
    })
    .collect();

  Ok((frame.unit_members()?, rows))
}

#[test]
fn the_epochs_key_of_every_fixture_is_unchanged() -> TestResult {
  let fixtures = pinned();
  let datasets: Vec<(&str, Fixture)> = fixtures.iter().map(|&(id, build, _, _)| (id, build)).collect();
  let (_root, store) = scratch(&datasets)?;

  for (id, _, anchor, key) in &fixtures {
    let epochs = View::open(&store, id)?.epochs(&Epoch::new(*anchor, "eeg"))?;

    assert_eq!(epochs.key().to_string(), *key, "{id}'s epochs moved");
  }

  Ok(())
}

#[test]
fn members_are_in_word_index_then_ordinal_order_and_each_held_epoch_is_a_member_once() -> TestResult {
  let scratch = shared(&SHARED)?;

  for (id, frame) in shapes(&scratch.1)? {
    let members = frame.unit_members()?;
    let mut seen = Vec::new();

    for &unit in members.units() {
      let these = members.of(unit);
      assert!(!these.is_empty(), "{id}: unit {unit} is listed with no member");

      let order: Vec<(Option<u32>, u32, u32)> = these
        .iter()
        .map(|&row| (frame.word_index(row), frame.ordinal(row), row))
        .collect();

      assert!(
        order.is_sorted(),
        "{id}: unit {unit}'s members are out of order: {order:?}"
      );
      assert!(
        these.iter().all(|&row| frame.unit(row) == Some(unit)),
        "{id}: a member of another unit"
      );

      seen.extend_from_slice(these);
    }

    seen.sort_unstable();

    let held: Vec<u32> = frame
      .all()
      .iter()
      .copied()
      .filter(|&row| frame.unit(row).is_some() && frame.length(row) > Some(0))
      .collect();

    assert_eq!(
      seen, held,
      "{id}: every held epoch of positive length with a unit, once"
    );
    assert!(members.units().is_sorted(), "{id}: units rise");
    assert!(members.of(UNSET).is_empty(), "{id}: no such unit");

    // Where a sentence holds its fixations, the order above was checked on units of several members.
    if matches!(id, "cohort" | "reading_cohort") {
      assert!(
        members.units().iter().any(|&unit| members.of(unit).len() > 1),
        "{id}: a unit with several members"
      );
    }

    // Where rows are out of word order, the order above is the frame's sort, not the rows' own order.
    if id == "reading_cohort" {
      assert!(
        members.units().iter().any(|&unit| !members.of(unit).is_sorted()),
        "{id}: a unit whose members are not in row order"
      );
    }
  }

  Ok(())
}

#[test]
fn a_sentence_holds_its_fixations_word_by_word_and_a_trial_or_a_sentence_epoch_is_alone() -> TestResult {
  let scratch = shared(&SHARED)?;
  let shapes = shapes(&scratch.1)?;

  // Words 0 to 4 of a cohort sentence are fixated 0, 1, 2, 3 and 0 times.
  let (_, cohort) = &shapes[0];
  let members = cohort.unit_members()?;

  for &unit in members.units() {
    let these = members.of(unit);

    let words: Vec<Option<u32>> = these.iter().map(|&row| cohort.word_index(row)).collect();
    let ordinals: Vec<u32> = these.iter().map(|&row| cohort.ordinal(row)).collect();

    assert_eq!(words, [1, 2, 2, 3, 3, 3].map(Some));
    assert_eq!(ordinals, [0, 0, 1, 0, 1, 2]);
    assert!(these.iter().all(|&row| cohort.unit_words(row) == 5));
  }

  // Readers and trials: one epoch per unit, with no word order and no words.
  for (id, frame) in shapes.iter().filter(|(id, _)| matches!(*id, "readers" | "trials")) {
    let members = frame.unit_members()?;

    assert!(!members.is_empty());

    for &unit in members.units() {
      let &[row] = members.of(unit) else {
        return Err(format!("{id}: unit {unit} has {} members", members.of(unit).len()).into());
      };

      assert_eq!(
        (frame.word_index(row), frame.ordinal(row), frame.unit_words(row)),
        (None, 0, 0),
        "{id}"
      );
    }
  }

  Ok(())
}

#[test]
fn word_index_ordinal_and_unit_words_agree_with_the_events_on_reading_and_members_need_a_fold() -> TestResult {
  let scratch = shared(&SHARED)?;
  let view = View::open(&scratch.1, "reading")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;
  let frame = view.frame(&epochs, &Signal::default())?;

  // Each (recording, word)'s epochs, by their first sample: the time order an ordinal follows.
  let mut groups: BTreeMap<(i64, i64), Vec<(i64, u32)>> = BTreeMap::new();

  for &row in frame.all() {
    let found = epochs.table()[row as usize];
    let first = epochs.segments()[usize::try_from(found[epoch::FIRST])?];

    groups
      .entry((found[epoch::RECORDING], found[epoch::GROUP]))
      .or_default()
      .push((first[segment::START], row));
  }

  for ((_, group), mut rows) in groups {
    rows.sort_unstable();

    for (ordinal, &(_, row)) in rows.iter().enumerate() {
      let (recording, at) = epochs.at_row(row as usize).ok_or("a held row")?;
      let events = recording.recording().events()?;
      let written = events[usize::try_from(group)?][event::WORD_INDEX];

      assert_ne!(written, NONE, "a fixation's group is a word");
      assert_eq!(frame.word_index(row), Some(u32::try_from(written)?));
      assert_eq!(frame.ordinal(row), u32::try_from(ordinal)?, "row {row}");
      assert_eq!(frame.unit_words(row), recording.word_count(at)?);
      assert_eq!(frame.task(row), UNSET, "no fold, no unit");
    }
  }

  // The fixture's sentences hold 3, 5 and 2 words; every fixation is in one of them.
  assert!(
    frame
      .all()
      .iter()
      .all(|&row| [3, 5, 2].contains(&frame.unit_words(row)))
  );
  assert!(
    matches!(frame.unit_members(), Err(ViewError::Request(_))),
    "outside a fold"
  );
  assert_eq!(
    (
      frame.word_index(u32::MAX),
      frame.ordinal(u32::MAX),
      frame.unit_words(u32::MAX)
    ),
    (None, 0, 0)
  );

  Ok(())
}

#[test]
fn an_epochs_task_is_its_units_task_in_the_splits_numbering() -> TestResult {
  let scratch = shared(&SHARED)?;
  let view = View::open(&scratch.1, "readers")?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
  let frame = folded(&scratch.1, "readers", EventKind::Sentence, EventKind::Sentence)?;

  let mut tasks = std::collections::BTreeSet::new();

  for &row in frame.all() {
    let Some(unit) = frame.unit(row) else {
      assert_eq!(frame.task(row), UNSET);
      continue;
    };

    let task = frame.task(row);
    assert_eq!(task, splits.unit_columns()[unit as usize][unit_column::TASK]);

    let (recording, _) = frame.epochs().at_row(row as usize).ok_or("a held row")?;
    assert_eq!(splits.task_names()[task as usize], recording.recording().meta().id.task);

    tasks.insert(task);
  }

  assert_eq!(tasks.len(), 2, "both tasks, read and listen");

  Ok(())
}

#[test]
fn members_and_unit_values_are_the_same_on_one_thread_and_on_all_cores() -> TestResult {
  let scratch = shared(&SHARED)?;

  for (id, frame) in shapes(&scratch.1)? {
    let one = on_threads(1, || values(&frame))??;
    let all = values(&frame)?;

    assert_eq!(one, all, "{id}");
  }

  Ok(())
}

#[test]
fn unit_words_asked_for_from_a_parallel_loop_finish() -> TestResult {
  use rayon::prelude::*;

  // Each round opens the frame again, so no recording has its word counts yet and the first asks come from inside
  // the loop. A lock held across the count's own parallel pass would hang a round; the deadline turns that into a
  // failure.
  within(Duration::from_secs(120), || {
    let pool = rayon::ThreadPoolBuilder::new()
      .num_threads(8)
      .build()
      .map_err(|e| e.to_string())?;
    let (_root, store) = scratch(&[("reading_cohort", testing::reading_cohort)]).map_err(|e| e.to_string())?;

    for _ in 0..64 {
      let frame =
        folded(&store, "reading_cohort", EventKind::Fixation, EventKind::Sentence).map_err(|e| e.to_string())?;
      let rows = u32::try_from(frame.epochs().len()).map_err(|e| e.to_string())?;

      let words: Vec<u32> = pool.install(|| (0..rows).into_par_iter().map(|row| frame.unit_words(row)).collect());
      let alone: Vec<u32> = (0..rows).map(|row| frame.unit_words(row)).collect();

      if words != alone || words.iter().all(|&count| count == 0) {
        return Err(format!("word counts {words:?}, read alone {alone:?}"));
      }
    }

    Ok(())
  })
}

/// Every epoch of dataset `id`, read through `anchor` and packed whole: samples, offsets and validity.
fn packed(store: &Store, id: &str, anchor: EventKind, signal: &Signal) -> Result<Batch, Box<dyn Error>> {
  let view = View::open(store, id)?;
  let frame = view.frame(&view.epochs(&Epoch::new(anchor, "eeg"))?, signal)?;
  let mut batch = Batch::default();

  frame.pack(frame.all(), None, &mut batch)?;

  Ok(batch)
}

#[test]
fn a_positioned_twin_holds_its_originals_samples() -> TestResult {
  let twins: [(Fixture, Fixture, EventKind); 3] = [
    (testing::reading, testing::cap_reading, EventKind::Fixation),
    (testing::readers, testing::cap_readers, EventKind::Sentence),
    (testing::trial_cohort, testing::cap_trial_cohort, EventKind::Trial),
  ];

  let signals = [
    Signal::default(),
    Signal::default().reference(the_view::Reference::Average).rate(250.0),
  ];

  for (original, twin, anchor) in twins {
    let (_root, store) = scratch(&[("original", original), ("twin", twin)])?;

    for signal in &signals {
      let (a, b) = (
        packed(&store, "original", anchor, signal)?,
        packed(&store, "twin", anchor, signal)?,
      );
      let bits = |batch: &Batch| batch.samples().iter().map(|value| value.to_bits()).collect::<Vec<_>>();

      assert!(!a.is_empty());
      assert_eq!(bits(&a), bits(&b), "{anchor:?} at {signal:?}");
      assert_eq!(
        (a.offsets(), a.valid(), a.epochs()),
        (b.offsets(), b.valid(), b.epochs())
      );
    }
  }

  Ok(())
}
