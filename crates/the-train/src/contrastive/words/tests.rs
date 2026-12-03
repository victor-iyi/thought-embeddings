//! Word readings: each epoch's target is its own word, a step's plan scores each slot against the step's words, a
//! slot holds the epoch on its word, held-out subjects take the unknown slot, and a word-level program trains.

use serde_json::json;
use the_store::{Cancel, Store};
use the_view::{Role, UNSET, View, testing};

use super::{Pick, subject_slots, trained_words, word_plan, word_rows};
use crate::contrastive::state::tests::Result;
use crate::contrastive::{ContrastiveFit, Scorer, Text, fold_readings, prepare};
use crate::feed::LossMasks;
use crate::feed::windowed::slot_rows;
use crate::recipe::{Control, Exec, Recipe};
use crate::testing::{HashedText, scratch_spec, test_compute, windowed_recipe};

/// Sentences whose words recur, so a step's words have readers in several of its sentences.
const SHARED: [&str; 4] = ["the cat sat", "a dog ran far away", "the dog sat", "a cat ran"];

/// A word-level program over four positioned readers of [`SHARED`], fold 0 of leave one subject out, with the store it
/// reads kept alive.
struct Words {
  /// Keeps the store's folder alive.
  _root: tempfile::TempDir,
  /// The store.
  store: Store,
  /// The program, at update 0.
  program: ContrastiveFit,
}

/// [`Words`], built fresh: the windowed recipe at word level, scored on the text gallery.
fn words() -> Result<Words> {
  words_under(Control::None)
}

/// [`words`] under `control`.
fn words_under(control: Control) -> Result<Words> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_reading_cohort_of(&store, "shared", 1, &SHARED)?;

  let text = json!({ "kind": "text" });
  // The unit and the text level change together: a recipe with one at word level and not the other is refused.
  let mut value = windowed_recipe(&store, "shared")?.keyed_with_exec();
  value["view"]["unit"] = json!("word");
  value["text"]["level"] = json!("word");

  let recipe = Recipe::from_value(value)?
    .with("select.gallery", text.clone())?
    .with("eval.galleries", json!([text, { "kind": "vocab", "top": 250 }]))?
    .with("sampler.batch", json!(4))?
    .with("control", serde_json::to_value(control)?)?;
  let spec = scratch_spec(&store, "shared", &["read"], recipe, 0, 1)?;
  let cancel = Cancel::new();
  let inputs = prepare(&store, &spec, Text::Provider(&HashedText), &cancel)?;
  let stored = fold_readings(&store, &inputs.view, &inputs.frame, &spec.recipe, None, &cancel)?;
  let scorer = Scorer::load(&store, &inputs, stored, &cancel)?;
  let program = ContrastiveFit::new(&inputs, scorer, &Exec::default(), &test_compute()?)?;

  Ok(Words {
    _root: root,
    store,
    program,
  })
}

#[test]
fn word_targets_follow_each_epochs_word() -> Result<()> {
  let built = words()?;
  let program = &built.program;
  let frame = program.source.frame().frame();
  let targets = program
    .words
    .as_deref()
    .ok_or("a word-level program has word targets")?;
  let ids = &program.scorer.vectors.ids;

  assert_eq!(targets, word_rows(frame, ids).as_slice());

  let train = program.source.frame();
  let rows: Vec<u32> = train
    .train()
    .iter()
    .flat_map(|&unit| train.members(unit).to_vec())
    .collect();

  assert!(!rows.is_empty(), "training reads words");

  for row in rows {
    let word = frame.word(row).ok_or("a training epoch has a word")?;
    let target = targets[row as usize];

    assert_ne!(target, UNSET, "epoch {row} has a target");
    assert_eq!(ids[target as usize], word, "epoch {row}'s target is its own word");
  }

  Ok(())
}

#[test]
fn a_word_readings_vector_is_its_own_slot_of_its_sentence() -> Result<()> {
  let built = words()?;
  let frame = built.program.source.frame();
  let units = [frame.train()[0], UNSET, frame.train()[1]];
  let mut chosen = Vec::new();

  slot_rows(frame, &units, 6, &mut chosen)?;

  assert_eq!(chosen.len(), 18, "six slots a reading");
  assert!(
    chosen[6..12].iter().all(|&row| row == UNSET),
    "an unset reading has no slot"
  );

  for (slot, &row) in chosen.iter().enumerate().filter(|(_, row)| **row != UNSET) {
    assert_eq!(
      frame.frame().word_index(row),
      Some(u32::try_from(slot % 6)?),
      "slot {slot}"
    );
    assert!(
      frame.members(units[slot / 6]).contains(&row),
      "slot {slot} is its sentence's"
    );
  }

  // A word reading asked by its epoch row is picked from its sentence's slot.
  let asked: Vec<u32> = chosen.iter().copied().filter(|&row| row != UNSET).rev().collect();
  let (pick, sentences) = Pick::of(frame, &asked)?;

  assert_eq!(sentences.len(), 2, "two sentences hold the asked words");
  let mut rising = asked.clone();
  rising.sort_unstable();

  assert_eq!(pick.asked, rising, "asked rows are kept rising");

  Ok(())
}

#[test]
fn a_steps_word_plan_scores_each_slot_against_the_steps_words() -> Result<()> {
  let built = words()?;
  let program = &built.program;
  let frame = program.source.frame();
  let targets = program.words.as_deref().ok_or("word targets")?;
  let units: Vec<u32> = frame.train()[..3].to_vec();
  let mut chosen = Vec::new();
  slot_rows(frame, &units, 6, &mut chosen)?;

  let loss = LossMasks {
    same_task: false,
    min_candidates: 2,
    ..LossMasks::default()
  };
  let plan = word_plan(frame, &chosen, targets, &loss);
  let texts = plan
    .column
    .iter()
    .filter(|&&column| column != UNSET)
    .max()
    .map_or(0, |&top| top as usize + 1);

  assert_eq!(plan.units, chosen);

  for (slot, &row) in chosen.iter().enumerate() {
    if row == UNSET {
      assert_eq!(
        (plan.text[slot], plan.column[slot]),
        (UNSET, UNSET),
        "slot {slot} is padding"
      );
      continue;
    }

    let own = plan.column[slot] as usize;
    let flags = &plan.candidate[slot * texts..(slot + 1) * texts];

    assert_eq!(
      plan.text[slot], targets[row as usize],
      "slot {slot}'s target is its word's row"
    );
    assert_eq!(flags[own], 1, "slot {slot}'s own word is a candidate");
    assert!(
      flags.iter().all(|&flag| flag == 1),
      "every word of the step reads in the one task"
    );
  }

  // Two slots on one word share its column: a word is one candidate, never a repeat of itself.
  let mut seen = std::collections::HashMap::new();

  for (slot, &text) in plan.text.iter().enumerate().filter(|(_, text)| **text != UNSET) {
    assert_eq!(*seen.entry(text).or_insert(plan.column[slot]), plan.column[slot]);
  }

  Ok(())
}

#[test]
fn held_out_subjects_take_the_unknown_slot() -> Result<()> {
  let built = words()?;
  let source = &built.program.source;
  let frame = source.frame();
  let view = frame.frame();
  let slots = subject_slots(source);
  let mut trained: Vec<u32> = frame
    .train()
    .iter()
    .flat_map(|&unit| frame.members(unit))
    .filter_map(|&row| view.subject(row))
    .collect();
  trained.sort_unstable();
  trained.dedup();

  let mut unknown = 0;

  for &row in frame.epochs() {
    let slot = slots[usize::from(source.class(row))];
    let subject = view.subject(row).ok_or("an epoch has a subject")?;

    if let Ok(rank) = trained.binary_search(&subject) {
      assert_eq!(slot as usize, rank, "epoch {row}: a training subject's rank");
    } else {
      unknown += 1;
      assert_eq!(slot, UNSET, "epoch {row}: a subject training never read");
    }
  }

  assert!(unknown > 0, "the validators' epochs take the unknown slot");

  let held_out = View::open(&built.store, "shared")?;
  assert!(
    held_out.dataset().index().subjects.len() > trained.len(),
    "the fold holds a subject out"
  );

  Ok(())
}

#[test]
fn a_word_level_run_learns_one_target_per_word() -> Result<()> {
  let mut built = words()?;
  let program = &mut built.program;
  let cancel = Cancel::new();
  let readings = &program.scorer.readings;
  let validation = readings.with_role(Role::Validation);

  // A word reading is named by its epoch row, and its stimulus is that epoch's word.
  for &row in &validation {
    let epoch = readings.units[row];

    assert_eq!(
      Some(readings.readings.stimulus(row)),
      program.source.frame().frame().word(epoch),
      "reading {row}"
    );
  }

  for _ in 0..2 {
    program.update(&cancel)?;
  }

  let vectors = program.validation_vectors(&cancel)?;
  let card = program.scorer.score(
    &built.store,
    &program.validation.built,
    (&program.validation.model, 20),
    &vectors,
    &cancel,
  )?;

  assert_eq!(
    card.card.per_query.rank_percentile.len(),
    validation.len(),
    "one query per validation word"
  );
  assert!(program.done == 2, "two updates");

  Ok(())
}

#[test]
fn the_shuffled_control_moves_every_word_training_reads() -> Result<()> {
  let built = words_under(Control::Shuffled)?;
  let program = &built.program;
  let frame = program.source.frame();
  let targets = program.words.as_deref().ok_or("word targets")?;
  let moved = trained_words(frame, targets);
  let validated: Vec<usize> = frame
    .validation()
    .iter()
    .flat_map(|&unit| frame.members(unit))
    .map(|&row| targets[row as usize] as usize)
    .collect();

  // The fixture's words recur, so validation reads words training reads too: those move like every other.
  assert!(
    moved.iter().any(|word| validated.contains(word)),
    "a word both roles read is among the moved"
  );

  let dim = program.scorer.vectors.vectors.dim();
  let stored = program.scorer.stored_vectors()?;
  let stored = stored.as_slice::<f32>()?;
  let table: Vec<f32> = program
    .texts
    .clone()
    .into_data()
    .convert::<f32>()
    .try_to_vec()
    .map_err(|error| format!("{error:?}"))?;
  let row = |values: &[f32], at: usize| values[at * dim..(at + 1) * dim].to_vec();
  let words = table.len() / dim;
  let kept = (0..words).filter(|at| moved.binary_search(at).is_err());

  for at in kept {
    assert_eq!(
      row(&table, at),
      row(stored, at),
      "word {at}: training never reads it, so it stays"
    );
  }

  let mut before: Vec<Vec<u32>> = moved
    .iter()
    .map(|&at| row(stored, at).iter().map(|v| v.to_bits()).collect())
    .collect();
  let mut after: Vec<Vec<u32>> = moved
    .iter()
    .map(|&at| row(&table, at).iter().map(|v| v.to_bits()).collect())
    .collect();
  before.sort_unstable();
  after.sort_unstable();

  assert_eq!(before, after, "the moved rows are permuted among themselves");
  assert!(
    moved
      .iter()
      .filter(|at| validated.contains(at))
      .any(|&at| row(&table, at) != row(stored, at)),
    "a training word that validation also reads trains on another word's vector"
  );

  Ok(())
}
