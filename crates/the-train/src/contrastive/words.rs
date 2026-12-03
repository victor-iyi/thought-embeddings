//! Word readings (`view.unit = "word"`): every word epoch is a reading with its own target word, decoded from its own
//! slot of its sentence in the windowed layout.
//!
//! A step still draws sentences, and the model still reads each sentence's words side by side, so the word stack sees
//! a word's context; but the model's vector of every slot is a reading, scored against its own word's vector, and the
//! loss is one term per word. A word reading is named by its epoch row wherever a sentence reading is named by its
//! unit row, so the scorer, the embeddings and their labels read both alike.
//!
//! The other way, one reading per word with its sentence packed beside it, would lay a sentence out once for each of
//! its words in a step, encode it as often, and keep only one slot each time; this way each sentence is encoded once
//! and every slot of it counts.

use std::collections::HashMap;
use std::sync::Arc;

use burn::tensor::{Int, Tensor, TensorData};
use rayon::prelude::*;
use the_compute::Compute;
use the_nn::model::Model;
use the_store::{Cancel, Store};
use the_verdict::artifacts::{StoredUnitReadings, scored_readings, unit_readings, word_readings};
use the_view::{Frame, Role, UNSET, View};

use super::ContrastiveError;
use super::inputs::Inputs;
use super::score::Scorer;
use crate::error::TrainError;
use crate::feed::windowed::slot_rows;
use crate::feed::{FeedSource, LossMasks, StepPlan};
use crate::guard::TrainFrame;
use crate::recipe::{Control, Recipe, shuffle_rows};

/// The readings a run of `recipe` scores over `frame`: one per unit, or for word readings one per word epoch (named
/// by its epoch row). `scored` keeps only the readings with a role, and with `Some(true)` the fold's gallery-only
/// ones too; word readings are always kept so, since a word epoch without a role is never embedded.
///
/// # Errors
///
/// Verdict's errors for a frame that is not folded or readings that do not subset.
///
/// # Examples
///
/// The test `a_word_level_run_learns_one_target_per_word` in `contrastive::words::tests` scores its run over them.
pub(crate) fn fold_readings(
  store: &Store,
  view: &View,
  frame: &Frame,
  recipe: &Recipe,
  scored: Option<bool>,
  cancel: &Cancel,
) -> Result<StoredUnitReadings, TrainError> {
  if recipe.view.unit().is_word() {
    return Ok(word_readings(store, view, frame, scored.unwrap_or(true), cancel)?);
  }

  let units = unit_readings(store, view, frame, cancel)?;

  Ok(match scored {
    Some(gallery) => scored_readings(store, frame, units, gallery)?,
    None => units,
  })
}

/// Each epoch row's row of the word table (`ids`, the word targets' content ids, rising): the row of its word, or
/// [`UNSET`] for an epoch with no word or a word without a vector.
///
/// # Examples
///
/// The test `word_targets_follow_each_epochs_word` in `contrastive::words::tests` checks every row of a fold.
pub(crate) fn word_rows(frame: &Frame, ids: &[u64]) -> Vec<u32> {
  (0..frame.lengths().len())
    .into_par_iter()
    .map(|row| {
      let row = u32::try_from(row).unwrap_or(UNSET);

      frame
        .word(row)
        .and_then(|word| ids.binary_search(&word).ok())
        .and_then(|at| u32::try_from(at).ok())
        .unwrap_or(UNSET)
    })
    .collect()
}

/// The word table on the device, `[words, d_e]`, every word target as stored, and each epoch row's row of it
/// ([`word_rows`]).
///
/// Under the shuffled control the rows of every word training reads ([`trained_words`]) are permuted among themselves
/// with the run's seed. Only the training loss reads this table: validation and testing score through the stored
/// vectors, so a word they share with training keeps its true vector there.
///
/// # Errors
///
/// [`ContrastiveError::Text`] for a training or validation word without a vector, or a width that is not the
/// provider's; the store's error for targets that do not map.
pub(crate) fn word_table(
  inputs: &Inputs,
  frame: &TrainFrame,
  scorer: &Scorer,
  compute: &Compute,
) -> Result<(Tensor<2>, Arc<[u32]>), TrainError> {
  let ids = &scorer.vectors.ids;
  let dim = scorer.vectors.vectors.dim();

  if dim != inputs.text.dim {
    return Err(
      ContrastiveError::Text(format!(
        "the vectors are {dim} wide; the provider said {}",
        inputs.text.dim
      ))
      .into(),
    );
  }

  let rows = word_rows(frame.frame(), ids);

  // A word training or validation reads without a vector is an error, the first in epoch order.
  if let Some(&row) = frame.epochs().iter().find(|&&row| rows[row as usize] == UNSET) {
    let word = frame.frame().word(row).unwrap_or(0);

    return Err(ContrastiveError::Text(format!("word {word:016x} of epoch {row} has no vector")).into());
  }

  let file = scorer.stored_vectors()?;
  let mut values = file.as_slice::<f32>()?.to_vec();

  if values.is_empty() {
    values = vec![0.0; dim];
  }

  if inputs.spec.recipe.control == Control::Shuffled {
    shuffle_rows(&mut values, dim, &trained_words(frame, &rows), inputs.spec.seed);
  }

  let count = values.len() / dim;
  let table = Tensor::from_data(TensorData::new(values, [count, dim]), compute.device());

  Ok((table, rows.into()))
}

/// The rows of the word table (`rows`, each epoch row's, [`word_rows`]) that the words of the training role read,
/// rising and distinct: every one, a word validation or testing also reads included, so the shuffled control leaves
/// no training word on its own vector.
///
/// # Examples
///
/// The test `the_shuffled_control_moves_every_word_training_reads` in `contrastive::words::tests` checks a fold.
pub(crate) fn trained_words(frame: &TrainFrame, rows: &[u32]) -> Vec<usize> {
  let mut words: Vec<usize> = frame
    .train()
    .iter()
    .flat_map(|&unit| frame.members(unit))
    .map(|&row| rows[row as usize])
    .filter(|&word| word != UNSET)
    .map(|word| word as usize)
    .collect();
  words.sort_unstable();
  words.dedup();

  words
}

/// The loss plan of a step's word slots: `chosen` (each slot's epoch row, [`slot_rows`]) as its readings, each real
/// slot's target its word's row of the word table (`targets`, by epoch row), and the unique words of the step as its
/// texts.
///
/// Every other word of the step is a candidate of a slot (of its own task only, under `loss.same_task`), never a
/// repeat of its own word, which is one column: the length band of a sentence says nothing of a word. A slot with
/// fewer candidates than `loss.min_candidates` is counted as short.
///
/// # Examples
///
/// The test `a_steps_word_plan_scores_each_slot_against_the_steps_words` in `contrastive::words::tests` builds one
/// and checks its masks slot by slot.
pub(crate) fn word_plan(frame: &TrainFrame, chosen: &[u32], targets: &[u32], loss: &LossMasks) -> StepPlan {
  let view = frame.frame();
  let target = |row: u32| {
    if row == UNSET {
      UNSET
    } else {
      targets.get(row as usize).copied().unwrap_or(UNSET)
    }
  };

  let mut columns: HashMap<u32, u32> = HashMap::new();
  let mut text = Vec::with_capacity(chosen.len());
  let mut column = Vec::with_capacity(chosen.len());
  let mut task = Vec::with_capacity(chosen.len());

  for &row in chosen {
    let word = target(row);

    if word == UNSET {
      text.push(UNSET);
      column.push(UNSET);
      task.push(UNSET);
      continue;
    }

    let next = u32::try_from(columns.len()).unwrap_or(UNSET);

    text.push(word);
    column.push(*columns.entry(word).or_insert(next));
    task.push(view.task(row));
  }

  let texts = columns.len();

  // Each column's readers, by task: a candidate counts the slots of its word that the anchor may be scored against.
  let mut readers: Vec<HashMap<u32, u16>> = vec![HashMap::new(); texts];

  for (&column, &task) in column.iter().zip(&task).filter(|(column, _)| **column != UNSET) {
    let count = readers[column as usize].entry(task).or_default();
    *count = count.saturating_add(1);
  }

  let mut candidate = vec![0_u8; chosen.len() * texts];
  let mut count = vec![0_u16; chosen.len() * texts];

  // Each slot's row of flags is its own: the flags are the same at any thread count.
  let short: u32 = candidate
    .par_chunks_mut(texts.max(1))
    .zip(count.par_chunks_mut(texts.max(1)))
    .zip(column.par_iter().zip(&task))
    .filter(|(_, (column, _))| **column != UNSET)
    .map(|((candidates, counts), (&own, &anchor))| {
      let mut kept = 0_u32;

      for (word, (flag, readings)) in candidates.iter_mut().zip(counts.iter_mut()).enumerate() {
        let found = if loss.same_task {
          readers[word].get(&anchor).copied().unwrap_or(0)
        } else {
          readers[word].values().fold(0_u16, |sum, &n| sum.saturating_add(n))
        };

        if found > 0 || word == own as usize {
          *flag = 1;
          *readings = found.max(1);
          kept += 1;
        }
      }

      u32::from(kept < loss.min_candidates)
    })
    .sum();

  StepPlan {
    units: chosen.to_vec(),
    text,
    column,
    candidate,
    count,
    short_band: short,
    ..StepPlan::default()
  }
}

/// Each fit class's subject slot: the rank of its subject among the subjects of the fold's training role, or
/// [`UNSET`] (the subject layer's unknown slot) for a subject training never read.
///
/// A class is one recording under one fit group, so it has one subject; the slots are made from the fold alone, so
/// training and every later embedding of the run give a subject the same slot.
///
/// # Examples
///
/// The test `held_out_subjects_take_the_unknown_slot` in `contrastive::words::tests` reads the slots of a fold
/// that holds one subject out.
pub(crate) fn subject_slots(source: &FeedSource) -> Vec<u32> {
  let frame = source.frame();
  let view = frame.frame();
  let mut trained: Vec<u32> = view
    .role(Role::Train)
    .iter()
    .filter_map(|&row| view.subject(row))
    .collect();
  trained.sort_unstable();
  trained.dedup();

  let classes = frame
    .epochs()
    .iter()
    .map(|&row| usize::from(source.class(row)) + 1)
    .max()
    .unwrap_or(0);
  let mut slots = vec![UNSET; classes];

  for &row in frame.epochs() {
    let slot = view
      .subject(row)
      .and_then(|subject| trained.binary_search(&subject).ok())
      .and_then(|rank| u32::try_from(rank).ok())
      .unwrap_or(UNSET);

    slots[usize::from(source.class(row))] = slot;
  }

  slots
}

/// Sets the subject slot of every class of `source` in `model`'s subject layer ([`subject_slots`]); nothing for a
/// model without one.
///
/// # Examples
///
/// The test `held_out_subjects_take_the_unknown_slot` in `contrastive::words::tests` shows the slots it sets.
pub(crate) fn set_subjects(model: &mut Model, source: &FeedSource) {
  if let Model::Windowed(windowed) = model {
    windowed.set_subjects(&subject_slots(source));
  }
}

/// What an embedding of word readings picks out of its sentences' per-word vectors: the readings asked for (epoch
/// rows, rising), the order the picks were made in, and the slots of the batch at hand.
#[derive(Debug, Default)]
pub(crate) struct Pick {
  /// The epoch rows asked for, rising.
  asked: Vec<u32>,
  /// The epoch rows picked so far, in the order their vectors were queued.
  order: Vec<u32>,
  /// Each slot's epoch row in the batch at hand; scratch.
  chosen: Vec<u32>,
}

impl Pick {
  /// The pick of `rows` (epoch rows of `frame`, rising), and the units (sentences) to embed for them, in the order of
  /// their first row.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::Read`] for a row with no unit in the fold.
  pub(crate) fn of(frame: &TrainFrame, rows: &[u32]) -> Result<(Self, Vec<u32>), TrainError> {
    let view = frame.frame();
    let mut seen = std::collections::HashSet::new();
    let mut units = Vec::new();

    for &row in rows {
      let unit = view
        .unit(row)
        .ok_or_else(|| ContrastiveError::Read(format!("word epoch {row} has no sentence in the fold")))?;

      if seen.insert(unit) {
        units.push(unit);
      }
    }

    let mut asked = rows.to_vec();
    asked.sort_unstable();

    Ok((
      Self {
        asked,
        order: Vec::with_capacity(rows.len()),
        chosen: Vec::new(),
      },
      units,
    ))
  }

  /// The vectors of the asked readings among `z` (`[B * L, d]`, the per-word vectors of the readings `units`, `words`
  /// slots each), in slot order; `None` when the batch holds none of them.
  ///
  /// # Errors
  ///
  /// The errors of [`slot_rows`].
  pub(crate) fn select(
    &mut self,
    frame: &TrainFrame,
    units: &[u32],
    words: usize,
    z: Tensor<2>,
  ) -> Result<Option<Tensor<2>>, TrainError> {
    slot_rows(frame, units, words, &mut self.chosen)?;

    let mut index = Vec::new();

    for (at, &row) in self.chosen.iter().enumerate() {
      if row != UNSET && self.asked.binary_search(&row).is_ok() {
        index.push(i32::try_from(at).unwrap_or(i32::MAX));
        self.order.push(row);
      }
    }

    if index.is_empty() {
      return Ok(None);
    }

    let device = z.device();
    let count = index.len();
    let index = Tensor::<1, Int>::from_data(TensorData::new(index, [count]), &device);

    Ok(Some(z.select(0, index)))
  }

  /// `values` (`dim` per picked row, in pick order) laid out in the order the rows were asked for.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::Read`] when an asked row was never picked (an epoch that no slot holds) or picked twice.
  pub(crate) fn arrange(&self, rows: &[u32], values: &[f32]) -> Result<Vec<f32>, TrainError> {
    if self.order.len() != self.asked.len() {
      return Err(
        ContrastiveError::Read(format!(
          "{} of {} word epochs were laid out in a slot: an epoch a slot does not hold has no vector",
          self.order.len(),
          self.asked.len()
        ))
        .into(),
      );
    }

    let dim = values.len().checked_div(self.order.len()).unwrap_or(0);
    let at: HashMap<u32, usize> = self.order.iter().enumerate().map(|(at, &row)| (row, at)).collect();
    let mut out = Vec::with_capacity(rows.len() * dim);

    for row in rows {
      let &from = at
        .get(row)
        .ok_or_else(|| ContrastiveError::Read(format!("word epoch {row} was not embedded")))?;

      out.extend_from_slice(&values[from * dim..(from + 1) * dim]);
    }

    Ok(out)
  }
}

#[cfg(all(test, feature = "testing"))]
mod tests;
