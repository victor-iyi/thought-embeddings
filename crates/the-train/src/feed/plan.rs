//! [`StepPlan`]: one step as integers, built on the host from a batch of unit rows; and the [`Planner`] that builds
//! it.

use std::sync::Arc;

use the_view::UNSET;

use super::FeedError;
use super::ladder::{Ladder, Shape};
use crate::error::TrainError;
use crate::guard::{GuardError, TrainFrame};

/// How the loss's masks are drawn: the band and task rules of the contrastive loss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LossMasks {
  /// How far, in words, a candidate's length may be from its anchor's.
  pub band: u32,
  /// Whether candidates come from the anchor's own task only.
  pub same_task: bool,
  /// The fewest candidates an anchor needs before it is counted as short.
  pub min_candidates: u32,
}

impl Default for LossMasks {
  fn default() -> Self {
    Self {
      band: 1,
      same_task: true,
      min_candidates: 8,
    }
  }
}

/// The windows of one ladder shape.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TilePlan {
  /// Tokens per window (a multiple of the token step) and windows (a rung).
  pub shape: Shape,
  /// `[W]`: each window's epoch row; [`UNSET`] for a padding window.
  pub epochs: Vec<u32>,
  /// `[W]`: each window's first row in the resident arena; 0 for a padding window.
  pub start: Vec<u32>,
  /// `[W]`: each window's length in rows; 0 for a padding window.
  pub len: Vec<u32>,
  /// `[W]`: each window's class, its row of the fit and good-channel tables.
  pub class: Vec<u16>,
  /// `[W]`: each window's dropout row id, its epoch row; [`UNSET`] for a padding window.
  pub keys: Vec<u32>,
}

impl TilePlan {
  /// Empties the tile, keeping its buffers.
  fn clear(&mut self) {
    self.epochs.clear();
    self.start.clear();
    self.len.clear();
    self.class.clear();
    self.keys.clear();
  }

  /// Windows in the tile, padding included.
  #[must_use]
  pub fn windows(&self) -> usize {
    self.epochs.len()
  }
}

/// One step, as integers: a pure function of the frame, the fold, the seed, the epoch and the batch index.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepPlan {
  /// The step's update index: batches before it, over every epoch.
  pub update: u64,
  /// The epoch.
  pub epoch: u32,
  /// The batch's index in its epoch.
  pub index: u32,
  /// `[B]`: unit rows; [`UNSET`] pads a short batch.
  pub units: Vec<u32>,
  /// The temporal stage, one tile per ladder shape, in rising token order.
  pub tiles: Vec<TilePlan>,
  /// `[B * L]`: the row of the step's word table each word slot takes, or its zero row (the windows of every tile).
  pub place: Vec<u32>,
  /// `[B]`: windows (words) per reading.
  pub words: Vec<u16>,
  /// Word slots per reading, `L`.
  pub slots: u32,
  /// `[B]`: each reading's subject; [`UNSET`] for a padding row.
  pub subject: Vec<u32>,
  /// `[B]`: each reading's task; [`UNSET`] for a padding row.
  pub task: Vec<u32>,
  /// `[B]`: each reading's sentence word count; 0 when unknown.
  pub length: Vec<u16>,
  /// `[B]`: the content id of each reading's sentence or label; 0 for a padding row.
  pub stimulus: Vec<u64>,
  /// `[B]`: each reading's row of the text-target table (its stimulus row); [`UNSET`] for a padding row.
  pub text: Vec<u32>,
  /// `[B]`: the index of each reading's text among the step's `U` unique texts; [`UNSET`] for a padding row.
  pub column: Vec<u32>,
  /// `[B * U]`: 1 where text `u` is a candidate of anchor `b` (its own text, or one in its band and task that is not
  /// a near-duplicate of its own).
  pub candidate: Vec<u8>,
  /// `[B * U]`: readings of text `u` in the step where it is a candidate of anchor `b`, else 0.
  pub count: Vec<u16>,
  /// Anchors with fewer than the loss's fewest candidates: counted, never widened.
  pub short_band: u32,
  /// Readings per role in this step, indexed by [`Role`](the_view::Role): the test and calibration entries are 0.
  pub packed_by_role: [u32; 4],
  /// Windows left out because they hold more tokens than the ladder's most: counted, never truncated.
  pub refused: u32,
}

impl StepPlan {
  /// Readings in the step, padding included, `B`.
  #[must_use]
  pub fn rows(&self) -> usize {
    self.units.len()
  }

  /// Unique texts in the step, `U`.
  #[must_use]
  pub fn texts(&self) -> usize {
    self.candidate.len().checked_div(self.rows()).unwrap_or(0)
  }

  /// Windows of every tile, padding included: the word table's zero row.
  #[must_use]
  pub fn windows(&self) -> usize {
    self.tiles.iter().map(TilePlan::windows).sum()
  }

  /// Bytes the plan's buffers hold, for the feed's allocation check.
  pub(crate) fn capacity(&self) -> usize {
    (self.units.capacity()
      + self.place.capacity()
      + self.subject.capacity()
      + self.task.capacity()
      + self.text.capacity()
      + self.column.capacity())
      * size_of::<u32>()
      + (self.words.capacity() + self.length.capacity() + self.count.capacity()) * size_of::<u16>()
      + self.stimulus.capacity() * size_of::<u64>()
      + self.candidate.capacity()
      + self.tiles.capacity() * size_of::<TilePlan>()
      + self.tiles.iter().map(tile_capacity).sum::<usize>()
  }

  /// Empties the plan, keeping its buffers; its tiles go to `spare`.
  fn clear(&mut self, spare: &mut Vec<TilePlan>) {
    // Reversed, so the next step pops them in this step's order: tile `i` keeps reusing the same buffers.
    spare.extend(self.tiles.drain(..).rev().map(|mut tile| {
      tile.clear();
      tile
    }));

    for buffer in [
      &mut self.units,
      &mut self.place,
      &mut self.subject,
      &mut self.task,
      &mut self.text,
    ] {
      buffer.clear();
    }

    self.column.clear();
    self.words.clear();
    self.length.clear();
    self.stimulus.clear();
    self.candidate.clear();
    self.count.clear();
    self.short_band = 0;
    self.packed_by_role = [0; 4];
    self.refused = 0;
  }
}

/// One window of a step, before it is placed in a tile.
#[derive(Clone, Copy, Debug)]
struct Window {
  /// The reading it belongs to, a row of the batch.
  reading: usize,
  /// Its word slot in the reading.
  slot: usize,
  /// Its epoch row.
  row: u32,
  /// Its token class.
  class: u32,
}

/// Buffers a planner reuses from step to step.
#[derive(Debug, Default)]
pub(crate) struct PlanScratch {
  /// The step's windows.
  windows: Vec<Window>,
  /// Tiles kept for reuse.
  spare: Vec<TilePlan>,
  /// The step's unique texts: (stimulus row, task, length, readings).
  texts: Vec<(u32, u32, u16, u16)>,
  /// Each placed window's (word slot, row of the word table).
  placed: Vec<(usize, usize)>,
}

impl PlanScratch {
  /// Bytes the scratch holds, its spare tiles included, for the feed's allocation check.
  pub(crate) fn capacity(&self) -> usize {
    self.working_capacity()
      + self.spare.capacity() * size_of::<TilePlan>()
      + self.spare.iter().map(tile_capacity).sum::<usize>()
  }

  /// Bytes of the scratch's own buffers, its spare tiles left out: those come and go with the plans given back,
  /// so how many it holds depends on when they were.
  pub(crate) fn working_capacity(&self) -> usize {
    self.windows.capacity() * size_of::<Window>()
      + self.texts.capacity() * size_of::<(u32, u32, u16, u16)>()
      + self.placed.capacity() * size_of::<(usize, usize)>()
  }
}

/// Bytes a tile plan's buffers hold.
pub(crate) fn tile_capacity(tile: &TilePlan) -> usize {
  (tile.epochs.capacity() + tile.start.capacity() + tile.len.capacity() + tile.keys.capacity()) * 4
    + tile.class.capacity() * 2
}

/// Builds step plans for one frame: windows into ladder tiles, word places, the loss's masks.
#[derive(Clone, Debug)]
pub(crate) struct Planner {
  /// What training may see.
  pub(crate) frame: Arc<TrainFrame>,
  /// The tile shapes.
  pub(crate) ladder: Ladder,
  /// The loss's mask rules.
  pub(crate) loss: LossMasks,
  /// Each epoch row's class, indexed by row.
  pub(crate) class_of: Arc<[u16]>,
  /// Each epoch row's first row in the resident arena, indexed by row; [`UNSET`] for a row the arena lacks.
  pub(crate) arena_start: Arc<[u32]>,
}

impl Planner {
  /// Fills `plan` with batch `units` of step (`epoch`, `index`), update `update`, padded to `rows` readings.
  ///
  /// # Errors
  ///
  /// [`GuardError::Role`] for a unit that is not a training or validation unit; [`FeedError::Batch`] for more units
  /// than `rows`, or a count past a plan's integer types.
  pub(crate) fn plan(
    &self,
    (epoch, index, update): (u64, u64, u64),
    units: &[u32],
    rows: usize,
    plan: &mut StepPlan,
    scratch: &mut PlanScratch,
  ) -> Result<(), TrainError> {
    let rows = rows.max(1);

    if units.len() > rows {
      return Err(FeedError::Batch(format!("{} units for a step of {rows} readings", units.len())).into());
    }

    plan.clear(&mut scratch.spare);
    plan.update = update;
    plan.epoch = narrow(epoch, "epoch")?;
    plan.index = narrow(index, "batch index")?;

    self.readings(units, rows, plan, scratch)?;
    self.tiles(plan, scratch)?;
    self.losses(plan, scratch);

    Ok(())
  }

  /// The per-reading columns and the step's windows.
  fn readings(
    &self,
    units: &[u32],
    rows: usize,
    plan: &mut StepPlan,
    scratch: &mut PlanScratch,
  ) -> Result<(), TrainError> {
    scratch.windows.clear();

    for (reading, &unit) in units.iter().enumerate() {
      let info = self.frame.unit(unit).ok_or(GuardError::Role { unit })?;
      let mut slot = 0;

      if let Some(role) = info.role {
        plan.packed_by_role[role as usize] += 1;
      }

      for &row in self.frame.members(unit) {
        let tokens = self.ladder.tokens(self.frame.length(row));

        if tokens > self.ladder.max_tokens {
          plan.refused += 1;
          continue;
        }

        scratch.windows.push(Window {
          reading,
          slot,
          row,
          class: self.ladder.token_class(tokens),
        });
        slot += 1;
      }

      plan.units.push(unit);
      plan.words.push(narrow(slot as u64, "words of a reading")?);
      plan.subject.push(info.subject);
      plan.task.push(info.task);
      plan.length.push(u16::try_from(info.words).unwrap_or(u16::MAX));
      plan.stimulus.push(info.text);
      plan.text.push(info.stimulus);
    }

    for _ in units.len()..rows {
      plan.units.push(UNSET);
      plan.words.push(0);
      plan.subject.push(UNSET);
      plan.task.push(UNSET);
      plan.length.push(0);
      plan.stimulus.push(0);
      plan.text.push(UNSET);
    }

    Ok(())
  }

  /// The tiles, and each word slot's row of the word table.
  fn tiles(&self, plan: &mut StepPlan, scratch: &mut PlanScratch) -> Result<(), TrainError> {
    let rows = plan.units.len();
    let longest = plan.words.iter().copied().max().unwrap_or(0);
    let slots = self.ladder.words(u32::from(longest)) as usize;

    // Stable: inside a token class, windows keep reading and word order.
    scratch.windows.sort_by_key(|window| window.class);

    let mut table = 0_usize;
    scratch.placed.clear();

    for class in scratch.windows.chunk_by(|a, b| a.class == b.class) {
      let per_tile = self.ladder.windows_per_tile(class[0].class) as usize;

      for chunk in class.chunks(per_tile.max(1)) {
        let mut tile = scratch.spare.pop().unwrap_or_default();
        tile.shape = self
          .ladder
          .tile(class[0].class, narrow(chunk.len() as u64, "windows of a tile")?);

        for (at, window) in chunk.iter().enumerate() {
          tile.epochs.push(window.row);
          tile
            .start
            .push(self.arena_start.get(window.row as usize).copied().unwrap_or(UNSET));
          tile.len.push(self.frame.length(window.row));
          tile
            .class
            .push(self.class_of.get(window.row as usize).copied().unwrap_or(0));
          tile.keys.push(window.row);
          scratch.placed.push((window.reading * slots + window.slot, table + at));
        }

        let windows = tile.shape.windows as usize;
        tile.epochs.resize(windows, UNSET);
        tile.start.resize(windows, 0);
        tile.len.resize(windows, 0);
        tile.class.resize(windows, 0);
        tile.keys.resize(windows, UNSET);

        table += windows;
        plan.tiles.push(tile);
      }
    }

    plan.slots = narrow(slots as u64, "word slots")?;
    plan
      .place
      .resize(rows * slots, narrow(table as u64, "windows of a step")?);

    for &(slot, row) in &scratch.placed {
      plan.place[slot] = narrow(row as u64, "windows of a step")?;
    }

    Ok(())
  }

  /// Each reading's text column, the candidate mask, the counts and the short anchors.
  fn losses(&self, plan: &mut StepPlan, scratch: &mut PlanScratch) {
    scratch.texts.clear();

    for (reading, &unit) in plan.units.iter().enumerate() {
      if unit == UNSET {
        plan.column.push(UNSET);
        continue;
      }

      let stimulus = plan.text[reading];
      let column = if let Some(column) = scratch.texts.iter().position(|text| text.0 == stimulus) {
        column
      } else {
        scratch
          .texts
          .push((stimulus, plan.task[reading], plan.length[reading], 0));
        scratch.texts.len() - 1
      };

      scratch.texts[column].3 = scratch.texts[column].3.saturating_add(1);
      plan.column.push(u32::try_from(column).unwrap_or(UNSET));
    }

    let texts = scratch.texts.len();
    plan.candidate.resize(plan.units.len() * texts, 0);
    plan.count.resize(plan.units.len() * texts, 0);

    for (reading, &column) in plan.column.iter().enumerate() {
      if column == UNSET {
        continue;
      }

      let (stimulus, task, length) = (plan.text[reading], plan.task[reading], plan.length[reading]);
      let mut candidates = 0_u32;

      for (at, &(other, other_task, other_length, readings)) in scratch.texts.iter().enumerate() {
        let own = at == column as usize;
        let kept = own
          || ((!self.loss.same_task || other_task == task)
            && in_band(length, other_length, self.loss.band)
            && !self.frame.near(stimulus, other));

        if kept {
          plan.candidate[reading * texts + at] = 1;
          plan.count[reading * texts + at] = readings;
          candidates += u32::from(readings);
        }
      }

      if candidates < self.loss.min_candidates {
        plan.short_band += 1;
      }
    }
  }
}

/// Whether lengths `a` and `b` are within `band` words: two unknown lengths are one class, and an unknown length is
/// in no band of a known one.
fn in_band(a: u16, b: u16, band: u32) -> bool {
  match (a, b) {
    (0, 0) => true,
    (0, _) | (_, 0) => false,
    _ => u32::from(a.abs_diff(b)) <= band,
  }
}

/// `value` in a plan's narrower integer type.
///
/// # Errors
///
/// [`FeedError::Batch`] naming `what` when it does not fit.
fn narrow<T: TryFrom<u64>>(value: u64, what: &str) -> Result<T, TrainError> {
  T::try_from(value).map_err(|_| FeedError::Batch(format!("{what} ({value}) does not fit a step plan")).into())
}
