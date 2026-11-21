//! [`StepMasks`]: a step plan's loss masks as device tensors: their host half ([`MaskTables`]) built once per step
//! (on the feed's worker, for a training step), their tensors uploaded, or cut from the step's side table.

use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use the_view::UNSET;

use super::ObjectiveError;
use crate::feed::StepPlan;

/// The loss masks of one step on the device: which unique texts each anchor is scored against, and the counts that
/// make the `[B, U]` logits equal the `[B, B]` ones.
///
/// A reading is real when it has a column and its own text counts at least one reading; every other row is padding
/// and takes no part in the loss. Built from the plan's host masks, which the planner drew from lengths, tasks and
/// stimuli.
#[derive(Clone, Debug)]
pub struct StepMasks {
  /// Readings in the step, padding included, `B`.
  pub rows: usize,
  /// Unique texts in the step, `U`.
  pub texts: usize,
  /// Real readings, `|V|`: the anchors both directions average over.
  pub anchors: u32,
  /// Anchors with fewer candidates than the loss asks for: counted, never widened.
  pub short_band: u32,
  /// `[U]`: each column's row of the text-target table.
  pub text_rows: Vec<u32>,
  /// `[B, U]`: the texts anchor `i` is scored against, its own included; false on a padding row.
  pub(crate) keep: Tensor<2, Bool>,
  /// `[B, U]`: `ln c[i, u]`, the log of the readings of text `u` in anchor `i`'s candidates, where kept; else 0.
  pub(crate) offset: Tensor<2>,
  /// `[B, U]`: each real reading's own text.
  pub(crate) own: Tensor<2, Bool>,
  /// `[B, U]`: the readings text `u` is scored against: real ones of that text or with it as a candidate.
  pub(crate) rival: Tensor<2, Bool>,
  /// `[B, 1]`: false on a padding row.
  pub(crate) real: Tensor<2, Bool>,
  /// `[B, 1]`: 1 on a real row, 0 on padding.
  pub(crate) weight: Tensor<2>,
  /// `[1, U]`: real readings of each text, the times its text-to-EEG term counts.
  pub(crate) readers: Tensor<2>,
  /// `[U]`: [`text_rows`](Self::text_rows) on the device, when they came with the step's side table.
  pub(crate) text_index: Option<Tensor<1, Int>>,
}

/// The host half of a step's loss masks: what [`StepMasks::new`] uploads, before any float is made from it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct MaskTables {
  /// Readings in the step, padding included, `B`.
  pub(crate) rows: usize,
  /// Unique texts in the step, `U`.
  pub(crate) texts: usize,
  /// Real readings.
  pub(crate) anchors: u32,
  /// Anchors with fewer candidates than the loss asks for.
  pub(crate) short_band: u32,
  /// `[U]`: each column's row of the text-target table.
  pub(crate) text_rows: Vec<u32>,
  /// `[B, U]`: the texts anchor `i` is scored against.
  pub(crate) keep: Vec<bool>,
  /// `[B, U]`: `c[i, u]` where kept, else 0: the offset is its log, and 0 where not kept.
  pub(crate) count: Vec<u16>,
  /// `[B, U]`: each real reading's own text.
  pub(crate) own: Vec<bool>,
  /// `[B, U]`: the readings text `u` is scored against.
  pub(crate) rival: Vec<bool>,
  /// `[B]`: false on a padding row.
  pub(crate) real: Vec<bool>,
  /// `[U]`: real readings of each text.
  pub(crate) readers: Vec<u32>,
}

impl MaskTables {
  /// The loss masks of `plan` on the host.
  ///
  /// # Errors
  ///
  /// [`ObjectiveError::Plan`] when the plan's masks are not `[B, U]`, a column is at or past `U`, a text has no
  /// table row, or no reading is real.
  pub(crate) fn of(plan: &StepPlan) -> Result<Self, ObjectiveError> {
    let rows = plan.rows();
    let texts = plan.texts();

    check_shapes(plan, rows, texts)?;

    let column = |reading: usize| plan.column[reading] as usize;
    let real_row = |reading: usize| plan.column[reading] != UNSET && plan.count[reading * texts + column(reading)] > 0;

    let mut keep = vec![false; rows * texts];
    let mut count = vec![0_u16; rows * texts];
    let mut own = vec![false; rows * texts];
    let mut rival = vec![false; rows * texts];
    let mut real = vec![false; rows];
    let mut readers = vec![0_u32; texts];
    let mut text_rows = vec![UNSET; texts];

    // Sequential: `B * U` flags are far too few to pay for a dispatch.
    for reading in (0..rows).filter(|&reading| real_row(reading)) {
      let at = reading * texts;

      real[reading] = true;
      own[at + column(reading)] = true;
      readers[column(reading)] += 1;
      text_rows[column(reading)] = plan.text[reading];

      for text in 0..texts {
        let candidate = plan.candidate[at + text] != 0 || text == column(reading);
        let readings = plan.count[at + text];

        rival[at + text] = candidate;

        if candidate && readings > 0 {
          keep[at + text] = true;
          count[at + text] = readings;
        }
      }
    }

    let anchors = real.iter().filter(|&&flag| flag).count();

    if anchors == 0 {
      return Err(ObjectiveError::Plan("a step with no real reading".to_owned()));
    }

    if let Some(text) = text_rows.iter().position(|&row| row == UNSET) {
      return Err(ObjectiveError::Plan(format!("text column {text} has no real reading")));
    }

    Ok(Self {
      rows,
      texts,
      anchors: u32::try_from(anchors).map_err(|_| ObjectiveError::Plan(format!("{anchors} anchors")))?,
      short_band: plan.short_band,
      text_rows,
      keep,
      count,
      own,
      rival,
      real,
      readers,
    })
  }
}

/// The device tables of a step's loss masks, cut from a packed side table: [`StepMasks::from_tables`] makes the
/// masks from them.
#[derive(Debug)]
pub(crate) struct MaskTensors {
  /// `[B, U]` keep flags.
  pub(crate) keep: Tensor<2, Bool>,
  /// `[B, U]` own flags.
  pub(crate) own: Tensor<2, Bool>,
  /// `[B, U]` rival flags.
  pub(crate) rival: Tensor<2, Bool>,
  /// `[B, 1]` real flags.
  pub(crate) real: Tensor<2, Int>,
  /// `[B, U]`: the count where kept, else 0: the row of the log table each offset takes.
  pub(crate) index: Tensor<2, Int>,
  /// `[1, U]` reader counts.
  pub(crate) readers: Tensor<2, Int>,
  /// `[U]`: each column's row of the text-target table.
  pub(crate) text_index: Tensor<1, Int>,
}

impl StepMasks {
  /// The masks of `plan` on `device` (the run's device, not its autodiff twin).
  ///
  /// # Errors
  ///
  /// [`ObjectiveError::Plan`] when the plan's masks are not `[B, U]`, a column is at or past `U`, a text has no
  /// table row, or no reading is real.
  pub fn new(plan: &StepPlan, device: &Device) -> Result<Self, ObjectiveError> {
    let tables = MaskTables::of(plan)?;
    let (rows, texts) = (tables.rows, tables.texts);

    let offset: Vec<f32> = tables
      .count
      .iter()
      .map(|&count| if count > 0 { f32::from(count).ln() } else { 0.0 })
      .collect();
    let weight: Vec<f32> = tables.real.iter().map(|&flag| f32::from(u8::from(flag))).collect();
    // Exact: a step holds far fewer than 2^24 readings.
    #[expect(clippy::cast_precision_loss, reason = "a count of readings, far below 2^24")]
    let readers: Vec<f32> = tables.readers.iter().map(|&count| count as f32).collect();

    Ok(Self {
      rows,
      texts,
      anchors: tables.anchors,
      short_band: tables.short_band,
      keep: tensor(tables.keep, [rows, texts], device),
      offset: tensor(offset, [rows, texts], device),
      own: tensor(tables.own, [rows, texts], device),
      rival: tensor(tables.rival, [rows, texts], device),
      real: tensor(tables.real, [rows, 1], device),
      weight: tensor(weight, [rows, 1], device),
      readers: tensor(readers, [1, texts], device),
      text_index: None,
      text_rows: tables.text_rows,
    })
  }

  /// The masks of a step whose host half is `tables` (its flag and count vectors left unread) and whose device
  /// tables are `tensors`, cut from the step's side table; `ln_table` is `[c] -> ln c`, with `ln_table[0] = 0`.
  ///
  /// Every tensor equals the one [`new`](Self::new) uploads: the flags and counts are the same integers, and each
  /// offset is the host's `ln` of its count, selected from a table the host made.
  pub(crate) fn from_tables(tables: MaskTables, tensors: MaskTensors, ln_table: &Tensor<1>) -> Self {
    let (rows, texts) = (tables.rows, tables.texts);
    let index = tensors.index.reshape([rows * texts]);
    let offset = ln_table.clone().select(0, index).reshape([rows, texts]);

    Self {
      rows,
      texts,
      anchors: tables.anchors,
      short_band: tables.short_band,
      text_rows: tables.text_rows,
      keep: tensors.keep,
      offset,
      own: tensors.own,
      rival: tensors.rival,
      real: tensors.real.clone().equal_elem(1),
      weight: tensors.real.float(),
      readers: tensors.readers.float(),
      text_index: Some(tensors.text_index),
    }
  }

  /// The step's unique texts, `[U, d_e]`: the rows of `table` (the text-target table, unit rows) its columns name.
  ///
  /// # Panics
  ///
  /// When a column's row is past the end of `table`.
  #[must_use]
  pub fn texts(&self, table: &Tensor<2>) -> Tensor<2> {
    if let Some(index) = &self.text_index {
      return table.clone().select(0, index.clone());
    }

    let device = table.device();
    let rows: Vec<i32> = self
      .text_rows
      .iter()
      .map(|&row| i32::try_from(row).unwrap_or(i32::MAX))
      .collect();
    let index = Tensor::<1, Int>::from_data(TensorData::new(rows, [self.texts]), &device);

    table.clone().select(0, index)
  }
}

/// Checks that `plan`'s columns and masks are `[B]` and `[B, U]`, and every column below `U`.
fn check_shapes(plan: &StepPlan, rows: usize, texts: usize) -> Result<(), ObjectiveError> {
  let fail = |what: String| Err(ObjectiveError::Plan(what));

  if plan.column.len() != rows || plan.text.len() != rows {
    return fail(format!(
      "{} columns and {} text rows for {rows} readings",
      plan.column.len(),
      plan.text.len()
    ));
  }

  if plan.candidate.len() != rows * texts || plan.count.len() != rows * texts {
    return fail(format!(
      "{} candidate and {} count flags for [{rows}, {texts}]",
      plan.candidate.len(),
      plan.count.len()
    ));
  }

  if let Some(column) = plan
    .column
    .iter()
    .find(|&&column| column != UNSET && column as usize >= texts)
  {
    return fail(format!("column {column} at or past U = {texts}"));
  }

  Ok(())
}

/// `values` as a tensor of `shape` on `device`, of whichever kind the caller names.
fn tensor<E: burn::tensor::Element, K: burn::tensor::kind::Basic, const D: usize>(
  values: Vec<E>,
  shape: [usize; D],
  device: &Device,
) -> Tensor<D, K> {
  Tensor::from_data(TensorData::new(values, shape), device)
}
