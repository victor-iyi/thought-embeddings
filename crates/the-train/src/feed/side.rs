//! A step's side table: every integer table of its batches and its loss masks packed into one buffer on the worker,
//! uploaded once on the device thread and cut there into the tensors each part reads.

use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use the_view::UNSET;

use super::FeedError;
use super::plan::StepPlan;
use crate::error::TrainError;
use crate::objective::{MaskTables, MaskTensors};

/// Integer tables packed end to end, each 32 bits wide, and where each one starts; read back in the order they were
/// written.
#[derive(Debug, Default)]
pub(crate) struct SideTable {
  /// Every table's values, end to end.
  values: Vec<i32>,
  /// Each table's (start, length) in `values`, in the order they were written.
  ranges: Vec<(usize, usize)>,
}

impl SideTable {
  /// Empties the table, keeping its buffers.
  pub(crate) fn clear(&mut self) {
    self.values.clear();
    self.ranges.clear();
  }

  /// Whether no table was written.
  pub(crate) fn is_empty(&self) -> bool {
    self.ranges.is_empty()
  }

  /// Bytes the buffers hold.
  pub(crate) fn capacity(&self) -> usize {
    self.values.capacity() * size_of::<i32>() + self.ranges.capacity() * size_of::<(usize, usize)>()
  }

  /// Appends one table.
  fn push(&mut self, values: impl IntoIterator<Item = i32>) {
    let start = self.values.len();
    self.values.extend(values);
    self.ranges.push((start, self.values.len() - start));
  }

  /// Appends a table of ids, each kept bit for bit as a 32-bit integer, as `upload_keys` keeps them.
  fn ids(&mut self, values: &[u32]) {
    #[expect(
      clippy::cast_possible_wrap,
      reason = "the ids keep their bits; the device reads them as unsigned"
    )]
    self.push(values.iter().map(|&value| value as i32));
  }

  /// Appends a table of flags, 1 for true.
  fn flags(&mut self, values: impl IntoIterator<Item = bool>) {
    self.push(values.into_iter().map(i32::from));
  }

  /// Writes the tables of a batch of `plan`: per tile its starts, lengths, classes and keys; then the word places,
  /// the word mask and the readings' keys.
  pub(crate) fn batch(&mut self, plan: &StepPlan) {
    for tile in &plan.tiles {
      self.ids(&tile.start);
      self.ids(&tile.len);
      self.push(tile.class.iter().map(|&class| i32::from(class)));
      self.ids(&tile.keys);
    }

    let slots = plan.slots as usize;

    self.ids(&plan.place);
    self.flags(
      plan
        .words
        .iter()
        .flat_map(|&words| (0..slots).map(move |slot| slot < usize::from(words))),
    );
    self.ids(&plan.units);
  }

  /// Builds the loss masks of `plan` on the host and writes their tables: the flags, each offset's row of the log
  /// table (its count where kept, else 0), the reader counts and the text rows. Returns the host half the device
  /// thread needs, its vectors emptied.
  ///
  /// # Errors
  ///
  /// The errors of [`MaskTables::of`]; [`FeedError::Batch`] for a count past `most`, the last row of the log table.
  pub(crate) fn masks(&mut self, plan: &StepPlan, most: usize) -> Result<MaskTables, TrainError> {
    let mut tables = MaskTables::of(plan)?;

    if let Some(count) = tables.count.iter().find(|&&count| usize::from(count) > most) {
      return Err(FeedError::Batch(format!("a text counts {count} readings in a step of at most {most}")).into());
    }

    self.flags(tables.keep.drain(..));
    self.flags(tables.own.drain(..));
    self.flags(tables.rival.drain(..));
    self.flags(tables.real.drain(..));
    self.push(tables.count.drain(..).map(i32::from));
    self.ids(&tables.readers);
    self.ids(&tables.text_rows);
    tables.readers.clear();

    Ok(tables)
  }

  /// Uploads the table once, moving its values into the tensor, and returns the device side to cut; `None` when no
  /// table was written.
  pub(crate) fn upload(&mut self, device: &Device) -> Option<DeviceSide> {
    if self.is_empty() {
      return None;
    }

    let values = std::mem::take(&mut self.values);
    let len = values.len();
    let table = Tensor::<1, Int>::from_data(TensorData::new(values, [len]), device);

    Some(DeviceSide {
      table,
      ranges: self.ranges.clone(),
      next: 0,
      device: device.clone(),
    })
  }
}

/// A side table on the device, cut in the order its tables were written.
#[derive(Debug)]
pub(crate) struct DeviceSide {
  /// Every table, end to end.
  table: Tensor<1, Int>,
  /// Each table's (start, length).
  ranges: Vec<(usize, usize)>,
  /// The next table to cut.
  next: usize,
  /// The device.
  device: Device,
}

impl DeviceSide {
  /// The next table as integers of `shape`.
  ///
  /// # Errors
  ///
  /// [`FeedError::Batch`] when no table is left or the next one does not hold `shape`'s elements.
  pub(crate) fn ints<const D: usize>(&mut self, shape: [usize; D]) -> Result<Tensor<D, Int>, TrainError> {
    let &(start, len) = self
      .ranges
      .get(self.next)
      .ok_or_else(|| FeedError::Batch("the side table holds fewer tables than its step reads".to_owned()))?;
    self.next += 1;

    if len != shape.iter().product::<usize>() {
      return Err(FeedError::Batch(format!("a side table of {len} values read as {shape:?}")).into());
    }

    if len == 0 {
      return Ok(Tensor::zeros(shape, &self.device));
    }

    Ok(self.table.clone().slice(start..start + len).reshape(shape))
  }

  /// Passes over the next table, which this mode does not read.
  pub(crate) fn skip(&mut self) {
    self.next += 1;
  }

  /// The next table as flags of `shape`: true where it holds 1.
  ///
  /// # Errors
  ///
  /// As [`ints`](Self::ints).
  pub(crate) fn flags<const D: usize>(&mut self, shape: [usize; D]) -> Result<Tensor<D, Bool>, TrainError> {
    Ok(self.ints(shape)?.equal_elem(1))
  }

  /// The tables [`SideTable::masks`] wrote for masks of `rows` readings and `texts` texts.
  ///
  /// # Errors
  ///
  /// As [`ints`](Self::ints).
  pub(crate) fn masks(&mut self, rows: usize, texts: usize) -> Result<MaskTensors, TrainError> {
    Ok(MaskTensors {
      keep: self.flags([rows, texts])?,
      own: self.flags([rows, texts])?,
      rival: self.flags([rows, texts])?,
      real: self.ints([rows, 1])?,
      index: self.ints([rows, texts])?,
      readers: self.ints([1, texts])?,
      text_index: self.ints([texts])?,
    })
  }
}

/// The log table of a feed: `[most + 1]`, row `c` the host's `ln c` and row 0 zero, so an offset is selected from it
/// and never computed on the device.
pub(crate) fn ln_table(most: usize, device: &Device) -> Tensor<1> {
  #[expect(
    clippy::cast_precision_loss,
    reason = "a count of readings, far below 2^24, converts to f32 exactly"
  )]
  let values: Vec<f32> = (0..=most)
    .map(|count| if count == 0 { 0.0 } else { (count as f32).ln() })
    .collect();

  Tensor::from_data(TensorData::new(values, [most + 1]), device)
}

/// How many readings of `units` are real: those before its padding.
pub(crate) fn real_units(units: &[u32]) -> usize {
  units.iter().take_while(|&&unit| unit != UNSET).count()
}
