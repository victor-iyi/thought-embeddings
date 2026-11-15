//! Building the masks artifact: each recording's units with their fixation and epoch counts, each epoch's unit
//! and NaN runs, and the tables written in index order.

use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use the_ir::layout::event;
use the_ir::{EventKind, Recording};
use the_store::{Cancel, FileEntry, NpyWriter};

use super::{MaskReport, NAN, NAN_RUNS, NO_UNIT, OWNERS, UNIT_EPOCH_OFFSETS, UNIT_EPOCHS, UNITS, nan, run, unit};
use crate::batch::in_batches;
use crate::epochs::{REPORT, RecordingEpochs, Tables, epoch, recording, segment};
use crate::error::ViewError;
use crate::json::write_json;
use crate::lineage::ancestor;
use crate::nan_runs::{Nan, overlapping, part_run};
use crate::table::{at, code};

/// One recording's masks before they are appended to the dataset's tables, numbered within the recording.
#[derive(Debug, Default)]
struct Local {
  /// The unit rows, their recording unset.
  units: Vec<[i64; unit::WIDTH]>,
  /// Per epoch, its NaN elements and all elements.
  nan: Vec<[i64; nan::WIDTH]>,
  /// The NaN runs, by epoch of the recording.
  runs: Vec<[i64; run::WIDTH]>,
  /// Per epoch, its unit among `units`, or [`NO_UNIT`].
  owners: Vec<i64>,
  /// The recording's epochs grouped by unit, in `units` order, rising within a unit.
  unit_epochs: Vec<i64>,
  /// The counts.
  report: MaskReport,
}

/// An epoch's NaN runs over its segments' elements laid end to end, as (first element, length), from its
/// recording's NaN runs by binary search: no sample is read.
///
/// # Arguments
///
/// * `epochs` - the recording's epochs.
/// * `index` - the epoch, within the recording.
/// * `runs` - the recording's NaN runs in the epochs' stream.
fn epoch_runs(epochs: &RecordingEpochs<'_>, index: usize, runs: &[[i64; part_run::WIDTH]]) -> Vec<(i64, i64)> {
  let channels = code(epochs.channels());
  let (mut found, mut offset): (Vec<(i64, i64)>, i64) = (Vec::new(), 0);

  for row in epochs.segments_of(index) {
    let (start, end) = (
      row[segment::START] * channels,
      (row[segment::START] + row[segment::ROWS]) * channels,
    );

    for run in overlapping(runs, at(row[segment::PART]), start, end) {
      let (first, last) = (
        run[part_run::FIRST].max(start),
        (run[part_run::FIRST] + run[part_run::LEN]).min(end),
      );

      found.push((offset + first - start, last - first));
    }

    offset += end - start;
  }

  // A run that ends where the next segment's begins is one run of the epoch.
  found.dedup_by(|next, previous| {
    let joins = previous.0 + previous.1 == next.0;

    if joins {
      previous.1 += next.1;
    }

    joins
  });

  found
}

/// How many of `owners` each of `units` units has.
///
/// # Arguments
///
/// * `owners` - per item, its unit, or [`NO_UNIT`].
/// * `units` - how many units there are.
pub(super) fn counted(owners: &[i64], units: usize) -> Vec<i64> {
  let mut counts = vec![0_i64; units];

  // One add per item: sequential, since the items of one unit lie anywhere.
  for &owner in owners.iter().filter(|&&owner| owner != NO_UNIT) {
    counts[at(owner)] += 1;
  }

  counts
}

/// The owned items of `owners` grouped by unit, in unit order, rising within a unit.
///
/// # Arguments
///
/// * `owners` - per item, its unit, or [`NO_UNIT`].
/// * `counts` - how many items each unit has, from [`counted`].
pub(super) fn grouped(owners: &[i64], counts: &[i64]) -> Vec<i64> {
  let mut next = Vec::with_capacity(counts.len());
  let mut total = 0_usize;

  for &count in counts {
    next.push(total);
    total += at(count);
  }

  let mut items = vec![0_i64; total];

  // The second half of a counting sort by unit. Sequential: filling in item order is what leaves a unit's items
  // rising.
  for (item, &owner) in owners.iter().enumerate().filter(|&(_, &owner)| owner != NO_UNIT) {
    let slot = &mut next[at(owner)];
    items[*slot] = code(item);
    *slot += 1;
  }

  items
}

/// One recording's masks: its units with their fixation and epoch counts, each epoch's unit, and every epoch's NaN
/// runs; on all cores.
///
/// # Arguments
///
/// * `epochs` - its epochs, or `None` if it lacks the stream.
/// * `runs` - its NaN runs in the epochs' stream.
/// * `eyes` - whether the dataset has fixation events.
///
/// # Errors
///
/// [`ViewError::Ir`] if a table does not read.
fn local(
  recording: &Recording,
  epochs: Option<&RecordingEpochs<'_>>,
  runs: &[[i64; part_run::WIDTH]],
  unit: EventKind,
  eyes: bool,
) -> Result<Local, ViewError> {
  let events = recording.events()?;
  let kind = unit.code();

  // The unit events' rows, rising: a unit's place here is its row among the recording's units.
  let units: Vec<usize> = (0..events.len())
    .into_par_iter()
    .filter(|&row| events[row][event::KIND] == kind)
    .collect();

  let unit_of = |event: i64| {
    ancestor(events, event, kind)
      .and_then(|owner| units.binary_search(&owner).ok())
      .map_or(NO_UNIT, code)
  };

  let fixations = if eyes {
    let fixation = EventKind::Fixation.code();

    let owners: Vec<i64> = (0..events.len())
      .into_par_iter()
      .filter(|&row| events[row][event::KIND] == fixation)
      .map(|row| unit_of(code(row)))
      .collect();

    counted(&owners, units.len())
  } else {
    Vec::new()
  };

  let mut local = Local::default();
  let mut owned = vec![0_i64; units.len()];

  if let Some(epochs) = epochs {
    local.owners = (0..epochs.len())
      .into_par_iter()
      .map(|index| unit_of(epochs.segments_of(index)[0][segment::EVENT]))
      .collect();

    owned = counted(&local.owners, units.len());
    local.unit_epochs = grouped(&local.owners, &owned);

    let channels = code(epochs.channels());

    if runs.is_empty() {
      // No NaN in the recording's stream (the usual case): every epoch's row is its element count, with no search.
      local.nan = epochs
        .epochs()
        .par_iter()
        .map(|row| [0, row[epoch::ROWS] * channels])
        .collect();
    } else {
      let per_epoch: Vec<Vec<(i64, i64)>> = (0..epochs.len())
        .into_par_iter()
        .map(|index| epoch_runs(epochs, index, runs))
        .collect();

      // Laid end to end in epoch order on one thread: only a recording that has NaN comes here, and its runs are
      // few beside its epochs.
      for (index, (found, row)) in per_epoch.into_iter().zip(epochs.epochs()).enumerate() {
        let count: i64 = found.iter().map(|&(_, len)| len).sum();
        local.nan.push([count, row[epoch::ROWS] * channels]);

        local
          .runs
          .extend(found.into_iter().map(|(first, len)| [code(index), first, len]));
      }
    }
  }

  local.units = units
    .par_iter()
    .enumerate()
    .map(|(index, &row)| {
      [
        0,
        code(row),
        if eyes { fixations[index] } else { unit::UNKNOWN },
        owned[index],
      ]
    })
    .collect();

  let (with_nan, all_nan, count, elements) = local
    .nan
    .par_iter()
    .map(|row| {
      (
        u64::from(row[nan::NAN] > 0),
        u64::from(row[nan::NAN] == row[nan::ELEMENTS]),
        row[nan::NAN].cast_unsigned(),
        row[nan::ELEMENTS].cast_unsigned(),
      )
    })
    .reduce(|| (0, 0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3));

  let (fixated, with_samples) = local
    .units
    .par_iter()
    .map(|row| (u64::from(row[unit::FIXATIONS] > 0), u64::from(row[unit::EPOCHS] > 0)))
    .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));

  local.report = MaskReport {
    units: local.units.len() as u64,
    fixated: eyes.then_some(fixated),
    with_samples,
    epochs_with_nan: with_nan,
    epochs_all_nan: all_nan,
    nan: count,
    elements,
  };

  Ok(local)
}

/// Writes the masks of every recording (in index order) into `dir`, a bounded batch of recordings at a time.
///
/// # Arguments
///
/// * `recordings` - every recording of the dataset index, opened, in index order.
/// * `weights` - how many rows each of `recordings` holds while it is built (its unit events, its epochs, and its
///   fixation events where they are counted): what sizes a batch.
/// * `tables` - the epochs view's tables, checked for every recording.
/// * `nan` - the epochs' stream's NaN runs.
/// * `eyes` - whether the dataset has fixation events.
/// * `cancel` - polled before each batch and each recording.
/// * `dir` - an empty directory (a store producer's staging directory).
///
/// # Errors
///
/// [`ViewError::Cancelled`] once `cancel` fires; [`ViewError::Ir`] or [`ViewError::Store`] if a table cannot be read
/// or written.
pub(super) fn write(
  recordings: &[Arc<Recording>],
  weights: &[u64],
  tables: &Tables,
  nan: &Nan,
  (unit, eyes): (EventKind, bool),
  cancel: &Cancel,
  dir: &Path,
) -> Result<Vec<FileEntry>, ViewError> {
  let mut units_out = NpyWriter::<i64>::create(dir, UNITS, &[unit::WIDTH as u64])?;
  let mut nan_out = NpyWriter::<i64>::create(dir, NAN, &[nan::WIDTH as u64])?;
  let mut runs_out = NpyWriter::<i64>::create(dir, NAN_RUNS, &[run::WIDTH as u64])?;
  let mut owners_out = NpyWriter::<i64>::create(dir, OWNERS, &[])?;
  let mut unit_epochs_out = NpyWriter::<i64>::create(dir, UNIT_EPOCHS, &[])?;
  let mut offsets_out = NpyWriter::<i64>::create(dir, UNIT_EPOCH_OFFSETS, &[])?;

  let mut reports = Vec::with_capacity(recordings.len());
  let (mut unit_rows, mut owned) = (0_i64, 0_i64);

  offsets_out.write(&[0])?;

  in_batches(
    weights,
    cancel,
    |position| {
      let recording = &recordings[position];

      let epochs = recording
        .stream_index(nan.stream())
        .map(|stream| RecordingEpochs::new(recording, stream, tables, position));

      local(recording, epochs.as_ref(), nan.runs_of(position), unit, eyes)
    },
    |position, mut local| {
      let first = tables.ranges()[position][recording::FIRST];

      // The recording's own numbers become the dataset's: its position, its first epoch row, its first unit row.
      local
        .units
        .par_iter_mut()
        .with_min_len(1 << 12)
        .for_each(|row| row[unit::RECORDING] = code(position));

      local
        .runs
        .par_iter_mut()
        .with_min_len(1 << 12)
        .for_each(|row| row[run::EPOCH] += first);

      local
        .owners
        .par_iter_mut()
        .with_min_len(1 << 12)
        .filter(|owner| **owner != NO_UNIT)
        .for_each(|owner| *owner += unit_rows);

      local
        .unit_epochs
        .par_iter_mut()
        .with_min_len(1 << 12)
        .for_each(|row| *row += first);

      // Each unit's end in the units' epochs follows the last: a running sum, one add per unit.
      let offsets: Vec<i64> = local
        .units
        .iter()
        .map(|row| {
          owned += row[unit::EPOCHS];

          owned
        })
        .collect();

      // Six files that share nothing: each table is hashed and written while the others are.
      [
        (&mut units_out, local.units.as_flattened()),
        (&mut nan_out, local.nan.as_flattened()),
        (&mut runs_out, local.runs.as_flattened()),
        (&mut owners_out, local.owners.as_slice()),
        (&mut unit_epochs_out, local.unit_epochs.as_slice()),
        (&mut offsets_out, offsets.as_slice()),
      ]
      .into_par_iter()
      .try_for_each(|(out, rows)| out.write(rows))?;

      unit_rows += code(local.units.len());
      reports.push(local.report);

      Ok(())
    },
  )?;

  // Each file's header is written and its hash closed side by side; the entries keep this order.
  let entries = [units_out, nan_out, runs_out, owners_out, unit_epochs_out, offsets_out]
    .into_par_iter()
    .map(NpyWriter::finish)
    .collect::<Result<Vec<FileEntry>, _>>()?;

  write_json(dir, REPORT, &reports)?;

  Ok(entries)
}
