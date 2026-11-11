//! Masks: which unit events (words, trials) have data, and which samples of each epoch are NaN, kept apart.
//!
//! Three masks a consumer combines as it needs, never merged here:
//!
//! - **fixated**: a unit has at least one fixation event beneath it. Only a dataset with fixation events has it;
//!   without, it is absent, not all false.
//! - **has samples**: a unit has at least one epoch in a given epochs view (a word with EEG under fixation epochs).
//! - **NaN per sample**: each epoch's NaN elements as sparse runs, with per-epoch counts; never per channel.
//!
//! One artifact per (epochs artifact, unit kind), built on all cores, holding:
//!
//! | File | Shape, dtype | What |
//! | --- | --- | --- |
//! | [`UNITS`] | `(units, 4)` i64 | see [`unit`](mod@unit): recording, event, fixations beneath (-1: none), epochs |
//! | [`NAN`] | `(epochs, 2)` i64 | see [`nan`]: per row of the epochs table, NaN elements and all elements |
//! | [`NAN_RUNS`] | `(runs, 3)` i64 | see [`run`]: epoch row, first element, length; sorted |
//! | [`REPORT`] | JSON | one [`MaskReport`] per recording, in index order |
//!
//! An epoch's elements are its segments' samples laid end to end, row-major (`row * channels + channel`).

use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_ir::layout::{NONE, event};
use the_ir::{EventKind, IrError, Recording};
use the_store::{Determinism, FileEntry, Key, Npy, NpyWriter, Outcome, Recipe, producer};

use crate::epochs::{REPORT, RecordingEpochs, Tables, at, code, segment};
use crate::error::ViewError;
use crate::nan_scan::{Nan, part_run};
use crate::view::{Epochs, View};

/// The units table's file name.
pub const UNITS: &str = "units.npy";

/// The per-epoch NaN table's file name.
pub const NAN: &str = "nan.npy";

/// The NaN runs table's file name.
pub const NAN_RUNS: &str = "nan_runs.npy";

// Closures hash no source code, so a change to what this module writes must bump this; `tests/masks.rs` pins output.
/// The masks producer's version.
pub const MASKS_VERSION: u32 = 2;

/// Columns of the units table.
pub mod unit {
  /// The recording's position in the dataset index.
  pub const RECORDING: usize = 0;
  /// The unit event's row in that recording.
  pub const EVENT: usize = 1;
  /// Fixation events beneath the unit, or [`UNKNOWN`] when the dataset has no fixation events.
  pub const FIXATIONS: usize = 2;
  /// Epochs of the epochs view that belong to the unit (their first anchor is the unit or lies beneath it).
  pub const EPOCHS: usize = 3;
  /// The number of columns.
  pub const WIDTH: usize = 4;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["recording", "event", "fixations", "epochs"];
  /// The fixations value of a dataset without fixation events.
  pub const UNKNOWN: i64 = -1;
}

/// Columns of the per-epoch NaN table.
pub mod nan {
  /// NaN elements in the epoch.
  pub const NAN: usize = 0;
  /// All elements in the epoch (rows x channels).
  pub const ELEMENTS: usize = 1;
  /// The number of columns.
  pub const WIDTH: usize = 2;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["nan", "elements"];
}

/// Columns of the NaN runs table.
pub mod run {
  /// The epoch's row in the epochs table.
  pub const EPOCH: usize = 0;
  /// The run's first element in the epoch.
  pub const FIRST: usize = 1;
  /// The run's length in elements.
  pub const LEN: usize = 2;
  /// The number of columns.
  pub const WIDTH: usize = 3;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["epoch", "first", "len"];
}

/// What one recording's masks hold, counted.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskReport {
  /// Unit events.
  pub units: u64,
  /// Units with a fixation beneath them; `None` when the dataset has no fixation events.
  pub fixated: Option<u64>,
  /// Units with at least one epoch.
  pub with_samples: u64,
  /// Epochs with at least one NaN element.
  pub epochs_with_nan: u64,
  /// Epochs whose every element is NaN.
  pub epochs_all_nan: u64,
  /// NaN elements over the recording's epochs.
  pub nan: u64,
  /// All elements over the recording's epochs.
  pub elements: u64,
}

/// One recording's masks before they are stitched: units, per-epoch NaN rows, runs (epoch rows local), report.
type Local = (
  Vec<[i64; unit::WIDTH]>,
  Vec<[i64; nan::WIDTH]>,
  Vec<[i64; run::WIDTH]>,
  MaskReport,
);

/// The nearest event at or above `event` of kind `kind`, or `None` if its chain has none.
///
/// # Arguments
///
/// * `events` - the recording's events table.
/// * `event` - the starting row.
/// * `kind` - the kind sought.
fn ancestor(events: &[[i64; event::WIDTH]], event: i64, kind: i64) -> Option<usize> {
  let mut current = event;

  // Parents precede children in THE-IR, so the walk ends within as many steps as there are events.
  for _ in 0..=events.len() {
    let row = events.get(at(current))?;

    if row[event::KIND] == kind {
      return Some(at(current));
    }

    if row[event::PARENT] == NONE {
      return None;
    }

    current = row[event::PARENT];
  }

  None
}

/// An epoch's NaN runs over its segments' elements laid end to end, as (first element, length), from the stream's
/// NaN runs by binary search: no sample is read.
///
/// # Arguments
///
/// * `epochs` - the recording's epochs.
/// * `index` - the epoch, within the recording.
/// * `nan` - the stream's NaN runs.
/// * `position` - the recording's position in the dataset index.
fn epoch_runs(epochs: &RecordingEpochs<'_>, index: usize, nan: &Nan, position: usize) -> (Vec<(i64, i64)>, i64) {
  let channels = code(epochs.channels());
  let (mut runs, mut offset): (Vec<(i64, i64)>, i64) = (Vec::new(), 0);

  for row in epochs.segments_of(index) {
    let (start, end) = (
      row[segment::START] * channels,
      (row[segment::START] + row[segment::ROWS]) * channels,
    );

    for run in nan.overlapping(position, at(row[segment::PART]), start, end) {
      let (first, last) = (
        run[part_run::FIRST].max(start),
        (run[part_run::FIRST] + run[part_run::LEN]).min(end),
      );

      runs.push((offset + first - start, last - first));
    }

    offset += end - start;
  }

  // A run that ends where the next segment's begins is one run of the epoch.
  runs.dedup_by(|next, previous| {
    let joins = previous.0 + previous.1 == next.0;

    if joins {
      previous.1 += next.1;
    }

    joins
  });

  (runs, offset)
}

/// One recording's masks: its units with their fixation and epoch counts, and every epoch's NaN runs; on all cores.
///
/// # Arguments
///
/// * `recording` - the recording.
/// * `epochs` - its epochs, or `None` if it lacks the stream.
/// * `nan` - the stream's NaN runs.
/// * `position` - the recording's position in the dataset index.
/// * `unit` - the unit kind.
/// * `eyes` - whether the dataset has fixation events.
///
/// # Errors
///
/// [`ViewError::Ir`] if a table does not read.
fn local(
  recording: &Recording,
  epochs: Option<&RecordingEpochs<'_>>,
  (nan, position): (&Nan, usize),
  unit: EventKind,
  eyes: bool,
) -> Result<Local, ViewError> {
  let events = recording.events()?;
  let kind = unit.code();

  let units: Vec<usize> = (0..events.len())
    .into_par_iter()
    .filter(|&row| events[row][event::KIND] == kind)
    .collect();

  let mut fixations = if eyes { vec![0_i64; events.len()] } else { Vec::new() };
  let mut owned = vec![0_i64; events.len()];

  if eyes {
    let fixation = EventKind::Fixation.code();

    let owners: Vec<usize> = (0..events.len())
      .into_par_iter()
      .filter(|&row| events[row][event::KIND] == fixation)
      .filter_map(|row| ancestor(events, code(row), kind))
      .collect();

    for owner in owners {
      fixations[owner] += 1;
    }
  }

  let (mut nan_rows, mut runs) = (Vec::new(), Vec::new());

  if let Some(epochs) = epochs {
    let owners: Vec<Option<usize>> = (0..epochs.len())
      .into_par_iter()
      .map(|index| ancestor(events, epochs.segments_of(index)[0][segment::EVENT], kind))
      .collect();

    for owner in owners.into_iter().flatten() {
      owned[owner] += 1;
    }

    let per_epoch: Vec<_> = (0..epochs.len())
      .into_par_iter()
      .map(|index| epoch_runs(epochs, index, nan, position))
      .collect();

    for (index, (epoch_runs, elements)) in per_epoch.into_iter().enumerate() {
      let nan: i64 = epoch_runs.iter().map(|&(_, len)| len).sum();
      nan_rows.push([nan, elements]);
      runs.extend(epoch_runs.into_iter().map(|(first, len)| [code(index), first, len]));
    }
  }

  let rows: Vec<[i64; unit::WIDTH]> = units
    .iter()
    .map(|&row| {
      [
        0,
        code(row),
        if eyes { fixations[row] } else { unit::UNKNOWN },
        owned[row],
      ]
    })
    .collect();

  let report = MaskReport {
    units: rows.len() as u64,
    fixated: eyes.then(|| rows.iter().filter(|row| row[unit::FIXATIONS] > 0).count() as u64),
    with_samples: rows.iter().filter(|row| row[unit::EPOCHS] > 0).count() as u64,
    epochs_with_nan: nan_rows.iter().filter(|row| row[nan::NAN] > 0).count() as u64,
    epochs_all_nan: nan_rows
      .iter()
      .filter(|row| row[nan::NAN] == row[nan::ELEMENTS])
      .count() as u64,
    nan: nan_rows.iter().map(|row| row[nan::NAN]).sum::<i64>().cast_unsigned(),
    elements: nan_rows
      .iter()
      .map(|row| row[nan::ELEMENTS])
      .sum::<i64>()
      .cast_unsigned(),
  };

  Ok((rows, nan_rows, runs, report))
}

/// Writes the masks of every recording (in index order) into `dir`, a few recordings per core at a time.
///
/// # Arguments
///
/// * `recordings` - every recording of the dataset index, opened, in index order.
/// * `tables` - the epochs view's tables, checked for every recording.
/// * `nan` - the epochs' stream's NaN runs.
/// * `unit` - the unit kind.
/// * `eyes` - whether the dataset has fixation events.
/// * `dir` - an empty directory (a store producer's staging directory).
///
/// # Errors
///
/// [`ViewError::Ir`] or [`ViewError::Store`] if a table cannot be read or written.
fn write(
  recordings: &[Arc<Recording>],
  tables: &Tables,
  nan: &Nan,
  unit: EventKind,
  eyes: bool,
  dir: &Path,
) -> Result<Vec<FileEntry>, ViewError> {
  let mut units_out = NpyWriter::<i64>::create(dir, UNITS, &[unit::WIDTH as u64])?;
  let mut nan_out = NpyWriter::<i64>::create(dir, NAN, &[nan::WIDTH as u64])?;
  let mut runs_out = NpyWriter::<i64>::create(dir, NAN_RUNS, &[run::WIDTH as u64])?;
  let mut reports = Vec::with_capacity(recordings.len());
  let batch = rayon::current_num_threads().max(1) * 2;

  for (index, chunk) in recordings.chunks(batch).enumerate() {
    let locals = chunk
      .par_iter()
      .enumerate()
      .map(|(offset, recording)| {
        let position = index * batch + offset;

        let epochs = recording
          .stream_index(nan.stream())
          .map(|stream| RecordingEpochs::new(recording, stream, tables, position));

        local(recording, epochs.as_ref(), (nan, position), unit, eyes)
      })
      .collect::<Result<Vec<Local>, _>>()?;

    for (offset, (mut units, nan_rows, mut runs, report)) in locals.into_iter().enumerate() {
      let position = index * batch + offset;
      let first = at(tables.ranges()[position][crate::epochs::recording::FIRST]);

      // Small, per recording: plain loops beat rayon's overhead here.
      for row in &mut units {
        row[unit::RECORDING] = code(position);
      }

      for row in &mut runs {
        row[run::EPOCH] += code(first);
      }

      units_out.write(units.as_flattened())?;
      nan_out.write(nan_rows.as_flattened())?;
      runs_out.write(runs.as_flattened())?;
      reports.push(report);
    }
  }

  let entries = vec![units_out.finish()?, nan_out.finish()?, runs_out.finish()?];
  let path = dir.join(REPORT);

  let json = serde_json::to_vec_pretty(&reports).map_err(|source| IrError::Json {
    path: path.clone(),
    source,
  })?;

  std::fs::write(&path, json).map_err(|source| IrError::io(&path, source))?;

  Ok(entries)
}

/// A dataset's masks over one epochs view: the mapped tables, read for the view's selected recordings.
#[derive(Debug)]
pub struct Masks {
  /// The unit kind.
  unit: EventKind,
  /// The artifact's key.
  key: Key,
  /// Whether the artifact was built now or found.
  outcome: Outcome,
  /// Whether the dataset has fixation events, so the fixated mask exists.
  eyes: bool,
  /// The units table.
  units: Npy,
  /// The per-epoch NaN table.
  nan: Npy,
  /// The NaN runs table.
  runs: Npy,
  /// One report per recording.
  reports: Vec<MaskReport>,
  /// The selected recordings' positions, in index order.
  selected: Vec<usize>,
}

impl Masks {
  /// The unit kind the masks are over.
  #[must_use]
  pub fn unit(&self) -> EventKind {
    self.unit
  }

  /// The artifact's key.
  #[must_use]
  pub fn key(&self) -> Key {
    self.key
  }

  /// Whether the artifact was built by this call or reused.
  #[must_use]
  pub fn outcome(&self) -> Outcome {
    self.outcome
  }

  /// Whether the fixated mask exists: the dataset has fixation events.
  #[must_use]
  pub fn has_fixated(&self) -> bool {
    self.eyes
  }

  /// Every recording's units (see [`unit`](mod@unit)), in (recording, event) order.
  #[must_use]
  pub fn units(&self) -> &[[i64; unit::WIDTH]] {
    self.units.as_slice::<i64>().map_or(&[], |values| values.as_chunks().0)
  }

  /// The selected recordings' units, in (recording, event) order.
  #[must_use]
  pub fn selected_units(&self) -> Vec<&[i64; unit::WIDTH]> {
    let units = self.units();

    self
      .selected
      .iter()
      .flat_map(|&position| {
        let position = code(position);
        let first = units.partition_point(|row| row[unit::RECORDING] < position);
        let end = units.partition_point(|row| row[unit::RECORDING] <= position);

        &units[first..end]
      })
      .collect()
  }

  /// Per row of the epochs table, its NaN elements and all elements (see [`nan`]).
  #[must_use]
  pub fn nan(&self) -> &[[i64; nan::WIDTH]] {
    self.nan.as_slice::<i64>().map_or(&[], |values| values.as_chunks().0)
  }

  /// The NaN runs of epoch row `epoch` of the epochs table, as (first element, length), in order.
  ///
  /// # Arguments
  ///
  /// * `epoch` - a row of the dataset's epochs table.
  #[must_use]
  pub fn nan_runs(&self, epoch: usize) -> &[[i64; run::WIDTH]] {
    let runs: &[[i64; run::WIDTH]] = self.runs.as_slice::<i64>().map_or(&[], |values| values.as_chunks().0);
    let epoch = code(epoch);
    let first = runs.partition_point(|row| row[run::EPOCH] < epoch);
    let end = runs.partition_point(|row| row[run::EPOCH] <= epoch);

    &runs[first..end]
  }

  /// The selected recordings' reports, in index order.
  #[must_use]
  pub fn reports(&self) -> Vec<&MaskReport> {
    self.selected.iter().map(|&position| &self.reports[position]).collect()
  }

  /// Checks the tables against the epochs view they were built from: shapes, units in (recording, event) order
  /// naming recordings that exist, one NaN row per epoch with NaN at most its elements, and runs sorted inside their
  /// epochs; on all cores.
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact's directory, for messages.
  /// * `tables` - the epochs view's tables.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] naming the first broken invariant, [`ViewError::Store`] if a table has the wrong dtype.
  fn check(&self, dir: &Path, tables: &Tables) -> Result<(), ViewError> {
    let invalid = |reason: String| ViewError::Ir(IrError::invalid(dir, reason));

    for (table, width) in [
      (&self.units, unit::WIDTH),
      (&self.nan, nan::WIDTH),
      (&self.runs, run::WIDTH),
    ] {
      table.as_slice::<i64>()?;

      if table.shape().len() != 2 || table.shape()[1] != width as u64 {
        return Err(invalid(format!(
          "a table of shape {:?}, expected width {width}",
          table.shape()
        )));
      }
    }

    let recordings = tables.ranges().len();

    if self.reports.len() != recordings || self.nan().len() != tables.epochs().len() {
      return Err(invalid(format!(
        "{} reports and {} NaN rows for {recordings} recordings and {} epochs",
        self.reports.len(),
        self.nan().len(),
        tables.epochs().len()
      )));
    }

    let units = self.units();

    let ordered = units
      .par_windows(2)
      .all(|pair| (pair[0][unit::RECORDING], pair[0][unit::EVENT]) < (pair[1][unit::RECORDING], pair[1][unit::EVENT]));

    let named = units.par_iter().all(|row| at(row[unit::RECORDING]) < recordings);

    let counts = self
      .nan()
      .par_iter()
      .all(|row| (0..=row[nan::ELEMENTS]).contains(&row[nan::NAN]));

    let runs: &[[i64; run::WIDTH]] = self.runs.as_slice::<i64>().map_or(&[], |values| values.as_chunks().0);

    let sorted = runs.par_windows(2).all(|pair| {
      (pair[0][run::EPOCH], pair[0][run::FIRST] + pair[0][run::LEN]) <= (pair[1][run::EPOCH], pair[1][run::FIRST])
    });

    let inside = runs.par_iter().all(|row| {
      self.nan().get(at(row[run::EPOCH])).is_some_and(|counts| {
        row[run::FIRST] >= 0 && row[run::LEN] > 0 && row[run::FIRST] + row[run::LEN] <= counts[nan::ELEMENTS]
      })
    });

    // Each epoch's runs sum to its NaN count, and each recording's units to its report's.
    let summed = runs
      .par_chunk_by(|a, b| a[run::EPOCH] == b[run::EPOCH])
      .all(|epoch| self.nan()[at(epoch[0][run::EPOCH])][nan::NAN] == epoch.iter().map(|r| r[run::LEN]).sum::<i64>());

    let flagged = runs.chunk_by(|a, b| a[run::EPOCH] == b[run::EPOCH]).count();
    let summed = summed && flagged == self.nan().par_iter().filter(|row| row[nan::NAN] > 0).count();

    let counted = units
      .chunk_by(|a, b| a[unit::RECORDING] == b[unit::RECORDING])
      .all(|rows| {
        self
          .reports
          .get(at(rows[0][unit::RECORDING]))
          .is_some_and(|r| r.units == rows.len() as u64)
      });

    if !(ordered && named && counts && sorted && inside && summed && counted) {
      return Err(invalid(format!(
        "units ordered {ordered}, naming recordings {named}, NaN counts {counts}, runs sorted {sorted}, \
         inside {inside}, summing to the counts {summed}, counted {counted}"
      )));
    }

    Ok(())
  }
}

impl View<'_> {
  /// The masks over `epochs` for `unit` events (words under fixation epochs, trials under trial epochs): one store
  /// artifact per (epochs artifact, unit kind), built over every recording on all cores the first time and mapped
  /// after. The fixated mask exists only when the dataset has fixation events. NaN comes from [`View::nan`], so a new
  /// epochs view or unit kind reads no sample.
  ///
  /// # Arguments
  ///
  /// * `epochs` - an epochs view of this `View`'s dataset.
  /// * `unit` - the unit event kind.
  ///
  /// # Errors
  ///
  /// As the store and the IR fail.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Epoch, View, testing};
  ///
  /// let root = tempfile::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::reading(&store, "reading")?;
  /// let view = View::open(&store, "reading")?;
  /// let epochs = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;
  ///
  /// let masks = view.masks(&epochs, EventKind::Word)?;
  /// let report = masks.reports()[0];
  /// assert_eq!((report.units, report.fixated, report.with_samples), (10, Some(7), 6), "one word's EEG lies outside");
  /// # Ok(())
  /// # }
  /// ```
  pub fn masks(&self, epochs: &Epochs, unit: EventKind) -> Result<Masks, ViewError> {
    let index = self.dataset().index();
    // Fixated counts fixation events, so it exists where they do, whatever produced them.
    let fixation = EventKind::Fixation.name();

    let eyes = index
      .recordings
      .iter()
      .any(|entry| entry.events.get(fixation).is_some_and(|&count| count > 0));

    let nan = self.nan(&epochs.spec().stream)?;

    let recipe = Recipe::new("view.masks", producer!("the-view/masks", MASKS_VERSION))
      .input(epochs.key())
      .input(nan.key())
      .params(&(unit, eyes))?;

    let tables = epochs.tables();

    let (artifact, outcome) = self
      .store()
      .get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
        // The epochs view checked only its selected recordings; a build reads them all.
        (0..index.recordings.len())
          .into_par_iter()
          .try_for_each(|position| tables.check_recording(dir, position))?;

        write(&self.every_recording()?, tables, &nan, unit, eyes, dir).map_err(Into::into)
      })?;

    let path = artifact.dir.join(REPORT);
    let text = std::fs::read(&path).map_err(|source| IrError::io(&path, source))?;
    let reports = serde_json::from_slice(&text).map_err(|source| IrError::Json { path, source })?;

    let masks = Masks {
      unit,
      key: artifact.key(),
      outcome,
      eyes,
      units: Npy::open(artifact.dir.join(UNITS))?,
      nan: Npy::open(artifact.dir.join(NAN))?,
      runs: Npy::open(artifact.dir.join(NAN_RUNS))?,
      reports,
      selected: self.selected().to_vec(),
    };

    masks.check(&artifact.dir, tables)?;

    Ok(masks)
  }
}
