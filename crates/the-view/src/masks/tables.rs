//! A masks artifact's tables, mapped: [`MaskTables`] opens them and checks, against the epochs view they were
//! built from, what their readers rely on.

use std::path::Path;

use rayon::prelude::*;
use the_ir::IrError;
use the_store::NpyTable;

use super::{MaskReport, NAN, NAN_RUNS, NO_UNIT, OWNERS, UNIT_EPOCH_OFFSETS, UNIT_EPOCHS, UNITS, nan, run, unit};
use crate::epochs::{REPORT, Tables, epoch};
use crate::error::ViewError;
use crate::json::read_json;
use crate::table::{at, code, flat, open_flat, open_rows};

/// A masks artifact's tables, mapped and checked: what a [`View`](crate::View) keeps open.
#[derive(Debug)]
pub(crate) struct MaskTables {
  /// The units table.
  units: NpyTable<i64, { unit::WIDTH }>,
  /// The per-epoch NaN table.
  nan: NpyTable<i64, { nan::WIDTH }>,
  /// The NaN runs table.
  runs: NpyTable<i64, { run::WIDTH }>,
  /// Each epoch's unit.
  owners: NpyTable<i64, 1>,
  /// The units' epochs.
  unit_epochs: NpyTable<i64, 1>,
  /// The offsets into the units' epochs.
  offsets: NpyTable<i64, 1>,
  /// One report per recording.
  pub(super) reports: Vec<MaskReport>,
}

impl MaskTables {
  /// Maps the masks artifact in `dir` and checks it against the epochs view it was built from.
  ///
  /// # Errors
  ///
  /// As [`MaskTables::check`], and [`ViewError::Store`] or [`ViewError::Ir`] if a file does not map or parse.
  pub(super) fn open(dir: &Path, epochs: &Tables) -> Result<Self, ViewError> {
    let tables = Self {
      units: open_rows(dir, UNITS)?,
      nan: open_rows(dir, NAN)?,
      runs: open_rows(dir, NAN_RUNS)?,
      owners: open_flat(dir, OWNERS)?,
      unit_epochs: open_flat(dir, UNIT_EPOCHS)?,
      offsets: open_flat(dir, UNIT_EPOCH_OFFSETS)?,
      reports: read_json(dir, REPORT)?,
    };

    tables.check(dir, epochs)?;

    Ok(tables)
  }

  /// Every unit row.
  pub(super) fn units(&self) -> &[[i64; unit::WIDTH]] {
    self.units.rows()
  }

  /// Every epoch's NaN row.
  pub(super) fn nan(&self) -> &[[i64; nan::WIDTH]] {
    self.nan.rows()
  }

  /// Every NaN run.
  pub(super) fn runs(&self) -> &[[i64; run::WIDTH]] {
    self.runs.rows()
  }

  /// Every epoch's unit.
  pub(super) fn owners(&self) -> &[i64] {
    flat(&self.owners)
  }

  /// The units' epochs, grouped by unit.
  pub(super) fn unit_epochs(&self) -> &[i64] {
    flat(&self.unit_epochs)
  }

  /// The offsets into the units' epochs.
  pub(super) fn offsets(&self) -> &[i64] {
    flat(&self.offsets)
  }

  /// Checks the tables against the epochs view they were built from, every pass on all cores. Their shapes were
  /// checked when they were mapped.
  ///
  /// What is checked:
  ///
  /// - units in (recording, event) order, naming recordings that exist, and counted by their reports;
  /// - one NaN row per epoch, with NaN at most its elements;
  /// - runs sorted, inside their epochs, and summing to the counts;
  /// - each epoch's unit in the epoch's own recording;
  /// - each unit's epochs rising, owned by it, and as many as its row says.
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact's directory, for messages.
  /// * `tables` - the epochs view's tables.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] naming the first broken invariant.
  fn check(&self, dir: &Path, tables: &Tables) -> Result<(), ViewError> {
    let invalid = |reason: String| ViewError::Ir(IrError::invalid(dir, reason));

    let (recordings, epochs) = (tables.ranges().len(), tables.epochs());
    let (units, counts, runs) = (self.units(), self.nan(), self.runs());
    let (owners, unit_epochs, offsets) = (self.owners(), self.unit_epochs(), self.offsets());

    if self.reports.len() != recordings
      || counts.len() != epochs.len()
      || owners.len() != epochs.len()
      || offsets.len() != units.len() + 1
    {
      return Err(invalid(format!(
        "{} reports, {} NaN rows, {} owners and {} offsets for {recordings} recordings, {} epochs and {} units",
        self.reports.len(),
        counts.len(),
        owners.len(),
        offsets.len(),
        epochs.len(),
        units.len()
      )));
    }

    let ordered = units
      .par_windows(2)
      .all(|pair| (pair[0][unit::RECORDING], pair[0][unit::EVENT]) < (pair[1][unit::RECORDING], pair[1][unit::EVENT]));

    // In order, so the first and the last bound every recording named.
    let named = units.first().is_none_or(|row| row[unit::RECORDING] >= 0)
      && units.last().is_none_or(|row| at(row[unit::RECORDING]) < recordings);

    let counted = units
      .par_chunk_by(|a, b| a[unit::RECORDING] == b[unit::RECORDING])
      .all(|of_recording| {
        self
          .reports
          .get(at(of_recording[0][unit::RECORDING]))
          .is_some_and(|report| report.units == of_recording.len() as u64)
      });

    let bounded = counts
      .par_iter()
      .all(|row| (0..=row[nan::ELEMENTS]).contains(&row[nan::NAN]));

    let sorted = runs.par_windows(2).all(|pair| {
      (
        pair[0][run::EPOCH],
        pair[0][run::FIRST].saturating_add(pair[0][run::LEN]),
      ) <= (pair[1][run::EPOCH], pair[1][run::FIRST])
    });

    let inside = runs.par_iter().all(|row| {
      counts.get(at(row[run::EPOCH])).is_some_and(|count| {
        row[run::EPOCH] >= 0
          && row[run::FIRST] >= 0
          && row[run::LEN] > 0
          && row[run::FIRST]
            .checked_add(row[run::LEN])
            .is_some_and(|end| end <= count[nan::ELEMENTS])
      })
    });

    // Each epoch's runs sum to its NaN count, and every epoch with NaN has runs.
    let (with_runs, summing) = runs
      .par_chunk_by(|a, b| a[run::EPOCH] == b[run::EPOCH])
      .map(|of_epoch| {
        let total = of_epoch
          .iter()
          .try_fold(0_i64, |sum, row| sum.checked_add(row[run::LEN]));

        let sums = counts
          .get(at(of_epoch[0][run::EPOCH]))
          .is_some_and(|count| total == Some(count[nan::NAN]));

        (1_usize, usize::from(sums))
      })
      .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));

    let summed = summing == with_runs && with_runs == counts.par_iter().filter(|row| row[nan::NAN] > 0).count();

    // An epoch's unit exists and lies in the epoch's own recording.
    let owned = owners.par_iter().zip(epochs).all(|(&owner, row)| {
      owner == NO_UNIT
        || units
          .get(at(owner))
          .is_some_and(|unit| owner >= 0 && unit[unit::RECORDING] == row[epoch::RECORDING])
    });

    // A unit's epochs are as many as its row says, rising, and each names the unit as its own; with as many listed
    // as there are owned epochs, the lists hold each owned epoch once.
    let spanned = offsets.first() == Some(&0) && offsets.last().is_some_and(|&end| at(end) == unit_epochs.len());

    let listed = spanned
      && (0..units.len()).into_par_iter().all(|row| {
        let listed = (offsets[row] <= offsets[row + 1])
          .then(|| unit_epochs.get(at(offsets[row])..at(offsets[row + 1])))
          .flatten();

        listed.is_some_and(|listed| {
          code(listed.len()) == units[row][unit::EPOCHS]
            && listed.is_sorted_by(|a, b| a < b)
            && listed
              .iter()
              .all(|&epoch| epoch >= 0 && owners.get(at(epoch)) == Some(&code(row)))
        })
      })
      && owners.par_iter().filter(|&&owner| owner != NO_UNIT).count() == unit_epochs.len();

    if !(ordered && named && counted && bounded && sorted && inside && summed && owned && listed) {
      return Err(invalid(format!(
        "units ordered {ordered}, naming recordings {named}, counted {counted}, NaN counts {bounded}, runs sorted \
         {sorted}, inside {inside}, summing to the counts {summed}, epochs' units in their recordings {owned}, \
         units' epochs listed {listed}"
      )));
    }

    Ok(())
  }
}
