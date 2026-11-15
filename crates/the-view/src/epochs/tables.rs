//! An epochs artifact's tables, mapped: [`Tables`] opens them, checks what its accessors rely on, and hands
//! out each recording's rows.

use std::path::Path;
use std::sync::{Arc, Mutex};

use rayon::prelude::*;
use the_ir::IrError;
use the_store::{Key, NpyTable};

use super::spec::EpochReport;
use super::{EPOCHS, OUTSIDE, RECORDINGS, REPORT, SEGMENTS, epoch, recording, segment};
use crate::error::ViewError;
use crate::json::read_json;
use crate::table::{at, flat, open_flat, open_rows};

/// An epochs artifact's tables, mapped and checked for shape and consistency.
#[derive(Debug)]
pub(crate) struct Tables {
  /// The artifact's key.
  key: Key,
  /// The epochs table.
  epochs: NpyTable<i64, { epoch::WIDTH }>,
  /// The segments table.
  segments: NpyTable<i64, { segment::WIDTH }>,
  /// The per-recording table.
  ranges: NpyTable<i64, { recording::WIDTH }>,
  /// The flagged segments, sorted.
  outside: NpyTable<i64, 1>,
  /// One report per recording.
  reports: Vec<EpochReport>,
  /// Per recording, each epoch's word count once computed; a slot's lock is held while it is computed, so once.
  words: Vec<Mutex<Option<Arc<[u32]>>>>,
}

impl Tables {
  /// Opens the epochs artifact in `dir`, built over `recordings` recordings, checking what reading `selected` relies
  /// on.
  ///
  /// # Arguments
  ///
  /// * `recordings` - how many recordings the dataset index has.
  /// * `selected` - the positions (below `recordings`) whose rows will be read.
  ///
  /// # Errors
  ///
  /// [`ViewError::Store`] if a table does not map or has another dtype, [`ViewError::Ir`] if the report is malformed
  /// or a table breaks an invariant the accessors rely on.
  pub(crate) fn open(dir: &Path, key: Key, recordings: usize, selected: &[usize]) -> Result<Self, ViewError> {
    let tables = Self {
      key,
      epochs: open_rows(dir, EPOCHS)?,
      segments: open_rows(dir, SEGMENTS)?,
      ranges: open_rows(dir, RECORDINGS)?,
      outside: open_flat(dir, OUTSIDE)?,
      reports: read_json(dir, REPORT)?,
      words: Vec::new(),
    };

    let tables = Self {
      words: (0..tables.ranges.rows().len()).map(|_| Mutex::new(None)).collect(),
      ..tables
    };

    tables.check(dir, recordings)?;

    selected
      .par_iter()
      .try_for_each(|&position| tables.check_recording(dir, position))?;

    Ok(tables)
  }

  /// Checks the whole artifact cheaply: one range and report per recording, and ranges that tile the epochs in
  /// order. The tables' shapes were checked when they were mapped.
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact's directory, for messages.
  /// * `recordings` - how many recordings the dataset index has.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] naming the first broken invariant.
  pub(crate) fn check(&self, dir: &Path, recordings: usize) -> Result<(), ViewError> {
    let invalid = |reason: String| ViewError::Ir(IrError::invalid(dir, reason));

    let (outside, segments) = (self.outside(), self.segments().len());
    let sorted = outside.par_windows(2).all(|pair| pair[0] < pair[1]);

    if !sorted || outside.first().is_some_and(|&row| row < 0) || outside.last().is_some_and(|&row| at(row) >= segments)
    {
      return Err(invalid(format!(
        "{OUTSIDE} is not sorted segment rows below {segments}"
      )));
    }

    if self.ranges().len() != recordings || self.reports.len() != recordings {
      return Err(invalid(format!(
        "{} ranges and {} reports for {recordings} recordings",
        self.ranges().len(),
        self.reports.len()
      )));
    }

    // One row per recording, each following the last: sequential, and small.
    let mut next = 0_usize;

    for (position, range) in self.ranges().iter().enumerate() {
      let (first, count) = (at(range[recording::FIRST]), at(range[recording::COUNT]));

      if first != next || first.checked_add(count).is_none_or(|end| end > self.epochs().len()) {
        return Err(invalid(format!(
          "recording {position}'s range {range:?} does not follow epoch {next}"
        )));
      }

      next = first + count;
    }

    if next != self.epochs().len() {
      return Err(invalid(format!(
        "ranges cover {next} of {} epochs",
        self.epochs().len()
      )));
    }

    Ok(())
  }

  /// Checks one recording's rows, on all cores: each epoch names the recording, its segments follow the previous
  /// epoch's and lie in the table, are non-empty with positive rows, and sum to its rows.
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact's directory, for messages.
  /// * `position` - the recording's position, below the number of ranges.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] naming a broken invariant.
  pub(crate) fn check_recording(&self, dir: &Path, position: usize) -> Result<(), ViewError> {
    let invalid = |reason: String| ViewError::Ir(IrError::invalid(dir, reason));
    let (rows, segments) = (self.of(position).0, self.segments());

    rows.par_iter().enumerate().try_for_each(|(i, row)| {
      let (first, count) = (at(row[epoch::FIRST]), at(row[epoch::COUNT]));
      let follows = i == 0 || at(rows[i - 1][epoch::FIRST]).checked_add(at(rows[i - 1][epoch::COUNT])) == Some(first);
      let members = first.checked_add(count).and_then(|end| segments.get(first..end));

      let Some(members) = members.filter(|m| follows && !m.is_empty() && at(row[epoch::RECORDING]) == position) else {
        return Err(invalid(format!(
          "epoch {row:?} of recording {position} is out of place"
        )));
      };

      let positive = members.iter().all(|s| s[segment::ROWS] > 0 && s[segment::START] >= 0);

      let total = members
        .iter()
        .try_fold(0_i64, |sum, s| sum.checked_add(s[segment::ROWS]));

      if !positive || total != Some(row[epoch::ROWS]) {
        return Err(invalid(format!("epoch {row:?}'s rows are not its segments'")));
      }

      Ok(())
    })
  }

  /// The artifact's key.
  pub(crate) fn key(&self) -> Key {
    self.key
  }

  /// Every epoch row.
  pub(crate) fn epochs(&self) -> &[[i64; epoch::WIDTH]] {
    self.epochs.rows()
  }

  /// Every segment row.
  pub(crate) fn segments(&self) -> &[[i64; segment::WIDTH]] {
    self.segments.rows()
  }

  /// The flagged segment rows, sorted.
  pub(crate) fn outside(&self) -> &[i64] {
    flat(&self.outside)
  }

  /// Every recording's range.
  pub(crate) fn ranges(&self) -> &[[i64; recording::WIDTH]] {
    self.ranges.rows()
  }

  /// The slot holding the recording at `position`'s epoch word counts, once computed.
  pub(crate) fn words(&self, position: usize) -> &Mutex<Option<Arc<[u32]>>> {
    &self.words[position]
  }

  /// The epoch rows and the report of the recording at `position` in the dataset index.
  pub(crate) fn of(&self, position: usize) -> (&[[i64; epoch::WIDTH]], &EpochReport) {
    let range = self.ranges()[position];
    let first = at(range[recording::FIRST]);

    (
      &self.epochs()[first..first + at(range[recording::COUNT])],
      &self.reports[position],
    )
  }
}

#[cfg(test)]
impl Tables {
  /// Writes an epochs artifact into `dir` by hand and opens it with every recording selected: no segment flagged,
  /// and an empty report per recording. The unit tests feed sound and broken tables through it.
  ///
  /// # Errors
  ///
  /// As [`Tables::open`], or if a file cannot be written.
  pub(crate) fn by_hand(
    dir: &Path,
    epochs: &[[i64; epoch::WIDTH]],
    segments: &[[i64; segment::WIDTH]],
    ranges: &[[i64; recording::WIDTH]],
  ) -> Result<Self, ViewError> {
    use crate::json::write_json;
    use crate::table::by_hand::{key, write_flat, write_rows};

    write_rows(dir, EPOCHS, epochs)?;
    write_rows(dir, SEGMENTS, segments)?;
    write_rows(dir, RECORDINGS, ranges)?;
    write_flat::<i64>(dir, OUTSIDE, &[])?;
    write_json(dir, REPORT, &vec![EpochReport::default(); ranges.len()])?;

    let selected: Vec<usize> = (0..ranges.len()).collect();

    Self::open(dir, key("test.epochs"), ranges.len(), &selected)
  }
}
