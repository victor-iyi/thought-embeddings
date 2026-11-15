//! [`Nan`], a dataset's NaN runs in one stream, mapped and checked, and [`View::nan`], which builds or finds their
//! artifact.

use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use the_ir::IrError;
use the_store::{Key, NpyTable, Outcome, Recipe, producer};

use super::build::{prepared, write};
use super::scan::OWN_SCAN_BYTES;
use super::{NAN_VERSION, NanReport, RUNS, part_run};
use crate::epochs::REPORT;
use crate::error::ViewError;
use crate::json::read_json;
use crate::produce::produce;
use crate::table::{at, code, open_rows};
use crate::view::View;

/// A (dataset, stream)'s NaN runs artifact, mapped and checked: what a [`View`] keeps open.
#[derive(Debug)]
pub(crate) struct NanTable {
  /// The stream's name.
  stream: String,
  /// The artifact's key.
  key: Key,
  /// The runs table.
  runs: NpyTable<i64, { part_run::WIDTH }>,
  /// One report per recording.
  reports: Vec<NanReport>,
}

impl NanTable {
  /// Maps the artifact in `dir` and checks, on all cores, what [`Nan::overlapping`] relies on.
  ///
  /// What is checked: the shape; one report per recording; and runs sorted, disjoint, not empty, and within each
  /// recording's counted elements.
  ///
  /// # Arguments
  ///
  /// * `recordings` - how many recordings the dataset index has.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] naming the broken invariant, [`ViewError::Store`] if the table does not map or has the wrong
  /// dtype.
  pub(super) fn open(dir: &Path, stream: &str, key: Key, recordings: usize) -> Result<Self, ViewError> {
    let table = Self {
      stream: stream.to_owned(),
      key,
      runs: open_rows(dir, RUNS)?,
      reports: read_json(dir, REPORT)?,
    };

    let invalid = |reason: String| ViewError::Ir(IrError::invalid(dir, reason));

    if table.reports.len() != recordings {
      return Err(invalid(format!(
        "{} reports for {recordings} recordings",
        table.reports.len()
      )));
    }

    let runs = table.runs();

    let sorted = runs.par_windows(2).all(|pair| {
      let (a, b) = (pair[0], pair[1]);

      (
        a[part_run::RECORDING],
        a[part_run::PART],
        a[part_run::FIRST].saturating_add(a[part_run::LEN]),
      ) <= (b[part_run::RECORDING], b[part_run::PART], b[part_run::FIRST])
    });

    let inside = runs.par_iter().all(|row| {
      table.reports.get(at(row[part_run::RECORDING])).is_some_and(|report| {
        row[part_run::RECORDING] >= 0
          && row[part_run::PART] >= 0
          && row[part_run::FIRST] >= 0
          && row[part_run::LEN] > 0
          && row[part_run::FIRST]
            .checked_add(row[part_run::LEN])
            .is_some_and(|end| end.cast_unsigned() <= report.elements)
      })
    });

    if !(sorted && inside) {
      return Err(invalid(format!(
        "runs sorted and disjoint {sorted}, within their recordings' elements {inside}"
      )));
    }

    Ok(table)
  }

  /// Every run, sorted by (recording, part, first element).
  fn runs(&self) -> &[[i64; part_run::WIDTH]] {
    self.runs.rows()
  }
}

/// The runs among `runs` (one recording's, sorted) of part `part` that overlap elements `start..end`.
pub(crate) fn overlapping(
  runs: &[[i64; part_run::WIDTH]],
  part: usize,
  start: i64,
  end: i64,
) -> &[[i64; part_run::WIDTH]] {
  let part = code(part);

  let first = runs.partition_point(|row| {
    row[part_run::PART] < part || (row[part_run::PART] == part && row[part_run::FIRST] + row[part_run::LEN] <= start)
  });

  let last = runs
    .partition_point(|row| row[part_run::PART] < part || (row[part_run::PART] == part && row[part_run::FIRST] < end));

  runs.get(first..last.max(first)).unwrap_or(&[])
}

/// A dataset's NaN runs in one stream: the mapped table and one report per recording.
///
/// The table lists every recording of the dataset, whatever the view selects; a recording is named by its position
/// in the dataset index.
///
/// # The artifacts
///
/// A recording whose part files in the stream hold 64 MiB or more has an artifact of its own, with that recording's
/// runs. It is keyed on the content hash of the stream's part files, in part order, and on nothing else. So such a
/// recording is never read again while its parts do not change, whatever dataset or stream name lists it:
///
/// | File | Shape, dtype | What |
/// | --- | --- | --- |
/// | [`RUNS`] | `(runs, 3)` i64 | see [`recording_run`]: part, first element, length; sorted, disjoint |
/// | [`REPORT`] | JSON | one [`NanReport`] |
///
/// One artifact per (dataset, stream) holds every recording's runs laid end to end in index order: copied from the
/// large recordings' artifacts, and scanned on the spot for the small ones. It is keyed on the stream's name and the
/// content hash of every part file, recording by recording, and it is what [`View::nan`] opens:
///
/// | File | Shape, dtype | What |
/// | --- | --- | --- |
/// | [`RUNS`] | `(runs, 4)` i64 | see [`part_run`]: recording, part, first element, length; sorted, disjoint |
/// | [`REPORT`] | JSON | one [`NanReport`] per recording, in index order |
///
/// A part's elements are its samples row-major (`row * channels + channel`), as the part file stores them.
///
/// # Examples
///
/// See [`View::nan`].
///
/// [`recording_run`]: crate::recording_run
#[derive(Debug, Clone)]
pub struct Nan {
  /// Whether the artifact was built now or found.
  outcome: Outcome,
  /// The mapped artifact, shared with the `View` that opened it.
  table: Arc<NanTable>,
}

impl Nan {
  /// The stream the runs are in.
  #[must_use]
  pub fn stream(&self) -> &str {
    &self.table.stream
  }

  /// The artifact's key.
  #[must_use]
  pub fn key(&self) -> Key {
    self.table.key
  }

  /// Whether the artifact was built by this call or reused.
  #[must_use]
  pub fn outcome(&self) -> Outcome {
    self.outcome
  }

  /// Every run (see [`part_run`]), sorted by (recording, part, first element).
  #[must_use]
  pub fn runs(&self) -> &[[i64; part_run::WIDTH]] {
    self.table.runs()
  }

  /// The runs of the recording at `position` in the dataset index, sorted by (part, first element).
  ///
  /// Found by binary search; none for a position the dataset does not have.
  #[must_use]
  pub fn runs_of(&self, position: usize) -> &[[i64; part_run::WIDTH]] {
    let (runs, position) = (self.runs(), code(position));
    let first = runs.partition_point(|row| row[part_run::RECORDING] < position);
    let end = runs.partition_point(|row| row[part_run::RECORDING] <= position);

    &runs[first..end]
  }

  /// One report per recording of the dataset, in index order.
  #[must_use]
  pub fn reports(&self) -> &[NanReport] {
    &self.table.reports
  }

  /// The runs that overlap elements `start..end` of part `part` of the recording at `position` in the dataset index.
  ///
  /// Found by binary search. Parts are numbered in the stream's part order, and a part's elements are its samples,
  /// row-major.
  ///
  /// # Examples
  ///
  /// See [`View::nan`].
  #[must_use]
  pub fn overlapping(&self, position: usize, part: usize, start: i64, end: i64) -> &[[i64; part_run::WIDTH]] {
    overlapping(self.runs_of(position), part, start, end)
  }
}

impl View {
  /// The NaN runs of `stream` over every recording of the dataset.
  ///
  /// They come from one store artifact per (dataset, stream), made by reading every part file once, on all cores.
  ///
  /// A large recording's runs are first published as an artifact of their own. Its samples are then read only when
  /// no store holds its runs: a build that was interrupted, or a dataset built again with that recording unchanged,
  /// does not read it again. A small recording is scanned straight into the dataset's table, because publishing its
  /// runs would cost more than reading it again. Asking the same `View` again returns the table it already holds.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] if a recording is not in the store; then as the store and the IR fail, and
  /// [`ViewError::Cancelled`] once the view's token fires.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// the_view::testing::blocks(&store, "blocks")?;
  ///
  /// let nan = the_view::View::open(&store, "blocks")?.nan("eeg")?;
  /// assert_eq!(nan.reports()[0].nan, 10 * 4 + 1 + 100 * 4, "rows 150..160 and 600..700, and one element");
  /// assert_eq!(nan.overlapping(0, 0, 0, 1000).len(), 1, "one run in the first 250 rows");
  /// # Ok(())
  /// # }
  /// ```
  pub fn nan(&self, stream: &str) -> Result<Nan, ViewError> {
    self.nan_scanned(stream, OWN_SCAN_BYTES)
  }

  /// [`View::nan`], with the size from which a recording's runs are an artifact of their own.
  ///
  /// The dataset's table is the same bytes under the same key whatever `own_bytes` is.
  ///
  /// # Arguments
  ///
  /// * `own_bytes` - the bytes of a recording's part files in `stream` from which its runs are published on their
  ///   own; a smaller recording is scanned straight into the dataset's table.
  ///
  /// # Errors
  ///
  /// As [`View::nan`].
  pub(crate) fn nan_scanned(&self, stream: &str, own_bytes: u64) -> Result<Nan, ViewError> {
    self.cancel().check()?;

    // A table this `View` already holds was found, not built, by this call.
    let mut outcome = Outcome::Hit;

    let table = self.nan.get_or_open(&stream.to_owned(), || {
      let (table, made) = self.open_nan(stream, own_bytes)?;
      outcome = made;

      Ok(table)
    })?;

    Ok(Nan { outcome, table })
  }

  /// Builds or finds the NaN runs artifact of `stream` and opens it.
  ///
  /// # Errors
  ///
  /// As [`View::nan`].
  fn open_nan(&self, stream: &str, own_bytes: u64) -> Result<(NanTable, Outcome), ViewError> {
    let index = self.dataset().index();
    let invalid = |reason: String| ViewError::Ir(IrError::invalid(self.dataset().dir(), reason));

    // Keyed on the part files' content, not the recordings': a recording re-lowered with only its events or extents
    // changed has the same parts, so its NaN runs are found, not scanned again.
    let prefix = format!("streams/{stream}/part-");

    // The key needs each part's hash, not its bytes: the manifests hold them, with the parts' sizes, so no recording
    // is verified or opened to compute it. A build reads the recordings it must scan, verified, when it scans them.
    let listed = index
      .recordings
      .par_iter()
      .map(|entry| {
        let manifest = self
          .store()
          .manifest(&entry.key)?
          .ok_or_else(|| invalid(format!("recording {} is not in the store", entry.key)))?;

        let mut files: Vec<(usize, String, u64)> = manifest
          .files
          .iter()
          .filter_map(|file| {
            let part = file.path.strip_prefix(&prefix)?.strip_suffix(".npy")?.parse().ok()?;
            Some((part, file.blake3.to_hex(), file.bytes))
          })
          .collect();

        files.sort_unstable();

        // The scan reads parts 0, 1, ... by name, so the files the key hashes must be exactly those.
        if files.iter().enumerate().any(|(part, (named, _, _))| part != *named) {
          return Err(invalid(format!(
            "recording {} does not hold parts 0 to {} of stream {stream}",
            entry.key,
            files.len().saturating_sub(1)
          )));
        }

        let bytes = files.iter().map(|(_, _, bytes)| bytes).sum::<u64>();
        let hashes: Vec<String> = files.into_iter().map(|(_, hash, _)| hash).collect();

        Ok((hashes, bytes >= own_bytes))
      })
      .collect::<Result<Vec<_>, ViewError>>()?;

    let (parts, own): (Vec<Vec<String>>, Vec<bool>) = listed.into_iter().unzip();
    let recipe = Recipe::new("view.nan", producer!("the-view/nan", NAN_VERSION)).params(&(stream, &parts))?;

    // A cold build first finds or builds the runs of every recording that has an artifact of its own, and verifies
    // the small recordings, all side by side, before the dataset's key is locked; the dataset's producer then lays
    // the artifacts end to end, and scans the small recordings between them. When the store holds the dataset's
    // runs, nothing runs.
    //
    // Side by side only from a caller's own pool, where each recording's build moves to a pool lent to it alone.
    // A caller that is itself apart (a store producer asking for this view) keeps every build on its one pool: a
    // thread waiting on its own scan while it holds one recording's key could there take up another recording and
    // wait for a second key. Two processes doing so on the same recordings can each hold the key the other waits
    // for. So there the recordings are built one at a time, by the dataset's producer.
    let ready = if self.store().contains(&recipe.key()) || the_store::is_apart() {
      Vec::new()
    } else {
      prepared(self, stream, &parts, &own)?
    };

    let (artifact, outcome) = produce(self.store(), &recipe, |dir| {
      write(self, stream, &parts, &own, &ready, dir)
    })?;

    let table = NanTable::open(&artifact.dir, stream, artifact.key(), index.recordings.len())?;

    Ok((table, outcome))
  }
}
