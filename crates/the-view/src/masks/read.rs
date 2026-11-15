//! [`Masks`], a dataset's masks over one epochs view, read for the view's selected recordings, and
//! [`View::masks`], which builds or finds their artifact.

use std::ops::Range;
use std::sync::Arc;

use rayon::prelude::*;
use the_ir::EventKind;
use the_store::{Key, Outcome, Recipe, producer};

use super::build::write;
use super::tables::MaskTables;
use super::{MASKS_VERSION, MaskReport, NO_UNIT, nan, run, unit};
use crate::epochs::{Epochs, RecordingEpochs, recording};
use crate::error::ViewError;
use crate::produce::produce;
use crate::table::{at, code};
use crate::view::View;

/// A dataset's masks over one epochs view: the mapped tables, read for the view's selected recordings.
///
/// The tables list every recording of the dataset, whatever the view selects:
///
/// - A unit is named by its row in [`units`](Self::units). That is also its row in
///   [`Splits::unit_rows`](crate::Splits::unit_rows) for the same unit kind, so a fold's
///   [`Members`](crate::Members) index both.
/// - An epoch is named by its row in the epochs table. [`RecordingEpochs::row`] gives that row and
///   [`Epochs::at_row`] reads it back. [`nan_of`](Self::nan_of), [`nan_runs_of`](Self::nan_runs_of) and
///   [`owner_of`](Self::owner_of) take a recording's epochs and an epoch within it instead.
///
/// # The artifact
///
/// One store artifact per (epochs artifact, unit kind) holds:
///
/// | File | Shape, dtype | What |
/// | --- | --- | --- |
/// | [`UNITS`] | `(units, 4)` i64 | see [`unit`](mod@unit): recording, event, fixations beneath (-1: none), epochs |
/// | [`NAN`] | `(epochs, 2)` i64 | see [`nan`](mod@nan): per row of the epochs table, NaN elements and all elements |
/// | [`NAN_RUNS`] | `(runs, 3)` i64 | see [`run`](mod@run): epoch row, first element, length; sorted |
/// | [`OWNERS`] | `(epochs,)` i64 | per row of the epochs table, its unit's row in [`UNITS`], or [`NO_UNIT`] |
/// | [`UNIT_EPOCHS`] | `(owned,)` i64 | epoch rows grouped by unit, in [`UNITS`] order, rising within a unit |
/// | [`UNIT_EPOCH_OFFSETS`] | `(units + 1,)` i64 | unit `u`'s epochs are `UNIT_EPOCHS[offsets[u]..offsets[u + 1]]` |
/// | [`REPORT`] | JSON | one [`MaskReport`] per recording, in index order |
///
/// An epoch's elements are its segments' samples laid end to end, row-major (`row * channels + channel`). An epoch
/// belongs to the unit that is its first anchor, or to the nearest event of the unit kind above that anchor.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_view::{Epoch, View, nan, run, testing};
///
/// let root = the_view::testing::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// testing::blocks(&store, "blocks")?;
///
/// let view = View::open(&store, "blocks")?;
/// let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
/// let masks = view.masks(&epochs, EventKind::Trial)?;
/// let recording = epochs.recording(0).ok_or("one recording")?;
///
/// // The second epoch (a trial of 100 rows of 4 channels) has rows 50..60 NaN on every channel.
/// let counts = masks.nan_of(&recording, 1).ok_or("these epochs")?;
/// assert_eq!((counts[nan::NAN], counts[nan::ELEMENTS]), (40, 400));
///
/// let runs = masks.nan_runs_of(&recording, 1).ok_or("these epochs")?;
/// assert_eq!((runs.len(), runs[0][run::FIRST], runs[0][run::LEN]), (1, 200, 40));
///
/// // Each trial is a unit with one epoch, itself: from the epoch to its unit, and back to the epoch.
/// let unit = masks.owner_of(&recording, 1).ok_or("a trial")?;
/// assert_eq!(masks.epochs_of(unit), [1]);
///
/// let (found, epoch) = epochs.at_row(1).ok_or("a row of the table")?;
/// assert_eq!((found.position(), epoch), (recording.position(), 1));
/// # Ok(())
/// # }
/// ```
///
/// [`UNITS`]: crate::UNITS
/// [`NAN`]: crate::NAN
/// [`NAN_RUNS`]: crate::NAN_RUNS
/// [`OWNERS`]: crate::OWNERS
/// [`UNIT_EPOCHS`]: crate::UNIT_EPOCHS
/// [`UNIT_EPOCH_OFFSETS`]: crate::UNIT_EPOCH_OFFSETS
/// [`REPORT`]: crate::REPORT
#[derive(Debug)]
pub struct Masks {
  /// The unit kind.
  unit: EventKind,
  /// The artifact's key.
  key: Key,
  /// The key of the epochs artifact the masks are over.
  epochs: Key,
  /// Whether the artifact was built now or found.
  outcome: Outcome,
  /// Whether the dataset has fixation events, so the fixated mask exists.
  eyes: bool,
  /// The mapped tables, shared with the `View` that opened them.
  tables: Arc<MaskTables>,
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

  /// The key of the epochs artifact the masks are over.
  #[must_use]
  pub fn epochs(&self) -> Key {
    self.epochs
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

  /// Every recording's units (see [`unit`](mod@unit)), in (recording, event) order: every event of the unit kind,
  /// whether or not it has an epoch.
  ///
  /// [`Splits::unit_rows`](crate::Splits::unit_rows) lists the same units in the same order for the same unit kind,
  /// so a row here is a row there.
  #[must_use]
  pub fn units(&self) -> &[[i64; unit::WIDTH]] {
    self.tables.units()
  }

  /// The rows of [`units`](Self::units) that belong to the recording at `position` in the dataset index.
  ///
  /// Found by binary search; empty for a recording without units. [`RecordingEpochs::position`] gives the position.
  #[must_use]
  pub fn unit_range(&self, position: usize) -> Range<usize> {
    let (units, position) = (self.units(), code(position));
    let first = units.partition_point(|row| row[unit::RECORDING] < position);
    let end = units.partition_point(|row| row[unit::RECORDING] <= position);

    first..end
  }

  /// The units of the recording at `position` in the dataset index, in event order.
  ///
  /// They are a slice of the table: nothing is allocated.
  #[must_use]
  pub fn units_of(&self, position: usize) -> &[[i64; unit::WIDTH]] {
    &self.units()[self.unit_range(position)]
  }

  /// Each selected recording's position in the dataset index with its units, in index order, without allocating.
  pub fn selected(&self) -> impl Iterator<Item = (usize, &[[i64; unit::WIDTH]])> {
    self
      .selected
      .iter()
      .map(|&position| (position, self.units_of(position)))
  }

  /// The selected recordings' units, in (recording, event) order, as one vector of references built on each call;
  /// [`selected`](Self::selected) and [`units_of`](Self::units_of) give the same rows without it.
  #[must_use]
  pub fn selected_units(&self) -> Vec<&[i64; unit::WIDTH]> {
    self.selected().flat_map(|(_, units)| units).collect()
  }

  /// Per row of the epochs table, its NaN elements and all elements (see [`nan`]).
  ///
  /// The epochs table lists every recording of the dataset, so the row of an epoch is
  /// [`RecordingEpochs::row`], not its index in a narrowed view or within its recording;
  /// [`nan_of`](Self::nan_of) takes those.
  #[must_use]
  pub fn nan(&self) -> &[[i64; nan::WIDTH]] {
    self.tables.nan()
  }

  /// Every NaN run (see [`run`]), sorted by (epoch row, first element).
  #[must_use]
  pub fn runs(&self) -> &[[i64; run::WIDTH]] {
    self.tables.runs()
  }

  /// The NaN runs of row `epoch` of the dataset's epochs table, in order.
  ///
  /// None for an epoch without NaN (known without a search) or for a row past the table. [`RecordingEpochs::row`]
  /// gives an epoch's row; [`nan_runs_of`](Self::nan_runs_of) takes the epoch itself.
  #[must_use]
  pub fn nan_runs(&self, epoch: usize) -> &[[i64; run::WIDTH]] {
    // Most epochs have no NaN, and their count says so.
    if self.nan().get(epoch).is_none_or(|row| row[nan::NAN] == 0) {
      return &[];
    }

    let (runs, epoch) = (self.runs(), code(epoch));
    let first = runs.partition_point(|row| row[run::EPOCH] < epoch);
    let end = runs.partition_point(|row| row[run::EPOCH] <= epoch);

    &runs[first..end]
  }

  /// The table row of epoch `epoch` of `recording`, or `None` if `recording` is of another epochs view than the one
  /// these masks are over, or has no such epoch.
  fn row_of(&self, recording: &RecordingEpochs<'_>, epoch: usize) -> Option<usize> {
    (recording.artifact() == self.epochs && epoch < recording.len()).then(|| recording.row(epoch))
  }

  /// The NaN elements and all elements (see [`nan`]) of `recording`'s epoch `epoch`.
  ///
  /// `None` if `recording` is of another epochs view than the one these masks were made over, or has no such epoch:
  /// the counts of some other epoch are never returned.
  ///
  /// # Examples
  ///
  /// See [`Masks`].
  #[must_use]
  pub fn nan_of(&self, recording: &RecordingEpochs<'_>, epoch: usize) -> Option<[i64; nan::WIDTH]> {
    self.nan().get(self.row_of(recording, epoch)?).copied()
  }

  /// The NaN runs (see [`run`]) of `recording`'s epoch `epoch`, in order: the elements to mask when its segments'
  /// samples are laid end to end.
  ///
  /// `None` if `recording` is of another epochs view than the one these masks were made over, or has no such epoch.
  ///
  /// # Examples
  ///
  /// See [`Masks`].
  #[must_use]
  pub fn nan_runs_of(&self, recording: &RecordingEpochs<'_>, epoch: usize) -> Option<&[[i64; run::WIDTH]]> {
    self.row_of(recording, epoch).map(|row| self.nan_runs(row))
  }

  /// Each row of the epochs table's unit, as a row of [`units`](Self::units), or [`NO_UNIT`](crate::NO_UNIT).
  #[must_use]
  pub fn owners(&self) -> &[i64] {
    self.tables.owners()
  }

  /// The unit that row `epoch` of the dataset's epochs table belongs to, as a row of [`units`](Self::units).
  ///
  /// The unit is the epoch's first anchor, or the nearest event of the unit kind above it. `None` when there is
  /// none, or for a row past the table.
  ///
  /// # Examples
  ///
  /// See [`Masks`].
  #[must_use]
  pub fn owner(&self, epoch: usize) -> Option<usize> {
    self
      .tables
      .owners()
      .get(epoch)
      .filter(|&&owner| owner != NO_UNIT)
      .map(|&owner| at(owner))
  }

  /// The unit that `recording`'s epoch `epoch` belongs to, as a row of [`units`](Self::units).
  ///
  /// `None` when it belongs to none, and when `recording` is of another epochs view than the one these masks were
  /// made over or has no such epoch: the unit of some other epoch is never returned.
  #[must_use]
  pub fn owner_of(&self, recording: &RecordingEpochs<'_>, epoch: usize) -> Option<usize> {
    self.owner(self.row_of(recording, epoch)?)
  }

  /// The epochs that belong to unit `unit` (a row of [`units`](Self::units)), as rows of the epochs table, rising.
  ///
  /// None for a unit without epochs or a row past the table. This is how a fold's units become epochs: a row of
  /// [`Members`](crate::Members) is a `unit` here, and [`Epochs::at_row`] turns each epoch row into its recording's
  /// epochs and the epoch within them, whatever the view selects.
  ///
  /// # Examples
  ///
  /// See [`Masks`].
  #[must_use]
  pub fn epochs_of(&self, unit: usize) -> &[i64] {
    let offsets = self.tables.offsets();

    match (
      offsets.get(unit),
      unit.checked_add(1).and_then(|next| offsets.get(next)),
    ) {
      (Some(&first), Some(&end)) => self.tables.unit_epochs().get(at(first)..at(end)).unwrap_or(&[]),
      _ => &[],
    }
  }

  /// The selected recordings' reports, in index order.
  #[must_use]
  pub fn reports(&self) -> Vec<&MaskReport> {
    self
      .selected
      .iter()
      .map(|&position| &self.tables.reports[position])
      .collect()
  }

  /// The report of the recording at `position` in the dataset index, or `None` for a position it does not have.
  #[must_use]
  pub fn report(&self, position: usize) -> Option<&MaskReport> {
    self.tables.reports.get(position)
  }
}

impl View {
  /// The masks over `epochs` for `unit` events (words under fixation epochs, trials under trial epochs).
  ///
  /// They come from one store artifact per (epochs artifact, unit kind). It is built over every recording, on all
  /// cores, the first time, and mapped after. The fixated mask exists only when the dataset has fixation events. NaN
  /// comes from [`View::nan`], so a new epochs view or unit kind reads no sample. `epochs` must be of this `View`'s
  /// dataset.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`], before any work, if `epochs` was made over another dataset. Then as the store and the
  /// IR fail, and [`ViewError::Cancelled`] once the view's token fires.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Epoch, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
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
    self.cancel().check()?;

    let index = self.dataset().index();

    // The tables are read by recording position: another dataset's would be read as this one's, with no error.
    if epochs.dataset() != self.key() {
      return Err(ViewError::Request(format!(
        "the epochs were made over dataset index {}, not {} ({})",
        epochs.dataset(),
        self.key(),
        index.card.id
      )));
    }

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

    let (artifact, outcome) = produce(self.store(), &recipe, |dir| {
      // The epochs view checked only its selected recordings; a build reads them all.
      (0..index.recordings.len())
        .into_par_iter()
        .try_for_each(|position| tables.check_recording(dir, position))?;

      // What a recording holds while its masks are built, known before it is read: a row per unit event and, where
      // fixations are counted, per fixation event (both from the index), and a row per epoch (the epochs table).
      let weights: Vec<u64> = index
        .recordings
        .iter()
        .zip(tables.ranges())
        .map(|(entry, range)| {
          let events = |kind: &str| entry.events.get(kind).copied().unwrap_or(0);
          let fixations = if eyes { events(fixation) } else { 0 };

          events(unit.name())
            .saturating_add(fixations)
            .saturating_add(range[recording::COUNT].cast_unsigned())
        })
        .collect();

      write(
        &self.every_recording()?,
        &weights,
        tables,
        &nan,
        (unit, eyes),
        self.cancel(),
        dir,
      )
    })?;

    let opened = self
      .masks
      .get_or_open(&artifact.key(), || MaskTables::open(&artifact.dir, tables))?;

    Ok(Masks {
      unit,
      key: artifact.key(),
      epochs: epochs.key(),
      outcome,
      eyes,
      tables: opened,
      selected: self.selected().to_vec(),
    })
  }
}
