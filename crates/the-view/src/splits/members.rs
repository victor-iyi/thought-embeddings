//! A split, opened: [`Splits`] with its folds, each fold's [`Members`] derived when asked for, and
//! [`View::splits`], which builds or finds the artifact.

use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;
use the_store::{Determinism, Key, Outcome, Recipe, producer};

use super::fold::{Marks, Plan, role};
use super::plans::{read_plans, write_split};
use super::spec::{Fold, Protocol, Role, Skipped, Split};
use super::units::{Qualified, UnitTable};
use super::{FOLDS, SKIPPED, SPLITS_VERSION, unit_column, unit_row};
use crate::error::ViewError;
use crate::json::read_json;
use crate::table::at;
use crate::view::View;

/// One fold's members per role, as rows of [`Splits::unit_rows`], sorted.
///
/// A row is also a row of [`Masks::units`](crate::Masks::units) for the same unit kind, so
/// [`Masks::epochs_of`](crate::Masks::epochs_of) gives a member's epochs.
///
/// # Examples
///
/// From a fold to the samples it trains on:
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_view::{Epoch, Protocol, Role, Split, View, testing};
///
/// let root = the_view::testing::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// testing::readers(&store, "readers")?;
///
/// let view = View::open(&store, "readers")?;
/// let epochs = view.epochs(&Epoch::new(EventKind::Sentence, "eeg"))?;
/// let masks = view.masks(&epochs, EventKind::Sentence)?;
/// let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
///
/// // Fold 0 holds S1 out. A member is a row of the masks' units, which lists the member's epochs.
/// let members = splits.members(0);
/// let mut rows = 0;
///
/// for &unit in members.role(Role::Train) {
///   for &row in masks.epochs_of(unit as usize) {
///     let (recording, epoch) = epochs.at_row(usize::try_from(row)?).ok_or("a selected recording")?;
///
///     for segment in recording.segments_of(epoch) {
///       rows += recording.samples(segment)?.len() / recording.channels();
///     }
///   }
/// }
///
/// // Of the five other subjects two validate and three train: 8 sentences each, 100 rows a sentence.
/// assert_eq!(rows, 3 * 8 * 100);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Members {
  /// Units per role, in [`Role`] order.
  runs: [Vec<u32>; 4],
}

impl Members {
  /// The units in `role`, as rows of [`Splits::unit_rows`], rising.
  #[must_use]
  pub fn role(&self, role: Role) -> &[u32] {
    &self.runs[role.index()]
  }
}

/// A dataset's split: its folds, and each fold's members derived when asked for, read for the view's selected
/// recordings.
///
/// # Which units take part
///
/// A unit qualifies when it has an extent in a neural stream; the rest are excluded and counted. Whether those
/// samples are finite is the masks' business, not the split's. Units are placed by subject and by their text's
/// content id, so held-out stimuli work for sentences and class labels alike.
///
/// Content ids miss texts that differ only slightly. Such near-duplicates (see [`NEAR_DUPLICATE`]), and ids whose
/// texts are equal once normalised, are held out with their twin where a protocol holds stimuli out. That is one
/// hop: a twin's own twins are not held out. They are also counted in each transfer cell's [`Overlap`]. A subject
/// without a qualifying unit has no fold; it is listed with the skipped ones.
///
/// # The artifacts
///
/// The units of a (dataset, unit kind) are built once and shared by every protocol, seed and share. They are keyed
/// by the tables they read: each recording's events, event texts and extents, and its subject, task and neural
/// streams.
///
/// | File | Shape, dtype | What |
/// | --- | --- | --- |
/// | [`UNIT_ROWS`] | `(units, 2)` i64 | see [`unit_row`]: every unit, qualifying or not: recording, event; sorted |
/// | [`UNIT_COLUMNS`] | `(units, 4)` u32 | see [`unit_column`]: subject, task, stimulus, has neural samples or not |
/// | [`STIMULI`] | `(stimuli,)` u64 | the units' content ids, sorted: a stimulus is its row here |
/// | [`CLASSES`] | `(stimuli,)` u32 | each stimulus's canonical text, as a class: equal texts share one |
/// | [`NEAR_OFFSETS`], [`NEAR`] | `(stimuli + 1,)` i64, `(edges,)` u32 | each stimulus's near-duplicates |
/// | [`NAMES`] | JSON | subject and task names, by index |
///
/// The split itself is one artifact per (spec, units). It is keyed by the spec and the units' content, so lowering a
/// dataset again without changing a unit leaves it a hit. It holds each fold's plan, not its members: those are
/// derived on first use, in one pass on all cores.
///
/// | File | Shape, dtype | What |
/// | --- | --- | --- |
/// | [`PLANS`] | `(folds, 4)` i64 | held-out subject, training task (-1 for none), the two validators |
/// | [`CHOSEN`] | `(chosen,)` u32 | the held-out or calibration stimuli, as rows of [`STIMULI`], fold after fold |
/// | [`CHOSEN_OFFSETS`] | `(folds + 1,)` i64 | fold `f`'s stimuli are `CHOSEN[offsets[f]..offsets[f + 1]]` |
/// | [`FOLDS`] | JSON | one [`Fold`] per fold: who is held out and validates, counts, exclusions, overlaps |
/// | [`SKIPPED`] | JSON | one [`Skipped`] per fold that could not be built, with why |
///
/// [`Fold`] counts cover every recording of the dataset; [`Splits::units`] reads the view's selected recordings only.
///
/// # Examples
///
/// See [`View::splits`], and [`Members`] for the path from a fold to its samples.
///
/// [`NEAR_DUPLICATE`]: crate::NEAR_DUPLICATE
/// [`Overlap`]: crate::Overlap
/// [`UNIT_ROWS`]: crate::UNIT_ROWS
/// [`UNIT_COLUMNS`]: crate::UNIT_COLUMNS
/// [`unit_column`]: crate::unit_column
/// [`STIMULI`]: crate::STIMULI
/// [`CLASSES`]: crate::CLASSES
/// [`NEAR_OFFSETS`]: crate::NEAR_OFFSETS
/// [`NEAR`]: crate::NEAR
/// [`NAMES`]: crate::NAMES
/// [`PLANS`]: crate::PLANS
/// [`CHOSEN_OFFSETS`]: crate::CHOSEN_OFFSETS
/// [`CHOSEN`]: crate::CHOSEN
#[derive(Debug)]
pub struct Splits {
  /// The spec.
  split: Split,
  /// The artifact's key.
  key: Key,
  /// Whether the artifact was built now or found.
  outcome: Outcome,
  /// The folds.
  folds: Vec<Fold>,
  /// The folds that could not be built.
  skipped: Vec<Skipped>,
  /// The units, shared with the view's other splits of the unit kind.
  table: Arc<UnitTable>,
  /// Each fold's plan.
  plans: Vec<Plan>,
  /// The units the protocol can place, in order, and the others' exclusions; shared with the units table.
  qualifying: Arc<Qualified>,
  // One fold's members can be most of the units (a training role), so only the last fold asked for is kept: the
  // cache stays one fold however many are visited, and a fold costs one parallel pass to derive again.
  /// The last fold whose members were asked for, and its members.
  last: Mutex<Option<(usize, Arc<Members>)>>,
  /// Whether each recording of the index is selected.
  selected: Vec<bool>,
  /// Whether every recording is selected.
  everything: bool,
}

impl Splits {
  /// The spec the split was made from.
  #[must_use]
  pub fn spec(&self) -> &Split {
    &self.split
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

  /// The folds, in order. Their counts cover every recording of the dataset.
  #[must_use]
  pub fn folds(&self) -> &[Fold] {
    &self.folds
  }

  /// The folds the protocol asks for that could not be built, with why.
  #[must_use]
  pub fn skipped(&self) -> &[Skipped] {
    &self.skipped
  }

  /// Every unit (see [`unit_row`]), whatever its role, in (recording, event) order: every event of the unit kind in
  /// every recording of the dataset.
  ///
  /// [`Masks::units`](crate::Masks::units) lists the same units in the same order for the same unit kind, so a row
  /// here is a row there.
  #[must_use]
  pub fn unit_rows(&self) -> &[[i64; unit_row::WIDTH]] {
    self.table.rows()
  }

  /// Every unit's columns (see [`unit_column`]): subject, task, stimulus and whether it has neural samples, by the
  /// same rows as [`unit_rows`](Self::unit_rows).
  ///
  /// [`unit_column`]: crate::unit_column
  #[must_use]
  pub fn unit_columns(&self) -> &[[u32; unit_column::WIDTH]] {
    self.table.columns()
  }

  /// The members of fold `fold`, over every recording of the dataset.
  ///
  /// `fold` is the fold's index in [`folds`](Self::folds); a fold that does not exist has no members. The members
  /// are derived in one pass on all cores. The last fold asked for is kept, so asking for it again, or holding the
  /// result through a training loop, costs nothing.
  ///
  /// # Examples
  ///
  /// See [`Members`].
  #[must_use]
  pub fn members(&self, fold: usize) -> Arc<Members> {
    let Some(plan) = self.plans.get(fold) else {
      return Arc::default();
    };

    if let Some((cached, members)) = self.last.lock().unwrap_or_else(PoisonError::into_inner).as_ref()
      && *cached == fold
    {
      return Arc::clone(members);
    }

    // Derived without the lock: the work is parallel, and a thread waiting on it may take another job asking for a
    // fold. Two threads may then derive one fold; the first kept is returned to both.
    let members = Arc::new(self.derive(plan));
    let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);

    if let Some((cached, kept)) = last.as_ref()
      && *cached == fold
    {
      return Arc::clone(kept);
    }

    *last = Some((fold, Arc::clone(&members)));

    members
  }

  /// The members of the fold `plan` describes, on all cores: each unit's role, then each role's run filled at its
  /// exact length, every chunk of units writing its own slice.
  fn derive(&self, plan: &Plan) -> Members {
    const CHUNK: usize = 1 << 16;

    let (columns, marks) = (self.table.columns(), Marks::new(&plan.chosen, &self.table));
    let qualifying = &self.qualifying.0;

    let roles: Vec<u8> = qualifying
      .par_iter()
      .map(|&u| self::role(&columns[u as usize], plan, &marks, self.split.protocol).map_or(u8::MAX, |r| r as u8))
      .collect();

    let counts: Vec<[usize; 4]> = roles
      .par_chunks(CHUNK)
      .map(|chunk| {
        let mut counts = [0_usize; 4];

        for &r in chunk.iter().filter(|&&r| r != u8::MAX) {
          counts[r as usize] += 1;
        }

        counts
      })
      .collect();

    let mut runs: [Vec<u32>; 4] = Role::ALL.map(|role| vec![0; counts.iter().map(|c| c[role.index()]).sum()]);
    let mut rest: [&mut [u32]; 4] = runs.each_mut().map(Vec::as_mut_slice);
    let mut slices: Vec<[&mut [u32]; 4]> = Vec::with_capacity(counts.len());

    for chunk in &counts {
      let mut heads: [&mut [u32]; 4] = Default::default();

      for (r, head) in heads.iter_mut().enumerate() {
        let (taken, left) = std::mem::take(&mut rest[r]).split_at_mut(chunk[r]);
        (*head, rest[r]) = (taken, left);
      }

      slices.push(heads);
    }

    qualifying
      .par_chunks(CHUNK)
      .zip(roles.par_chunks(CHUNK))
      .zip(slices)
      .for_each(|((units, roles), out)| {
        let mut filled = [0_usize; 4];

        for (&u, &r) in units.iter().zip(roles).filter(|&(_, &r)| r != u8::MAX) {
          out[r as usize][filled[r as usize]] = u;
          filled[r as usize] += 1;
        }
      });

    Members { runs }
  }

  /// The units of fold `fold` in `role`, from the selected recordings, as (recording position, event row), in order.
  ///
  /// `fold` is the fold's index in [`folds`](Self::folds); a fold that does not exist has no units. The result is a
  /// new vector each call, filled on all cores: a loop that reads a fold every step holds
  /// [`members`](Self::members) instead.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Protocol, Role, Split, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::readers(&store, "readers")?;
  ///
  /// // Fold 0 holds S1 out; S1's recordings are the first two of the index (`listen`, then `read`).
  /// let view = View::open(&store, "readers")?;
  /// let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
  /// let test = splits.units(0, Role::Test);
  /// assert_eq!(test.len(), 9);
  /// assert!(test.iter().all(|&(position, _)| position < 2));
  ///
  /// // The same units as rows of the units table, which is what `members` holds.
  /// let members = splits.members(0);
  /// let rows = members.role(Role::Test);
  /// assert_eq!(rows.len(), test.len());
  /// assert_eq!(splits.unit_rows()[rows[0] as usize], [0, test[0].1]);
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn units(&self, fold: usize, role: Role) -> Vec<(usize, i64)> {
    let (rows, members) = (self.unit_rows(), self.members(fold));

    members
      .role(role)
      .par_iter()
      .map(|&u| rows[u as usize])
      .filter(|row| {
        self.everything
          || self
            .selected
            .get(at(row[unit_row::RECORDING]))
            .copied()
            .unwrap_or(false)
      })
      .map(|row| (at(row[unit_row::RECORDING]), row[unit_row::EVENT]))
      .collect()
  }
}

impl View {
  /// The split `split` describes.
  ///
  /// It comes from one store artifact per (spec, units), built on all cores the first time and mapped after. Its
  /// units are another artifact, shared by every split of the unit kind. Each fold's promises are checked as it is
  /// built: [`Protocol`] lists them.
  ///
  /// # Errors
  ///
  /// Before any work: [`ViewError::Unmet`] if the dataset lacks `subjects.multi` (or `tasks.multi` for transfer), and
  /// [`ViewError::Request`] for no event of the unit kind, fewer than four subjects, or a percent outside 1 to 99. In
  /// the build: fewer than four subjects with qualifying units, no fold that could be built, or more than
  /// [`MAX_NEAR_CANDIDATES`] candidates or [`MAX_NEAR_PAIRS`] near-duplicates. Then as the store and the IR fail.
  ///
  /// [`MAX_NEAR_CANDIDATES`]: super::MAX_NEAR_CANDIDATES
  /// [`MAX_NEAR_PAIRS`]: super::MAX_NEAR_PAIRS
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Protocol, Role, Split, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::readers(&store, "readers")?;
  ///
  /// let view = View::open(&store, "readers")?;
  /// let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
  /// assert_eq!(splits.folds().len(), 6);
  /// assert_eq!(splits.members(0).role(Role::Test).len(), 9, "S1's 9 sentences with EEG");
  /// # Ok(())
  /// # }
  /// ```
  pub fn splits(&self, split: &Split) -> Result<Splits, ViewError> {
    let index = self.dataset().index();
    let mut needed = vec![the_ir::Capability::SubjectsMulti];

    if split.protocol == Protocol::TransferTask {
      needed.push(the_ir::Capability::TasksMulti);
    }

    let missing = index.missing(&needed);

    if !missing.is_empty() {
      return Err(ViewError::Unmet {
        dataset: index.card.id.clone(),
        missing,
      });
    }

    let unit = split.unit.name();

    if !index
      .recordings
      .iter()
      .any(|entry| entry.events.get(unit).is_some_and(|&n| n > 0))
    {
      return Err(ViewError::Request(format!(
        "dataset {} has no {unit} events",
        index.card.id
      )));
    }

    if index.subjects.len() < 4 {
      return Err(ViewError::Request(format!(
        "{} subjects: a fold needs one held out, two validating and at least one training",
        index.subjects.len()
      )));
    }

    if let Protocol::LosoStimulus { percent } | Protocol::Enrollment { percent } = split.protocol
      && !(1..=99).contains(&percent)
    {
      return Err(ViewError::Request(format!("a share of {percent}%: it must be 1 to 99")));
    }

    let table = self.split_units(split.unit)?;

    let recipe = Recipe::new("view.splits", producer!("the-view/splits", SPLITS_VERSION))
      .params(&(split, table.output.to_hex()))?;

    let (artifact, outcome) = self
      .store()
      .get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
        write_split(&table, split, dir).map_err(Into::into)
      })?;

    let folds: Vec<Fold> = read_json(&artifact.dir, FOLDS)?;
    let plans = read_plans(&artifact.dir, &table, folds.len())?;
    let qualifying = table.qualifying(split.protocol);
    let selected = self.selection();

    Ok(Splits {
      split: *split,
      key: artifact.key(),
      outcome,
      skipped: read_json(&artifact.dir, SKIPPED)?,
      last: Mutex::new(None),
      folds,
      table,
      plans,
      qualifying,
      everything: selected.iter().all(|&s| s),
      selected,
    })
  }
}
