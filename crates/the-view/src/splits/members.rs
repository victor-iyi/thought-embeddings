//! A split, opened: [`Splits`] with its folds, each fold's [`Members`] derived when asked for, and
//! [`View::splits`], which builds or finds the artifact.

use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;
use the_store::{Key, Outcome};

use super::fold::{Marks, Plan, role};
use super::spec::{Exclusion, Fold, Role, Skipped, Split};
use super::units::{Qualified, UnitTable};
use super::{unit_column, unit_row};
use crate::table::at;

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
  /// The gallery-only units, rising.
  gallery: Vec<u32>,
}

// Held out of training only because their stimulus is a test stimulus, these readings were never trained on: a
// held-out evaluation may score them as candidates, and only as candidates, so a cross-reader gallery has positives.
// A near-duplicate's reading is not one: its text differs, so it would only be a near-equal distractor.
/// Code of a gallery-only unit in [`Splits::derive`]'s pass over the units, beside the role codes.
#[expect(clippy::cast_possible_truncation, reason = "four roles")]
const GALLERY: u8 = Role::ALL.len() as u8;

/// The slots of [`Splits::derive`]'s passes: one per role, then the gallery-only units.
const SLOTS: usize = GALLERY as usize + 1;

impl Members {
  /// The units in `role`, as rows of [`Splits::unit_rows`], rising.
  #[must_use]
  pub fn role(&self, role: Role) -> &[u32] {
    &self.runs[role.index()]
  }

  /// The gallery-only units, as rows of [`Splits::unit_rows`], rising: a training or validation subject's readings of
  /// a held-out stimulus, which have no role. Only a stimulus-held-out protocol has any.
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
  /// let view = View::open(&store, "readers")?.tasks(&["read"])?;
  /// let stimulus = view.splits(&Split::new(Protocol::LosoStimulus { percent: 50 }, EventKind::Sentence))?;
  /// let members = stimulus.members(0);
  ///
  /// assert!(!members.gallery().is_empty(), "the others read the held-out stimuli too");
  /// assert!(members.gallery().iter().all(|unit| Role::ALL.iter().all(|&role| !members.role(role).contains(unit))));
  ///
  /// let loso = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
  ///
  /// assert!(loso.members(0).gallery().is_empty(), "no stimulus is held out");
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn gallery(&self) -> &[u32] {
    &self.gallery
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
/// | [`PLANS`] | `(folds, 4)` i64 | held-out subject, training task, the two validators (-1 for none) |
/// | [`CHOSEN`] | `(chosen,)` u32 | the held-out or calibration stimuli, as rows of [`STIMULI`], fold after fold |
/// | [`CHOSEN_OFFSETS`] | `(folds + 1,)` i64 | fold `f`'s stimuli are `CHOSEN[offsets[f]..offsets[f + 1]]` |
/// | [`GROUPS`] | `(subjects,)` u32 | held-out groups only: each fold's group, as subject indexes, fold after fold |
/// | [`GROUP_OFFSETS`] | `(folds + 1,)` i64 | held-out groups only: fold `f`'s group is `GROUPS[offsets[f]..offsets[f + 1]]` |
/// | [`VALIDATING`] | `(stimuli,)` u32 | held-out stimuli only: the validation stimuli of its one fold, sorted |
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
/// [`SKIPPED`]: crate::SKIPPED
/// [`FOLDS`]: crate::FOLDS
/// [`View::splits`]: crate::View::splits
/// [`PLANS`]: crate::PLANS
/// [`CHOSEN_OFFSETS`]: crate::CHOSEN_OFFSETS
/// [`CHOSEN`]: crate::CHOSEN
/// [`GROUPS`]: crate::GROUPS
/// [`GROUP_OFFSETS`]: crate::GROUP_OFFSETS
/// [`VALIDATING`]: crate::VALIDATING
#[derive(Debug)]
pub struct Splits {
  /// The spec.
  pub(super) split: Split,
  /// The artifact's key.
  pub(super) key: Key,
  /// Whether the artifact was built now or found.
  pub(super) outcome: Outcome,
  /// The folds.
  pub(super) folds: Vec<Fold>,
  /// The folds that could not be built.
  pub(super) skipped: Vec<Skipped>,
  /// The units, shared with the view's other splits of the unit kind.
  pub(super) table: Arc<UnitTable>,
  /// Each fold's plan.
  pub(super) plans: Vec<Plan>,
  /// The units the protocol can place, in order, and the others' exclusions; shared with the units table.
  pub(super) qualifying: Arc<Qualified>,
  // One fold's members can be most of the units (a training role), so only the last fold asked for is kept: the
  // cache stays one fold however many are visited, and a fold costs one parallel pass to derive again.
  /// The last fold whose members were asked for, and its members.
  pub(super) last: Mutex<Option<(usize, Arc<Members>)>>,
  /// Whether each recording of the index is selected.
  pub(super) selected: Vec<bool>,
  /// Whether every recording is selected.
  pub(super) everything: bool,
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

  /// Every stimulus's content id, sorted: a stimulus is its row here, as in [`unit_column::STIMULUS`].
  ///
  /// A content id is the same for every reader of the same normalised text, so it is what joins readings across
  /// subjects and datasets.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Protocol, Split, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::readers(&store, "readers")?;
  ///
  /// let splits = View::open(&store, "readers")?.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
  ///
  /// // Six stimuli, the first two near-duplicates; rows rise with the ids.
  /// assert_eq!(splits.stimuli().len(), 6);
  /// assert!(splits.stimuli().windows(2).all(|pair| pair[0] < pair[1]));
  /// assert_eq!(splits.subject_names().len(), 6);
  /// assert_eq!(splits.task_names(), ["listen", "read"]);
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn stimuli(&self) -> &[u64] {
    self.table.stimuli_ids()
  }

  /// The names of the non-aggregate subjects, sorted: row `i` is subject `i` of [`unit_column::SUBJECT`] and of
  /// [`Frame::subjects`](crate::Frame::subjects).
  #[must_use]
  pub fn subject_names(&self) -> &[String] {
    &self.table.names.subjects
  }

  /// The names of every recording's tasks, sorted: row `i` is task `i` of [`unit_column::TASK`].
  #[must_use]
  pub fn task_names(&self) -> &[String] {
    &self.table.names.tasks
  }

  /// The stimuli that are near-duplicates of `stimulus` (rows of [`stimuli`](Self::stimuli)), rising; empty for a
  /// stimulus with none or one that does not exist.
  ///
  /// Two stimuli are near-duplicates when their word sets pass [`NEAR_DUPLICATE`](crate::NEAR_DUPLICATE).
  #[must_use]
  pub fn near(&self, stimulus: u32) -> &[u32] {
    self.table.neighbours(stimulus)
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

    let (columns, marks) = (self.table.columns(), Marks::of(plan, &self.table));
    let qualifying = &self.qualifying.0;

    let roles: Vec<u8> = qualifying
      .par_iter()
      .map(
        |&u| match self::role(&columns[u as usize], plan, &marks, self.split.protocol) {
          Ok(role) => role as u8,
          Err(Exclusion::HeldOutStimulus) => GALLERY,
          Err(_) => u8::MAX,
        },
      )
      .collect();

    // One slot per role and one for the gallery-only units, counted and filled in the same two passes.
    let counts: Vec<[usize; SLOTS]> = roles
      .par_chunks(CHUNK)
      .map(|chunk| {
        let mut counts = [0_usize; SLOTS];

        for &r in chunk.iter().filter(|&&r| r <= GALLERY) {
          counts[r as usize] += 1;
        }

        counts
      })
      .collect();

    let mut slots: [Vec<u32>; SLOTS] = std::array::from_fn(|slot| vec![0; counts.iter().map(|c| c[slot]).sum()]);
    let mut rest: [&mut [u32]; SLOTS] = slots.each_mut().map(Vec::as_mut_slice);
    let mut slices: Vec<[&mut [u32]; SLOTS]> = Vec::with_capacity(counts.len());

    for chunk in &counts {
      let mut heads: [&mut [u32]; SLOTS] = Default::default();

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
        let mut filled = [0_usize; SLOTS];

        for (&u, &r) in units.iter().zip(roles).filter(|&(_, &r)| r <= GALLERY) {
          out[r as usize][filled[r as usize]] = u;
          filled[r as usize] += 1;
        }
      });

    let [train, validation, test, calibration, gallery] = slots;

    Members {
      runs: [train, validation, test, calibration],
      gallery,
    }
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
