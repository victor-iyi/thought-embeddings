//! [`UnitMembers`]: which epochs make up each unit of a folded frame, in word order; and the per-epoch values that
//! order them (word index, ordinal), with the unit's word count and task.

use std::sync::Arc;

use rayon::prelude::*;
use the_ir::layout::{NONE, event};

use super::{Frame, UNSET};
use crate::epochs::epoch;
use crate::error::ViewError;
use crate::table::at;

/// Which epochs make up each unit of a frame's fold, in word order.
///
/// A unit is a row of the units table ([`Masks::units`](crate::Masks::units), [`Splits::unit_rows`]): one subject's
/// reading of one sentence, or one trial. Its members are its epochs ordered by (word index, ordinal), then by row;
/// a trial has one.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_view::testing::{self, CohortSize};
/// use the_view::{Epoch, Protocol, Signal, Split, View};
///
/// let root = the_view::testing::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// testing::cohort(&store, "cohort", CohortSize::SMALL)?;
///
/// let view = View::open(&store, "cohort")?;
/// let epochs = view.epochs(&Epoch::new(EventKind::Fixation, CohortSize::STREAM))?;
/// let masks = view.masks(&epochs, EventKind::Sentence)?;
/// let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
/// let frame = view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?;
///
/// // Each sentence's fixations, word by word: words 1, 2, 2, 3, 3, 3 of five.
/// let members = frame.unit_members()?;
/// let first = members.of(members.units()[0]);
/// let words: Vec<Option<u32>> = first.iter().map(|&row| frame.word_index(row)).collect();
/// assert_eq!(words, [1, 2, 2, 3, 3, 3].map(Some));
/// assert_eq!(first.iter().map(|&row| frame.ordinal(row)).collect::<Vec<_>>(), [0, 0, 1, 0, 1, 2]);
/// assert_eq!(frame.unit_words(first[0]), 5);
/// # Ok(())
/// # }
/// ```
///
/// [`Splits::unit_rows`]: crate::Splits::unit_rows
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitMembers {
  /// Unit `units[i]`'s members are `epochs[offsets[i]..offsets[i + 1]]`.
  offsets: Arc<[u64]>,
  /// Every member, unit after unit, as rows of the epochs table.
  epochs: Arc<[u32]>,
  /// The units that hold a member, rising.
  units: Arc<[u32]>,
}

impl UnitMembers {
  /// Unit rows that hold at least one epoch, rising.
  #[must_use]
  pub fn units(&self) -> &[u32] {
    &self.units
  }

  /// The epochs of `unit`, as rows of the epochs table, ordered by (word index, ordinal); empty for a unit the frame
  /// does not hold.
  #[must_use]
  pub fn of(&self, unit: u32) -> &[u32] {
    let Ok(at) = self.units.binary_search(&unit) else {
      return &[];
    };

    let (first, end) = (self.offsets[at], self.offsets[at + 1]);

    usize::try_from(first)
      .ok()
      .zip(usize::try_from(end).ok())
      .and_then(|(first, end)| self.epochs.get(first..end))
      .unwrap_or(&[])
  }

  /// How many units hold a member.
  #[must_use]
  pub fn len(&self) -> usize {
    self.units.len()
  }

  /// Whether no unit holds a member.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.units.is_empty()
  }

  /// Each epoch of `rows` its own unit, named by its row: the members of readings that are single epochs (a word
  /// reading). A repeated row is held once.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_view::UnitMembers;
  ///
  /// let members = UnitMembers::singletons(&[7, 3, 7]);
  ///
  /// assert_eq!(members.units(), [3, 7]);
  /// assert_eq!((members.of(7), members.of(5)), (&[7][..], &[][..]));
  /// ```
  #[must_use]
  pub fn singletons(rows: &[u32]) -> Self {
    let mut units = rows.to_vec();
    units.sort_unstable();
    units.dedup();

    let offsets: Arc<[u64]> = (0..=units.len() as u64).collect();
    let units: Arc<[u32]> = units.into();

    Self {
      offsets,
      epochs: Arc::clone(&units),
      units,
    }
  }
}

impl Frame {
  /// Units with their held epochs, each unit's in word order; epochs of length 0 are left out.
  ///
  /// Computed on all cores in one pass over the frame's epochs; the same on any number of threads.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`] outside a fold.
  ///
  /// # Examples
  ///
  /// See [`UnitMembers`].
  pub fn unit_members(&self) -> Result<UnitMembers, ViewError> {
    let Some(fold) = self.folded() else {
      return Err(ViewError::Request(
        "a frame has units only inside a fold: fold it first".into(),
      ));
    };

    let ordinals = self.ordinals();

    // (unit, word index, ordinal, row): the row breaks every tie, so an unstable sort gives one order.
    let mut keyed: Vec<(u32, Option<u32>, u32, u32)> = self
      .all
      .par_iter()
      .filter(|&&row| self.lengths[row as usize] > 0)
      .filter_map(|&row| {
        let unit = fold.unit(row);

        (unit != UNSET).then(|| (unit, self.word_index(row), ordinals[row as usize], row))
      })
      .collect();

    keyed.par_sort_unstable();

    let epochs: Arc<[u32]> = keyed.par_iter().map(|member| member.3).collect::<Vec<_>>().into();

    // The units and where each starts: the changes of unit along the sorted members.
    let starts: Vec<usize> = (0..keyed.len())
      .into_par_iter()
      .filter(|&at| at == 0 || keyed[at - 1].0 != keyed[at].0)
      .collect();

    let units: Arc<[u32]> = starts.par_iter().map(|&at| keyed[at].0).collect::<Vec<_>>().into();

    let offsets: Arc<[u64]> = starts
      .iter()
      .chain(std::iter::once(&keyed.len()))
      .map(|&at| at as u64)
      .collect();

    Ok(UnitMembers { offsets, epochs, units })
  }

  /// Position of epoch `row`'s group event in its unit as written (the word index); `None` when the unit has no
  /// order (a sentence epoch, a trial) or the frame does not hold the epoch.
  #[must_use]
  pub fn word_index(&self, row: u32) -> Option<u32> {
    let source = self.source(row)?;
    let group = self.epochs.tables().epochs().get(row as usize)?[epoch::GROUP];
    let found = source.recording.events().ok()?.get(at(group))?[event::WORD_INDEX];

    if found == NONE {
      return None;
    }

    u32::try_from(found).ok()
  }

  /// Order of epoch `row` among the epochs of its group event: several fixations of one word, in time order; 0 for
  /// an epoch the frame does not hold.
  ///
  /// The epochs of one group lie side by side in the epochs table, in time order, so this counts back along them.
  /// [`unit_members`](Self::unit_members) finds every epoch's in one pass.
  #[must_use]
  pub fn ordinal(&self, row: u32) -> u32 {
    if !self.holds(row) {
      return 0;
    }

    let rows = self.epochs.tables().epochs();
    let at = row as usize;
    let same = |other: &[i64; epoch::WIDTH]| {
      other[epoch::RECORDING] == rows[at][epoch::RECORDING] && other[epoch::GROUP] == rows[at][epoch::GROUP]
    };

    let before = rows[..at].iter().rev().take_while(|other| same(other)).count();

    u32::try_from(before).unwrap_or(u32::MAX)
  }

  /// Word count of epoch `row`'s unit as written; 0 when unknown (a trial) or the frame does not hold the epoch.
  #[must_use]
  pub fn unit_words(&self, row: u32) -> u32 {
    if !self.holds(row) {
      return 0;
    }

    self
      .epochs
      .at_row(row as usize)
      .and_then(|(recording, epoch)| recording.word_count(epoch).ok())
      .unwrap_or(0)
  }

  /// Task of epoch `row`'s unit, as a row of [`Splits::task_names`](crate::Splits::task_names); [`UNSET`] outside a
  /// fold or for an epoch without a unit.
  #[must_use]
  pub fn task(&self, row: u32) -> u32 {
    self.folded().map_or(UNSET, |fold| fold.task(row))
  }

  /// Every epoch row's ordinal among the epochs of its group event, indexed by row.
  fn ordinals(&self) -> Vec<u32> {
    let rows = self.epochs.tables().epochs();

    let starts: Vec<bool> = (0..rows.len())
      .into_par_iter()
      .map(|at| {
        at == 0
          || rows[at - 1][epoch::RECORDING] != rows[at][epoch::RECORDING]
          || rows[at - 1][epoch::GROUP] != rows[at][epoch::GROUP]
      })
      .collect();

    // A running count that each group's first epoch resets: each step depends on the one before, and is one add.
    let mut ordinals = Vec::with_capacity(rows.len());
    let mut count = 0_u32;

    for start in starts {
      count = if start { 0 } else { count.saturating_add(1) };
      ordinals.push(count);
    }

    ordinals
  }
}
