//! A frame inside one fold of a split: each epoch's role, unit and stimulus, from the masks' units and the split's
//! members.

use rayon::prelude::*;
use the_store::Key;

use super::{Frame, UNSET};
use crate::error::ViewError;
use crate::masks::Masks;
use crate::splits::{Role, Split, Splits, unit_column};

/// Marks an epoch with no role in a fold.
const NO_ROLE: u8 = u8::MAX;

/// A frame's fold: the split it is a fold of, and each epoch's place in it.
#[derive(Debug, Clone)]
pub(crate) struct Folded {
  /// The masks' key.
  masks: Key,
  /// The split's key.
  splits: Key,
  /// The split's spec: its protocol, unit and seed.
  pub(crate) split: Split,
  /// The fold's index in the split.
  pub(crate) index: usize,
  /// Each role's epochs, as rows of the epochs table, rising.
  roles: [Vec<u32>; 4],
  /// Each epoch row's role, or [`NO_ROLE`].
  role_of: Vec<u8>,
  /// Each epoch row's unit, as a row of the units table, or [`UNSET`].
  units: Vec<u32>,
  /// Each epoch row's stimulus, as a row of the split's stimuli, or [`UNSET`].
  stimuli: Vec<u32>,
  /// The split's stimuli: each one's content id, by row.
  stimulus_ids: Vec<u64>,
  /// Each epoch row's task, as a row of the split's task names, or [`UNSET`].
  tasks: Vec<u32>,
  /// The fold's gallery-only units, as rows of the units table, rising.
  gallery: Vec<u32>,
}

impl Folded {
  /// The masks' key, the split's key and the fold: what the fold adds to a frame's identity.
  pub(crate) fn identity(&self) -> (Key, Key, usize) {
    (self.masks, self.splits, self.index)
  }

  /// The epochs in `role`.
  pub(crate) fn role(&self, role: Role) -> &[u32] {
    &self.roles[role.index()]
  }

  /// Epoch `row`'s role.
  pub(crate) fn role_of(&self, row: u32) -> Option<Role> {
    self.role_of.get(row as usize).and_then(|&code| Role::from_code(code))
  }

  /// The gallery-only units.
  pub(crate) fn gallery(&self) -> &[u32] {
    &self.gallery
  }

  /// Epoch `row`'s unit, or [`UNSET`].
  pub(crate) fn unit(&self, row: u32) -> u32 {
    self.units.get(row as usize).copied().unwrap_or(UNSET)
  }

  /// Epoch `row`'s stimulus, or [`UNSET`].
  pub(crate) fn stimulus(&self, row: u32) -> u32 {
    self.stimuli.get(row as usize).copied().unwrap_or(UNSET)
  }

  /// The content id of epoch `row`'s stimulus: its unit's text as the split read it; `None` without one.
  pub(crate) fn stimulus_id(&self, row: u32) -> Option<u64> {
    self.stimulus_ids.get(self.stimulus(row) as usize).copied()
  }

  /// Epoch `row`'s task, or [`UNSET`].
  pub(crate) fn task(&self, row: u32) -> u32 {
    self.tasks.get(row as usize).copied().unwrap_or(UNSET)
  }
}

impl Frame {
  /// The same frame inside fold `fold` of `splits`: each epoch takes the role of the unit `masks` says it belongs
  /// to, and an epoch whose unit has no role in the fold has none.
  ///
  /// The frame's id changes with the fold, so a fit made in one fold is refused in another.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`], before any work, if `masks` is over other epochs than the frame's, `masks` and `splits`
  /// are of different unit kinds or units, or the split has no fold `fold`.
  ///
  /// # Examples
  ///
  /// See [`Frame`].
  pub fn fold(mut self, masks: &Masks, splits: &Splits, fold: usize) -> Result<Self, ViewError> {
    if masks.epochs() != self.epochs.key() {
      return Err(ViewError::Request(format!(
        "the masks are over epochs {}, not the frame's {}",
        masks.epochs(),
        self.epochs.key()
      )));
    }

    if masks.unit() != splits.spec().unit || masks.units().len() != splits.unit_rows().len() {
      return Err(ViewError::Request(format!(
        "the masks list {} {} units and the split {} {} units: they must be of one unit kind",
        masks.units().len(),
        masks.unit().name(),
        splits.unit_rows().len(),
        splits.spec().unit.name()
      )));
    }

    // Equal counts are not enough: the units must be the same (recording, event) rows, so a unit's role is its own.
    let same = masks
      .units()
      .par_iter()
      .zip(splits.unit_rows().par_iter())
      .all(|(masked, split)| masked[..2] == split[..]);

    if !same {
      return Err(ViewError::Request(
        "the masks and the split list different units: they were made over different datasets".into(),
      ));
    }

    if fold >= splits.folds().len() {
      return Err(ViewError::Request(format!(
        "the split has {} folds, not fold {fold}",
        splits.folds().len()
      )));
    }

    let members = splits.members(fold);
    let columns = splits.unit_columns();

    // Each unit's role; units are disjoint between roles.
    let mut unit_role = vec![NO_ROLE; columns.len()];

    for role in Role::ALL {
      for &unit in members.role(role) {
        unit_role[unit as usize] = role as u8;
      }
    }

    let placed: Vec<(u8, u32, u32, u32)> = (0..self.lengths.len())
      .into_par_iter()
      .map(|row| {
        let unit = (self.source_of[row] != UNSET).then(|| masks.owner(row)).flatten();

        unit.map_or((NO_ROLE, UNSET, UNSET, UNSET), |unit| {
          (
            unit_role[unit],
            u32::try_from(unit).unwrap_or(UNSET),
            columns[unit][unit_column::STIMULUS],
            columns[unit][unit_column::TASK],
          )
        })
      })
      .collect();

    let role_of: Vec<u8> = placed.iter().map(|p| p.0).collect();
    let roles = Role::ALL.map(|role| {
      self
        .all
        .par_iter()
        .copied()
        .filter(|&row| role_of[row as usize] == role as u8)
        .collect()
    });

    self.fold = Some(Folded {
      masks: masks.key(),
      splits: splits.key(),
      split: *splits.spec(),
      index: fold,
      roles,
      role_of,
      units: placed.iter().map(|p| p.1).collect(),
      stimuli: placed.iter().map(|p| p.2).collect(),
      stimulus_ids: splits.stimuli().to_vec(),
      tasks: placed.iter().map(|p| p.3).collect(),
      gallery: members.gallery().to_vec(),
    });

    self.id = self.identity();

    Ok(self)
  }
}
