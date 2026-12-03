//! Held-out groups: the folds of [`Protocol::HoldOutGroups`](super::Protocol::HoldOutGroups), dealt from the seed, and their groups read back.

use std::path::Path;

use rayon::prelude::*;
use the_ir::IrError;

use super::fold::Plan;
use super::seeded::Seeded;
use super::spec::Skipped;
use super::unit_column::NONE;
use super::units::UnitTable;
use super::{GROUP_OFFSETS, GROUPS};
use crate::error::ViewError;
use crate::table::{at, flat, open_flat};

/// The folds of [`Protocol::HoldOutGroups`](super::Protocol::HoldOutGroups): `candidates` (subjects with qualifying units, rising) shuffled by the
/// seed and dealt in turn into `groups` groups, each sorted, the groups in the order of their first subject.
///
/// Each fold's validators are drawn by the seed among the subjects outside its group; a group with fewer than three
/// subjects outside it is skipped.
///
/// # Errors
///
/// [`ViewError::Request`] for fewer than two groups, or more groups than candidates.
pub(super) fn group_plans(
  seed: u64,
  groups: u8,
  candidates: &[u32],
  table: &UnitTable,
) -> Result<Vec<Result<Plan, Skipped>>, ViewError> {
  let count = usize::from(groups);

  if count < 2 || count > candidates.len() {
    return Err(ViewError::Request(format!(
      "{groups} held-out groups of {} subjects with qualifying units: there must be at least two, and no more than \
       the subjects",
      candidates.len()
    )));
  }

  let dealt = Seeded::new(seed, "groups").shuffled(candidates.to_vec());
  let mut members: Vec<Vec<u32>> = vec![Vec::new(); count];

  for (at, subject) in dealt.into_iter().enumerate() {
    members[at % count].push(subject);
  }

  for group in &mut members {
    group.sort_unstable();
  }

  members.sort_unstable();

  let names = &table.names;

  Ok(
    members
      .into_par_iter()
      .map(|group| {
        let others: Vec<u32> = candidates
          .iter()
          .copied()
          .filter(|s| group.binary_search(s).is_err())
          .collect();

        let plan = Plan {
          held_out: group[0],
          group,
          task: NONE,
          validation: [NONE; 2],
          chosen: Vec::new(),
          validating: Vec::new(),
        };

        let label = plan.name(names);

        if others.len() < 3 {
          return Err(Skipped {
            held_out: label,
            task: None,
            reason: format!(
              "{} subjects outside the group keep units to validate and train: at least three are needed",
              others.len()
            ),
          });
        }

        let picked = Seeded::new(seed, &format!("validation/{label}")).shuffled(others);

        Ok(Plan {
          validation: [picked[0], picked[1]],
          ..plan
        })
      })
      .collect(),
  )
}

/// Each fold's held-out group read back, checked: rising, distinct subjects that exist, the groups disjoint.
///
/// # Errors
///
/// [`ViewError::Ir`] naming the broken invariant, [`ViewError::Store`] if a table has the wrong dtype.
pub(super) fn read_groups(dir: &Path, folds: usize, subjects: usize) -> Result<Vec<Vec<u32>>, ViewError> {
  let invalid = |reason: &str| ViewError::Ir(IrError::invalid(dir, reason.to_owned()));
  let (offsets, members) = (open_flat::<i64>(dir, GROUP_OFFSETS)?, open_flat::<u32>(dir, GROUPS)?);
  let (offsets, members) = (flat(&offsets), flat(&members));

  let spans = offsets.len() == folds + 1
    && offsets.first() == Some(&0)
    && offsets.last().is_some_and(|&end| at(end) == members.len())
    && offsets.windows(2).all(|pair| pair[0] < pair[1]);

  let mut seen = vec![false; subjects];
  let mut groups = Vec::with_capacity(folds);

  for f in 0..folds.min(offsets.len().saturating_sub(1)) {
    let group = &members[at(offsets[f]).min(members.len())..at(offsets[f + 1]).min(members.len())];

    if !group.windows(2).all(|pair| pair[0] < pair[1]) || group.iter().any(|&s| s as usize >= subjects) {
      return Err(invalid("a held-out group is not a rising list of existing subjects"));
    }

    for &s in group {
      if std::mem::replace(&mut seen[s as usize], true) {
        return Err(invalid("a subject is in two held-out groups"));
      }
    }

    groups.push(group.to_vec());
  }

  if !spans {
    return Err(invalid("the held-out groups and the folds disagree"));
  }

  Ok(groups)
}
