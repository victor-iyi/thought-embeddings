//! One fold: its [`Plan`], the [`Marks`] of its chosen stimuli and their twins, each unit's role, and the
//! [`Fold`] built from them and checked against its protocol's promises.

use std::collections::BTreeMap;

use rayon::prelude::*;

use super::spec::{Exclusion, Fold, GROUP_JOIN, Overlap, Protocol, Role, Skipped, Split};
use super::unit_column::{self, NONE};
use super::units::{Names, UnitTable};
use crate::error::ViewError;

/// What one fold's roles come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Plan {
  /// The held-out subject's index: the first of the group under [`Protocol::HoldOutGroups`].
  pub(super) held_out: u32,
  /// Every held-out subject's index, sorted: `[held_out]`, or the group under [`Protocol::HoldOutGroups`].
  pub(super) group: Vec<u32>,
  /// The training task's index, or [`NONE`].
  pub(super) task: u32,
  /// The two validation subjects' indexes.
  pub(super) validation: [u32; 2],
  /// The held-out ([`Protocol::LosoStimulus`]) or calibration ([`Protocol::Enrollment`]) stimuli, sorted.
  pub(super) chosen: Vec<u32>,
}

// One hop, not transitive: a stimulus near a near-duplicate of a chosen one is not marked. That is what the promise
// needs (no stimulus on the other side is near a chosen one), and a chain would grow with the threshold's noise.
/// A fold's stimuli as flags: chosen, and the others that share a chosen one's canonical text or are its
/// near-duplicates.
pub(super) struct Marks {
  /// Whether each stimulus is chosen.
  pub(super) chosen: Vec<bool>,
  /// Whether each stimulus shares a chosen one's canonical text or is its near-duplicate, and is not chosen.
  pub(super) near: Vec<bool>,
}

impl Marks {
  /// The marks of `chosen` over `table`'s stimuli; empty when none is chosen.
  pub(super) fn new(chosen: &[u32], table: &UnitTable) -> Self {
    if chosen.is_empty() {
      return Self {
        chosen: Vec::new(),
        near: Vec::new(),
      };
    }

    let classes = table.classes();
    let (mut flags, mut chosen_class) = (vec![false; table.stimuli], vec![false; table.stimuli]);

    for &s in chosen {
      flags[s as usize] = true;
      chosen_class[classes[s as usize] as usize] = true;
    }

    let mut near: Vec<bool> = (0..table.stimuli)
      .into_par_iter()
      .map(|s| !flags[s] && chosen_class[classes[s] as usize])
      .collect();

    for &s in chosen {
      for &n in table.neighbours(s) {
        near[n as usize] |= !flags[n as usize];
      }
    }

    Self { chosen: flags, near }
  }

  /// Whether stimulus `s` is chosen; false for [`NONE`].
  fn chosen(&self, s: u32) -> bool {
    self.chosen.get(s as usize).copied().unwrap_or(false)
  }

  /// Whether stimulus `s` is a near-duplicate of a chosen one; false for [`NONE`].
  fn near(&self, s: u32) -> bool {
    self.near.get(s as usize).copied().unwrap_or(false)
  }
}

impl Plan {
  /// Whether subject `s` is held out.
  pub(super) fn holds_out(&self, s: u32) -> bool {
    self.group.binary_search(&s).is_ok()
  }

  /// The name of what the fold holds out: the subject, or the group's subjects joined by [`GROUP_JOIN`].
  pub(super) fn name(&self, names: &Names) -> String {
    let subjects: Vec<&str> = self
      .group
      .iter()
      .map(|&s| names.subjects[s as usize].as_str())
      .collect();

    subjects.join(GROUP_JOIN)
  }

  /// The held-out group's subject names under [`Protocol::HoldOutGroups`]; empty for the other protocols.
  fn group_names(&self, protocol: Protocol, names: &Names) -> Vec<String> {
    if matches!(protocol, Protocol::HoldOutGroups { .. }) {
      self.group.iter().map(|&s| names.subjects[s as usize].clone()).collect()
    } else {
      Vec::new()
    }
  }
}

/// The role in the fold `plan` describes of the qualifying unit whose columns are `columns`, or why it has none.
pub(super) fn role(
  columns: &[u32; unit_column::WIDTH],
  plan: &Plan,
  marks: &Marks,
  protocol: Protocol,
) -> Result<Role, Exclusion> {
  let (subject, stimulus) = (columns[unit_column::SUBJECT], columns[unit_column::STIMULUS]);

  if plan.holds_out(subject) {
    return match protocol {
      Protocol::LosoStimulus { .. } if !marks.chosen(stimulus) => Err(Exclusion::HeldOutOtherStimulus),
      Protocol::Enrollment { .. } if marks.chosen(stimulus) => Ok(Role::Calibration),
      Protocol::Enrollment { .. } if marks.near(stimulus) => Err(Exclusion::NearCalibration),
      _ => Ok(Role::Test),
    };
  }

  if plan.task != NONE && plan.task != columns[unit_column::TASK] {
    return Err(Exclusion::OtherTask);
  }

  if matches!(protocol, Protocol::LosoStimulus { .. }) {
    if marks.chosen(stimulus) {
      return Err(Exclusion::HeldOutStimulus);
    }

    if marks.near(stimulus) {
      return Err(Exclusion::NearHeldOut);
    }
  }

  Ok(if plan.validation.contains(&subject) {
    Role::Validation
  } else {
    Role::Train
  })
}

/// The fold `plan` describes: its [`Fold`], or a [`Skipped`] when a role it needs is empty.
///
/// It runs on one core, since folds run in parallel, and reads only the qualifying units and flags per subject and
/// stimulus.
///
/// # Arguments
///
/// * `qualifying` - the units the protocol can place, and the other units' exclusions.
///
/// # Errors
///
/// [`ViewError::Request`] naming a broken promise; [`role`] keeps them, so this guards it against a change.
pub(super) fn fold(
  plan: &Plan,
  split: &Split,
  table: &UnitTable,
  qualifying: &(Vec<u32>, [u64; Exclusion::ALL.len()]),
) -> Result<Result<Fold, Skipped>, ViewError> {
  let (columns, names, classes) = (table.columns(), &table.names, table.classes());
  let marks = Marks::new(&plan.chosen, table);
  let transfer = split.protocol == Protocol::TransferTask;

  // What the pass over the units fills: counts per role and reason, and each subject's and stimulus's roles as bits.
  let mut units = [0_u64; 4];
  let mut excluded = qualifying.1;
  let mut subject_roles = vec![0_u8; names.subjects.len()];
  let mut stimulus_roles = vec![0_u8; table.stimuli];
  let mut near_left = vec![false; if plan.chosen.is_empty() { 0 } else { table.stimuli }];
  let mut test_by_task = vec![vec![false; table.stimuli]; if transfer { names.tasks.len() } else { 0 }];

  for &u in &qualifying.0 {
    let c = &columns[u as usize];
    let (subject, stimulus) = (c[unit_column::SUBJECT] as usize, c[unit_column::STIMULUS]);

    match role(c, plan, &marks, split.protocol) {
      Ok(role) => {
        units[role.index()] += 1;
        subject_roles[subject] |= role.bit();

        if stimulus != NONE {
          stimulus_roles[stimulus as usize] |= role.bit();

          if transfer && role == Role::Test {
            test_by_task[c[unit_column::TASK] as usize][stimulus as usize] = true;
          }
        }
      }
      Err(reason) => {
        excluded[reason as usize] += 1;

        if reason.near() {
          near_left[stimulus as usize] = true;
        }
      }
    }
  }

  let name = |s: u32| names.subjects[s as usize].clone();
  let task = (plan.task != NONE).then(|| names.tasks[plan.task as usize].clone());

  if let Some(reason) = unusable(split.protocol, plan, &units, &subject_roles, names) {
    return Ok(Err(Skipped {
      held_out: plan.name(names),
      task,
      reason,
    }));
  }

  let (train, validation, test, calibration) = (
    Role::Train.bit(),
    Role::Validation.bit(),
    Role::Test.bit(),
    Role::Calibration.bit(),
  );

  let crossed = subject_roles.iter().enumerate().any(|(s, &roles)| {
    let held_out = u32::try_from(s).is_ok_and(|s| plan.holds_out(s));

    (roles & (train | validation | test)).count_ones() > 1
      || (held_out && roles & (train | validation) != 0)
      || (!held_out && roles & (test | calibration) != 0)
  });

  let leaked = matches!(split.protocol, Protocol::LosoStimulus { .. })
    && stimulus_roles
      .par_iter()
      .any(|&r| r & test != 0 && r & (train | validation) != 0);

  let mixed = stimulus_roles.iter().any(|&r| r & test != 0 && r & calibration != 0);

  let near = match split.protocol {
    Protocol::LosoStimulus { .. } => near_across(table, &stimulus_roles, test, train | validation),
    Protocol::Enrollment { .. } => near_across(table, &stimulus_roles, calibration, test),
    Protocol::Loso | Protocol::TransferTask | Protocol::HoldOutGroups { .. } => false,
  };

  if crossed || leaked || mixed || near {
    return Err(ViewError::Request(format!(
      "fold of {} breaks its protocol: subjects crossed {crossed}, test stimuli seen in training {leaked}, calibration \
       and test share stimuli {mixed}, a near-duplicate or an equal text across the divide {near}",
      plan.name(names)
    )));
  }

  let overlap = if transfer {
    overlaps(&test_by_task, &stimulus_roles, classes, table, plan.task)
  } else {
    BTreeMap::new()
  };

  Ok(Ok(Fold {
    held_out: plan.name(names),
    group: plan.group_names(split.protocol, names),
    task,
    validation: plan.validation.iter().map(|&s| name(s)).collect(),
    train: (0..names.subjects.len())
      .filter(|&s| subject_roles[s] & train != 0)
      .map(|s| names.subjects[s].clone())
      .collect(),
    units,
    stimuli: Role::ALL.map(|role| stimulus_roles.iter().filter(|&&r| r & role.bit() != 0).count() as u64),
    excluded: Exclusion::ALL
      .iter()
      .zip(excluded)
      .filter(|&(_, n)| n > 0)
      .map(|(reason, n)| (reason.name().to_owned(), n))
      .collect(),
    near_duplicates: near_left.iter().filter(|&&n| n).count() as u64,
    overlap,
  }))
}

/// Whether a stimulus in a `side` role shares its canonical text with, or is a near-duplicate of, a stimulus in an
/// `other` role; on all cores.
///
/// # Arguments
///
/// * `stimulus_roles` - per stimulus, its roles' bits.
/// * `side`, `other` - role bits that must stay apart.
fn near_across(table: &UnitTable, stimulus_roles: &[u8], side: u8, other: u8) -> bool {
  let classes = table.classes();
  let mut class_roles = vec![0_u8; stimulus_roles.len()];

  for (s, &roles) in stimulus_roles.iter().enumerate() {
    class_roles[classes[s] as usize] |= roles;
  }

  (0..stimulus_roles.len()).into_par_iter().any(|s| {
    stimulus_roles[s] & side != 0
      && (class_roles[classes[s] as usize] & other != 0
        || table
          .neighbours(u32::try_from(s).unwrap_or(NONE))
          .iter()
          .any(|&n| stimulus_roles[n as usize] & other != 0))
  })
}

/// Why a fold cannot be used: a role it needs holds no unit, or a validator validates nothing; `None` when it can.
///
/// # Arguments
///
/// * `units` - its units per role.
/// * `subject_roles` - per subject, its roles' bits.
pub(super) fn unusable(
  protocol: Protocol,
  plan: &Plan,
  units: &[u64; 4],
  subject_roles: &[u8],
  names: &Names,
) -> Option<String> {
  let needed: &[Role] = if matches!(protocol, Protocol::Enrollment { .. }) {
    &Role::ALL
  } else {
    &[Role::Train, Role::Validation, Role::Test]
  };

  let empty: Vec<&str> = needed
    .iter()
    .filter(|role| units[role.index()] == 0)
    .map(|role| match role {
      Role::Train => "train",
      Role::Validation => "validate",
      Role::Test => "test",
      Role::Calibration => "calibrate",
    })
    .collect();

  if !empty.is_empty() {
    return Some(format!("no units to {}", empty.join(", ")));
  }

  let silent: Vec<&str> = plan
    .validation
    .iter()
    .filter(|&&s| subject_roles[s as usize] & Role::Validation.bit() == 0)
    .map(|&s| names.subjects[s as usize].as_str())
    .collect();

  (!silent.is_empty()).then(|| format!("validators without validation units: {}", silent.join(", ")))
}

/// Each evaluated task's [`Overlap`] with what trained and validated.
///
/// # Arguments
///
/// * `test_by_task` - per task, whether each stimulus is tested.
/// * `stimulus_roles` - per stimulus, its roles' bits.
/// * `classes` - each stimulus's canonical class.
/// * `table` - the units, for names and the near-duplicate graph.
/// * `training` - the training task's index.
fn overlaps(
  test_by_task: &[Vec<bool>],
  stimulus_roles: &[u8],
  classes: &[u32],
  table: &UnitTable,
  training: u32,
) -> BTreeMap<String, Overlap> {
  let seen_bits = Role::Train.bit() | Role::Validation.bit();
  let seen = |s: usize| stimulus_roles[s] & seen_bits != 0;
  let mut seen_class = vec![false; classes.len()];

  for s in (0..stimulus_roles.len()).filter(|&s| seen(s)) {
    seen_class[classes[s] as usize] = true;
  }

  test_by_task
    .iter()
    .enumerate()
    .filter(|(_, tested)| tested.contains(&true))
    .map(|(task, tested)| {
      let tested: Vec<usize> = (0..tested.len()).filter(|&s| tested[s]).collect();
      let exact = tested.iter().filter(|&&s| seen(s)).count() as u64;

      let mut equal: Vec<u32> = tested
        .iter()
        .map(|&s| classes[s])
        .filter(|&c| seen_class[c as usize])
        .collect();

      equal.sort_unstable();
      equal.dedup();

      let near = tested
        .iter()
        .filter(|&&s| !seen_class[classes[s] as usize])
        .filter(|&&s| {
          table
            .neighbours(u32::try_from(s).unwrap_or(NONE))
            .iter()
            .any(|&n| seen(n as usize))
        })
        .count() as u64;

      let normalized = equal.len() as u64;
      let novel = training as usize != task && exact == 0 && normalized == 0 && near == 0;

      (
        table.names.tasks[task].clone(),
        Overlap {
          exact,
          normalized,
          near,
          novel,
        },
      )
    })
    .collect()
}
