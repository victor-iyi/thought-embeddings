//! A split's plans: what each subject holds, the folds a protocol asks for with their seeded choices, and the
//! split artifact written from them and its plans read back.

use std::collections::BTreeSet;
use std::path::Path;

use rayon::prelude::*;
use the_ir::IrError;
use the_store::{Cancel, FileEntry, NpyWriter};

use super::fold::{Marks, Plan, fold};
use super::groups::{group_plans, read_groups};
use super::seeded::{BUCKETS, Seeded, bucket, share};
use super::spec::{Protocol, Skipped, Split};
use super::unit_column::{self, NONE};
use super::units::UnitTable;
use super::{CHOSEN, CHOSEN_OFFSETS, FOLDS, GROUP_OFFSETS, GROUPS, PLANS, SKIPPED, VALIDATING, unit_row};
use crate::error::ViewError;
use crate::json::write_json;
use crate::table::{at, code, flat, open_flat, open_rows};

/// What each subject has among `qualifying`, gathered per recording on all cores.
#[derive(Debug)]
pub(super) struct Holdings {
  /// Whether each subject has units of each task, subject-major (`subjects x tasks`).
  has_task: Vec<bool>,
  /// Each subject's distinct stimuli, sorted.
  stimuli: Vec<Vec<u32>>,
  /// Offsets into `holders` per stimulus (`stimuli + 1`).
  held_by: Vec<usize>,
  /// The subjects holding each stimulus, sorted, as runs `held_by` delimits.
  holders: Vec<u32>,
}

impl Holdings {
  /// What each subject has among `qualifying`.
  ///
  /// # Arguments
  ///
  /// * `qualifying` - the units a protocol can place, in order.
  pub(super) fn of(table: &UnitTable, qualifying: &[u32]) -> Self {
    let (rows, columns, names) = (table.rows(), table.columns(), &table.names);
    let (subjects, tasks) = (names.subjects.len(), names.tasks.len());

    // Units are sorted by recording, and a recording has one subject and one task.
    let per_recording: Vec<(u32, u32, Vec<u32>)> = qualifying
      .par_chunk_by(|&a, &b| rows[a as usize][unit_row::RECORDING] == rows[b as usize][unit_row::RECORDING])
      .map(|chunk| {
        let first = &columns[chunk[0] as usize];

        let mut stimuli: Vec<u32> = chunk
          .iter()
          .map(|&u| columns[u as usize][unit_column::STIMULUS])
          .filter(|&s| s != NONE)
          .collect();

        stimuli.sort_unstable();
        stimuli.dedup();

        (first[unit_column::SUBJECT], first[unit_column::TASK], stimuli)
      })
      .collect();

    let mut has_task = vec![false; subjects * tasks];
    let mut stimuli: Vec<Vec<u32>> = vec![Vec::new(); subjects];

    for (subject, task, own) in per_recording {
      has_task[subject as usize * tasks + task as usize] = true;
      stimuli[subject as usize].extend(own);
    }

    stimuli.par_iter_mut().for_each(|own| {
      own.sort_unstable();
      own.dedup();
    });

    // (stimulus, subject) pairs sorted on all cores: the holders by stimulus, each run in subject order.
    let mut pairs: Vec<(u32, u32)> = stimuli
      .par_iter()
      .enumerate()
      .flat_map_iter(|(subject, own)| {
        let subject = u32::try_from(subject).unwrap_or(NONE);
        own.iter().map(move |&s| (s, subject))
      })
      .collect();

    pairs.par_sort_unstable();

    let held_by: Vec<usize> = (0..=table.stimuli)
      .into_par_iter()
      .map(|s| pairs.partition_point(|&(x, _)| (x as usize) < s))
      .collect();

    let holders = pairs.into_par_iter().map(|(_, subject)| subject).collect();

    Self {
      has_task,
      stimuli,
      held_by,
      holders,
    }
  }

  /// Whether subject `s` has qualifying units of `task`, or of any task for [`NONE`].
  ///
  /// # Arguments
  ///
  /// * `tasks` - how many tasks there are.
  fn has(&self, s: usize, task: u32, tasks: usize) -> bool {
    if task == NONE {
      self.has_task[s * tasks..(s + 1) * tasks].contains(&true)
    } else {
      self.has_task[s * tasks + task as usize]
    }
  }

  /// Per subject, whether it keeps a unit to train or validate on: a stimulus of its own that is neither chosen nor
  /// marked near a chosen one.
  ///
  /// Counted from the marked stimuli's holders, so it costs what is marked, not every subject's stimuli.
  pub(super) fn keeping(&self, marks: &Marks) -> Vec<bool> {
    let mut marked = vec![0_usize; self.stimuli.len()];

    let flagged = marks
      .chosen
      .iter()
      .zip(&marks.near)
      .enumerate()
      .filter(|(_, (c, n))| **c || **n);

    for (s, _) in flagged {
      for &subject in &self.holders[self.held_by[s]..self.held_by[s + 1]] {
        marked[subject as usize] += 1;
      }
    }

    self.stimuli.iter().zip(marked).map(|(own, n)| n < own.len()).collect()
  }
}

/// The folds `split` asks for, in subject order (and, for transfer, task order; for held-out groups, group order).
///
/// Each subject with qualifying units is held out in turn, or each group under [`Protocol::HoldOutGroups`]; the
/// validators and the held-out or calibration stimuli are seeded. A cell is skipped when fewer than three other
/// subjects keep units to validate and train, or when its subject has no qualifying unit.
///
/// # Arguments
///
/// * `qualifying` - the units the protocol can place, in order.
///
/// # Errors
///
/// [`ViewError::Request`] if fewer than four subjects have qualifying units (none, for held-out stimuli), or fewer than
/// the groups asked for.
pub(super) fn plans(
  split: &Split,
  table: &UnitTable,
  qualifying: &[u32],
) -> Result<Vec<Result<Plan, Skipped>>, ViewError> {
  let names = &table.names;
  let (subjects, tasks) = (names.subjects.len(), names.tasks.len());
  let holdings = Holdings::of(table, qualifying);

  let candidates: Vec<u32> = (0..subjects)
    .filter(|&s| holdings.has(s, NONE, tasks))
    .filter_map(|s| u32::try_from(s).ok())
    .collect();

  if let Protocol::HoldOutStimuli { percent } = split.protocol
    && !candidates.is_empty()
  {
    return Ok(vec![Ok(stimuli_plan(split.seed, percent, table, &holdings))]);
  }

  if candidates.len() < 4 {
    return Err(ViewError::Request(format!(
      "{} subjects have {} units with neural samples: a fold needs one held out, two validating and one training",
      candidates.len(),
      split.unit.name()
    )));
  }

  if let Protocol::HoldOutGroups { groups } = split.protocol {
    return group_plans(split.seed, groups, &candidates, table);
  }

  let cells: Vec<u32> = if split.protocol == Protocol::TransferTask {
    (0..tasks).filter_map(|t| u32::try_from(t).ok()).collect()
  } else {
    vec![NONE]
  };

  let absent = if split.protocol.by_stimulus() {
    format!("no {} units with neural samples and text", split.unit.name())
  } else {
    format!("no {} units with neural samples", split.unit.name())
  };

  let (candidates, holdings, cells, absent) = (&candidates, &holdings, &cells, &absent);

  Ok(
    (0..subjects)
      .into_par_iter()
      .flat_map_iter(|s| {
        let name = &names.subjects[s];
        let held_out = u32::try_from(s).unwrap_or(NONE);
        let present = holdings.has(s, NONE, tasks);
        let own = &holdings.stimuli[s];

        let chosen = match split.protocol {
          _ if !present => Vec::new(),
          Protocol::LosoStimulus { percent } => share(own, percent, split.seed, &format!("stimuli/{name}")),
          Protocol::Enrollment { percent } => share(own, percent, split.seed, &format!("calibration/{name}")),
          Protocol::Loso
          | Protocol::TransferTask
          | Protocol::HoldOutGroups { .. }
          | Protocol::HoldOutStimuli { .. } => Vec::new(),
        };

        // Under `LosoStimulus` a validator must keep a unit once the chosen stimuli and their twins are left out.
        let keeping = (present && matches!(split.protocol, Protocol::LosoStimulus { .. }))
          .then(|| holdings.keeping(&Marks::new(&chosen, table)));

        cells.iter().map(move |&task| {
          let task_name = (task != NONE).then(|| names.tasks[task as usize].clone());

          if !present {
            return Err(Skipped {
              held_out: name.clone(),
              task: task_name,
              reason: absent.clone(),
            });
          }

          // Validators did the training task; without one, every other subject with qualifying units.
          let others: Vec<u32> = candidates
            .iter()
            .copied()
            .filter(|&o| o != held_out && holdings.has(o as usize, task, tasks))
            .filter(|&o| keeping.as_ref().is_none_or(|keeps| keeps[o as usize]))
            .collect();

          if others.len() < 3 {
            return Err(Skipped {
              held_out: name.clone(),
              task: task_name,
              reason: format!(
                "{} other subjects keep units to validate and train: at least three are needed",
                others.len()
              ),
            });
          }

          let salt = task_name.map_or_else(|| format!("validation/{name}"), |t| format!("validation/{name}/{t}"));
          let picked = Seeded::new(split.seed, &salt).shuffled(others);

          Ok(Plan {
            held_out,
            group: vec![held_out],
            task,
            validation: [picked[0], picked[1]],
            chosen: chosen.clone(),
            validating: Vec::new(),
          })
        })
      })
      .collect(),
  )
}

/// The one fold of [`Protocol::HoldOutStimuli`]: every stimulus some qualifying unit holds, placed by the bucket its
/// content id hashes into under `seed` (see [`bucket`]); no subject is held out and none validates by name.
fn stimuli_plan(seed: u64, percent: u8, table: &UnitTable, holdings: &Holdings) -> Plan {
  let (ids, cut) = (table.stimuli_ids(), u64::from(percent) * BUCKETS / 100);

  // (stimulus, its bucket) for each held stimulus, in stimulus order: one hash per stimulus, on all cores.
  let placed: Vec<(u32, u64)> = (0..table.stimuli)
    .into_par_iter()
    .filter(|&s| holdings.held_by[s + 1] > holdings.held_by[s])
    .filter_map(|s| u32::try_from(s).ok().map(|row| (row, bucket(seed, ids[s]))))
    .collect();

  let pick = |range: std::ops::Range<u64>| -> Vec<u32> {
    placed
      .iter()
      .filter(|(_, b)| range.contains(b))
      .map(|&(s, _)| s)
      .collect()
  };

  Plan {
    held_out: NONE,
    group: Vec::new(),
    task: NONE,
    validation: [NONE; 2],
    chosen: pick(0..cut),
    validating: pick(cut..2 * cut),
  }
}

/// A subject or task index as a plans table stores it: -1 for [`NONE`].
fn coded(value: u32) -> i64 {
  if value == NONE { -1 } else { i64::from(value) }
}

/// Writes `split` over `table` into `dir`: each fold built and checked on all cores, then the plans, chosen stimuli,
/// folds and skipped folds.
///
/// # Arguments
///
/// * `cancel` - polled before each fold is built.
/// * `dir` - an empty directory (a store producer's staging directory).
///
/// # Errors
///
/// As [`plans`] and [`fold`]; [`ViewError::Request`] if no fold could be built; [`ViewError::Cancelled`] once
/// `cancel` fires; [`ViewError::Store`] or [`ViewError::Ir`] if a file cannot be written.
pub(super) fn write_split(
  table: &UnitTable,
  split: &Split,
  cancel: &Cancel,
  dir: &Path,
) -> Result<Vec<FileEntry>, ViewError> {
  cancel.check()?;

  let qualifying = table.qualifying(split.protocol);
  let cells = plans(split, table, &qualifying.0)?;

  let built = cells
    .into_par_iter()
    .map(|cell| {
      cancel.check()?;

      match cell {
        Ok(plan) => Ok(fold(&plan, split, table, &qualifying)?.map(|fold| (plan, fold))),
        Err(skipped) => Ok(Err(skipped)),
      }
    })
    .collect::<Result<Vec<_>, ViewError>>()?;

  let (mut plans, mut folds, mut skipped) = (Vec::new(), Vec::new(), Vec::new());

  for cell in built {
    match cell {
      Ok((plan, fold)) => {
        plans.push(plan);
        folds.push(fold);
      }
      Err(why) => skipped.push(why),
    }
  }

  if folds.is_empty() {
    let reasons: BTreeSet<&str> = skipped.iter().map(|s| s.reason.as_str()).collect();

    return Err(ViewError::Request(format!(
      "no fold could be built: {}",
      reasons.into_iter().collect::<Vec<_>>().join("; ")
    )));
  }

  let rows: Vec<[i64; 4]> = plans
    .iter()
    .map(|p| {
      [
        coded(p.held_out),
        coded(p.task),
        coded(p.validation[0]),
        coded(p.validation[1]),
      ]
    })
    .collect();

  let mut offsets = vec![0_i64];

  for plan in &plans {
    offsets.push(offsets[offsets.len() - 1] + code(plan.chosen.len()));
  }

  let chosen: Vec<u32> = plans.iter().flat_map(|p| p.chosen.iter().copied()).collect();

  let mut entries = vec![
    NpyWriter::write_rows(dir, PLANS, &rows)?,
    NpyWriter::write_vec(dir, CHOSEN_OFFSETS, &offsets)?,
    NpyWriter::write_vec(dir, CHOSEN, &chosen)?,
  ];

  // Only held-out groups write the groups, so the other protocols' artifacts keep their files and their keys.
  if matches!(split.protocol, Protocol::HoldOutGroups { .. }) {
    let mut ends = vec![0_i64];

    for plan in &plans {
      ends.push(ends[ends.len() - 1] + code(plan.group.len()));
    }

    let members: Vec<u32> = plans.iter().flat_map(|p| p.group.iter().copied()).collect();

    entries.push(NpyWriter::write_vec(dir, GROUP_OFFSETS, &ends)?);
    entries.push(NpyWriter::write_vec(dir, GROUPS, &members)?);
  }

  // Only held-out stimuli write validation stimuli, for the same reason; they have one fold.
  if matches!(split.protocol, Protocol::HoldOutStimuli { .. }) {
    let validating: Vec<u32> = plans.iter().flat_map(|p| p.validating.iter().copied()).collect();

    entries.push(NpyWriter::write_vec(dir, VALIDATING, &validating)?);
  }

  write_json(dir, FOLDS, &folds)?;
  write_json(dir, SKIPPED, &skipped)?;

  Ok(entries)
}

/// Fold plans read back from their tables, checked against the units' names and stimuli.
///
/// # Arguments
///
/// * `dir` - the split artifact's directory.
/// * `folds` - how many folds the split has.
/// * `protocol` - the split's protocol: held-out groups read their groups' table, held-out stimuli their validation
///   stimuli and plans without subjects.
///
/// # Errors
///
/// [`ViewError::Ir`] naming the broken invariant, [`ViewError::Store`] if a table has the wrong dtype.
pub(super) fn read_plans(
  dir: &Path,
  table: &UnitTable,
  folds: usize,
  protocol: Protocol,
) -> Result<Vec<Plan>, ViewError> {
  let invalid = |reason: &str| ViewError::Ir(IrError::invalid(dir, reason.to_owned()));

  let (plans, chosen_offsets, chosen_ids) = (
    open_rows::<i64, 4>(dir, PLANS)?,
    open_flat::<i64>(dir, CHOSEN_OFFSETS)?,
    open_flat::<u32>(dir, CHOSEN)?,
  );

  // Read where they are mapped: each plan copies only its own chosen stimuli.
  let (planned, offsets, chosen) = (plans.rows(), flat(&chosen_offsets), flat(&chosen_ids));

  let spans = planned.len() == folds
    && offsets.len() == folds + 1
    && offsets.first() == Some(&0)
    && offsets.last().is_some_and(|&end| at(end) == chosen.len())
    && offsets.windows(2).all(|pair| pair[0] <= pair[1]);

  if !spans || chosen.iter().any(|&s| s as usize >= table.stimuli) {
    return Err(invalid("plans, chosen stimuli and folds disagree"));
  }

  let (subjects, tasks) = (table.names.subjects.len(), table.names.tasks.len());
  let stimuli_only = matches!(protocol, Protocol::HoldOutStimuli { .. });

  // A plan of held-out stimuli names no subject: -1 stands for none there, and only there.
  let subject = |v: i64| match v {
    -1 if stimuli_only => Some(NONE),
    v => u32::try_from(v).ok().filter(|&s| (s as usize) < subjects),
  };

  let groups = if matches!(protocol, Protocol::HoldOutGroups { .. }) {
    read_groups(dir, folds, subjects)?
  } else {
    Vec::new()
  };

  let validating = if stimuli_only {
    let read = open_flat::<u32>(dir, VALIDATING)?;
    let read = flat(&read).to_vec();

    if folds != 1 || read.iter().any(|&s| s as usize >= table.stimuli) {
      return Err(invalid(
        "held-out stimuli have one fold, and validation stimuli that exist",
      ));
    }

    read
  } else {
    Vec::new()
  };

  planned
    .iter()
    .enumerate()
    .map(|(f, row)| {
      let task = match row[1] {
        -1 => Some(NONE),
        t => u32::try_from(t).ok().filter(|&t| (t as usize) < tasks),
      };

      match (subject(row[0]), task, subject(row[2]), subject(row[3])) {
        (Some(held_out), Some(task), Some(a), Some(b)) if stimuli_only == (held_out == NONE) => Ok(Plan {
          held_out,
          group: match groups.get(f) {
            Some(group) => group.clone(),
            None if stimuli_only => Vec::new(),
            None => vec![held_out],
          },
          task,
          validation: [a, b],
          chosen: chosen[at(offsets[f])..at(offsets[f + 1])].to_vec(),
          validating: validating.clone(),
        }),
        _ => Err(invalid("a plan names a subject or task that does not exist")),
      }
    })
    .collect()
}
