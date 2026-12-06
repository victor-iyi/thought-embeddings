//! `the weights import --check`: an imported model's embeddings of a fold, compared unit by unit with a reference.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};

use color_eyre::eyre::{Result, WrapErr as _, ensure};
use serde::Serialize;
use the::compute::Compute;
use the::nn::model::Model;
use the::store::{Cancel, Closed, Store};
use the::train::contrastive::{ModelEmbedded, embed_with};
use the::train::{Catalog, Recipe, RunSpec};
use the::verdict::NpzReadings;
use the::view::Role;

/// How far an imported model's embeddings may sit from the reference's, per value (absolute), when the two were
/// embedded on different devices or backends, whose kernels may sum in another order. On one device a round trip
/// reproduces every value exactly.
pub(super) const TOLERANCE: f64 = 1e-4;

/// The task a reference without a task column carries, which says nothing about the readings' tasks.
const NO_TASK: &str = "all";

/// Where the tasks a check's fold is split over came from.
///
/// # Examples
///
/// `--tasks NR,SR` gives [`TasksFrom::Flag`]; a reference with a task column and no flag gives
/// [`TasksFrom::Reference`]; one with neither gives [`TasksFrom::Dataset`]: every task the dataset has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Closed)]
#[serde(rename_all = "lowercase")]
pub(super) enum TasksFrom {
  /// `--tasks` named them.
  Flag,
  /// The tasks the reference's rows carry.
  Reference,
  /// Every task of the dataset: no flag, and a reference with no task column.
  #[default]
  Dataset,
}

/// The fold the reference was made on, and what to embed of it.
#[derive(Debug)]
pub(super) struct Fold<'a> {
  /// The dataset's id.
  pub dataset: &'a str,
  /// The held-out subject of the fold.
  pub held_out: &'a str,
  /// The catalogue protocol that splits the fold [default: the only one].
  pub protocol: Option<&'a str>,
  /// The run seed the embeddings are keyed with; the fold's split comes from the protocol's split seed.
  pub seed: u64,
  /// The roles of the fold whose units are compared.
  pub roles: &'a [Role],
  /// The tasks the fold is split over [default: the reference's own, else every task of the dataset].
  pub tasks: Option<&'a [String]>,
}

/// A unit whose embedding left the tolerance.
#[derive(Debug, Serialize)]
pub(super) struct Differs {
  /// The unit's row in the dataset.
  unit: u32,
  /// The unit's subject.
  subject: String,
  /// The unit's task.
  task: String,
  /// The unit's stimulus content id.
  content_id: u64,
  /// The largest absolute difference over the unit's values.
  largest: f64,
}

/// What `--check` found, as it is printed and written with `--json`.
#[derive(Debug, Serialize)]
pub(super) struct Checked {
  /// The reference file.
  pub file: PathBuf,
  /// The fold's held-out subject.
  pub held_out: String,
  /// The tasks the fold was split over, sorted.
  pub tasks: Vec<String>,
  /// Where those tasks came from.
  pub tasks_from: TasksFrom,
  /// Units present on both sides, and compared.
  pub compared: usize,
  /// Units the model embedded that the reference lacks.
  pub missing_in_reference: usize,
  /// Units of the reference the model did not embed.
  pub missing_in_model: usize,
  /// The largest absolute difference over every value of every compared unit.
  pub largest: f64,
  /// The absolute difference a value may have.
  pub tolerance: f64,
  /// The units past the tolerance, worst first.
  pub differing: Vec<Differs>,
  /// Whether the model reproduces the reference.
  pub within_tolerance: bool,
}

/// Embeds the fold with `model` and compares every unit with the reference in `file`.
///
/// # Errors
///
/// The reference does not read, the fold cannot be made, the model cannot embed it, or the two have different widths.
pub(super) fn run(
  store: &Store,
  recipe: &Recipe,
  model: &Model,
  compute: &Compute,
  fold: &Fold<'_>,
  file: &Path,
  cancel: &Cancel,
) -> Result<Checked> {
  let reference = NpzReadings::open(file).wrap_err_with(|| format!("cannot read the reference {}", file.display()))?;

  ensure!(
    !reference.readings.is_empty(),
    "the reference {} holds no rows: there is nothing to check",
    file.display()
  );

  // A fold is split over its tasks and its transforms are fitted on their readings, so a fold over other tasks than
  // the run's shifts every embedding: the reference's own tasks make the run's fold unless `--tasks` names them.
  let (tasks, tasks_from) = match fold.tasks {
    Some(tasks) => (Some(tasks.to_vec()), TasksFrom::Flag),
    None => tasks_of(&reference.readings, fold.held_out)?,
  };

  let catalog = Catalog::find()?;
  let protocol = catalog
    .choose_protocol(fold.protocol)
    .wrap_err("the fold is split by one protocol of the catalogue: --protocol NAME chooses it")?;
  let spec = RunSpec::scratch(
    store,
    recipe.clone(),
    protocol,
    fold.dataset,
    tasks.as_deref(),
    fold.held_out,
    fold.seed,
  )?;

  let embedded = embed_with(store, model, &spec, fold.roles, compute, cancel)?;

  let mut checked = compare(&embedded, &reference)?;

  file.clone_into(&mut checked.file);
  fold.held_out.clone_into(&mut checked.held_out);
  checked.tasks = spec.tasks;
  checked.tasks_from = tasks_from;

  Ok(checked)
}

/// The tasks the reference's rows carry (the reader lists exactly those), or `None` for a reference with no task
/// column, which leaves every task of the dataset.
///
/// # Errors
///
/// The reference holds only the held-out subject's rows: its tasks are that subject's, which may be fewer than the
/// run's, so `--tasks` must name them.
///
/// # Examples
///
/// A reference `the embed` wrote for a run on one of a dataset's two tasks names that one, so the check splits the
/// fold over it alone, as the run did (`a_check_splits_the_fold_over_the_tasks_the_reference_names`).
fn tasks_of(readings: &the::verdict::Readings, held_out: &str) -> Result<(Option<Vec<String>>, TasksFrom)> {
  let names = readings.tasks();

  if names == [NO_TASK] {
    return Ok((None, TasksFrom::Dataset));
  }

  // A reference of the held-out subject alone (`the embed --role test`) carries only the tasks that subject read.
  ensure!(
    readings.columns().subjects.iter().any(|subject| subject != held_out),
    "the reference holds only {held_out}'s rows, so its tasks may be fewer than the run's: name them with --tasks"
  );

  Ok((Some(names.to_vec()), TasksFrom::Reference))
}

/// The units of `ours` set against the same units of `reference`.
///
/// A unit is its subject, task and stimulus; a unit that repeats takes the reference's repeats in order. A reference
/// with no task column matches on subject and stimulus alone.
///
/// # Errors
///
/// The two matrices have different widths.
fn compare(ours: &ModelEmbedded, reference: &NpzReadings) -> Result<Checked> {
  let width = ours.embeddings.dim;

  ensure!(
    reference.embeddings.dim() == width,
    "the reference's embeddings are {} wide, the model's are {width}",
    reference.embeddings.dim()
  );

  let theirs = &reference.readings;
  let task_free = theirs.tasks() == [NO_TASK];
  let key = |readings: &the::verdict::Readings, row: usize| {
    let task = if task_free {
      String::new()
    } else {
      readings.tasks()[readings.task(row) as usize].clone()
    };

    (readings.subject_name(row).to_owned(), task, readings.stimulus(row))
  };

  let mut waiting: HashMap<_, VecDeque<usize>> = HashMap::new();

  for row in 0..theirs.len() {
    waiting.entry(key(theirs, row)).or_default().push_back(row);
  }

  let values = reference.embeddings.as_slice();
  let ours_readings = &ours.readings.readings;
  let mut compared = 0;
  let mut missing_in_reference = 0;
  let mut largest = 0.0_f64;
  let mut differing = Vec::new();

  for (row, vector) in ours.embeddings.vectors.chunks_exact(width.max(1)).enumerate() {
    let unit_key = key(ours_readings, row);
    let Some(there) = waiting.get_mut(&unit_key).and_then(VecDeque::pop_front) else {
      missing_in_reference += 1;

      continue;
    };

    let other = &values[there * width..(there + 1) * width];
    let unit = vector
      .iter()
      .zip(other)
      .map(|(&ours, &theirs)| {
        let gap = (f64::from(ours) - theirs).abs();

        // A value that is not a number is as far off as can be.
        if gap.is_nan() { f64::INFINITY } else { gap }
      })
      .fold(0.0_f64, f64::max);

    compared += 1;
    largest = largest.max(unit);

    if unit > TOLERANCE {
      let (subject, _, content_id) = unit_key;

      differing.push(Differs {
        unit: ours.embeddings.units[row],
        subject,
        task: ours_readings.tasks()[ours_readings.task(row) as usize].clone(),
        content_id,
        largest: unit,
      });
    }
  }

  let missing_in_model = waiting.values().map(VecDeque::len).sum();

  differing.sort_by(|left, right| right.largest.total_cmp(&left.largest));

  // A reference unit the model never embedded cannot have been reproduced; units only the model has are reported.
  let within_tolerance = compared > 0 && differing.is_empty() && missing_in_model == 0;

  Ok(Checked {
    file: PathBuf::new(),
    held_out: String::new(),
    tasks: Vec::new(),
    tasks_from: TasksFrom::default(),
    compared,
    missing_in_reference,
    missing_in_model,
    largest,
    tolerance: TOLERANCE,
    differing,
    within_tolerance,
  })
}

/// How many differing units the table names; the rest are counted.
const NAMED: usize = 10;

/// Prints what `--check` found: the counts, the largest difference against the tolerance, and the worst units.
pub(super) fn print(checked: &Checked) {
  anstream::println!(
    "checked against {} on the fold holding out {} over tasks {} (from the {}): {} unit(s) compared, {} missing in the reference, \
     {} missing in the model; largest absolute difference {:e} (tolerance {:e}): {}",
    checked.file.display(),
    checked.held_out,
    checked.tasks.join(","),
    checked.tasks_from,
    checked.compared,
    checked.missing_in_reference,
    checked.missing_in_model,
    checked.largest,
    checked.tolerance,
    if checked.within_tolerance {
      "within tolerance"
    } else {
      "NOT within tolerance"
    }
  );

  for unit in checked.differing.iter().take(NAMED) {
    anstream::println!(
      "  differs: unit {} ({} {} content {}) by {:e}",
      unit.unit,
      unit.subject,
      unit.task,
      unit.content_id,
      unit.largest
    );
  }

  if checked.differing.len() > NAMED {
    anstream::println!("  and {} more", checked.differing.len() - NAMED);
  }
}
