//! `the lens RUN`: read out a finished run's space. It computes, or finds, two store artifacts: the space in three
//! dimensions (`lens.projection`) and the report of the five properties, the probes and the semantic structure
//! (`lens.report`), both on one role of the run's rows (the test rows unless asked).
//!
//! The rows and their labels come from the store (`train.embeddings`, `lens.labels`); only a run embedded before it
//! labelled its rows is embedded again, on the device `--device` names. A rerun finds both artifacts and computes
//! nothing; an interrupted one keeps what it finished.
//!
//!
//! `the lens compare A B` computes, or finds, a third: linear CKA between two runs' full embeddings on the readings
//! both hold (`lens.compare`), with its chance level from shuffled rows. Runs whose rows index different readings are
//! refused.
//!
//! ```sh
//! the lens 3f2a9c1e                  # PCA and the report on the test rows
//! the lens 3f2a9c1e --print          # and a terse table of the cards and probes
//! the lens keep.best --method umap   # a UMAP picture instead of the PCA
//! the lens compare 3f2a9c1e 77b0d4aa # CKA of two runs' test rows
//! ```

use std::collections::BTreeSet;
use std::process::ExitCode;

use color_eyre::eyre::{Result, eyre};
use serde::Serialize;
use the::compute::{DeviceSpec, NUMERICS_EPOCH};
use the::ir::StreamKind;
use the::lens::compare::{Comparison, compare, compare_recipe};
use the::lens::labels::{find_labels, labels_recipe};
use the::lens::pins::{compare_pin, pin_outputs};
use the::lens::probes::FloorFeatures;
use the::lens::projection::{Method, project};
use the::lens::properties::{ArmRun, Decodability};
use the::lens::report::{Report, RunFacts, report, report_recipe};
use the::lens::rsa::TargetVectors;
use the::lens::space::Space;
use the::runs::list::RunSummary;
use the::runs::live::State;
use the::store::{Cancel, Closed, Key, Store};

use crate::Cli;
use crate::closed::{closed, device};
use crate::host::open_store;
use crate::output::{emit, unfinished};
use crate::report::Hint as _;
use crate::train::compute_beside;

/// The rows a lens reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Closed)]
#[closed(rename_all = "lowercase", kind = "role")]
pub enum LensRole {
  /// The rows that were scored: the only rows the property cards read.
  Test,
  /// The rows that selected the model (fit data).
  Validation,
  /// The rows the model trained on (fit data).
  Train,
  /// The rows that calibrated the readers (fit data).
  Calibration,
  /// Every row (fit data among them).
  All,
}

impl LensRole {
  /// The role name the labels use, `None` for every row.
  const fn name_in_labels(self) -> Option<&'static str> {
    match self {
      Self::Test => Some("test"),
      Self::Validation => Some("validation"),
      Self::Train => Some("train"),
      Self::Calibration => Some("calibration"),
      Self::All => None,
    }
  }
}

/// `the lens RUN [--role test|validation|train|calibration|all] [--method pca|umap] [--device D] [--print]`, or
/// `the lens compare A B [--role ...]`.
#[derive(Debug, clap::Args)]
#[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
pub struct Args {
  /// Compare two runs' spaces instead.
  #[command(subcommand)]
  command: Option<LensCommand>,
  /// The run: a key, a unique prefix, a name, `PLAN#index` or a `keep.<name>` pin. It must be finished.
  #[arg(required = true)]
  run: Option<String>,
  /// Which rows to read out; the property cards are tested on test rows only.
  #[arg(long, value_parser = closed::<LensRole>(), default_value_t = LensRole::Test)]
  role: LensRole,
  /// How to bring the rows to three dimensions.
  #[arg(long, value_parser = closed::<Method>(), default_value_t = Method::Pca)]
  method: Method,
  /// The device that embeds, when the run's rows were never labelled [default: `THE_DEVICE`, else the first].
  #[arg(long, value_parser = device::<DeviceSpec>())]
  device: Option<DeviceSpec>,
  /// Print a terse table of the cards and probes.
  #[arg(long)]
  print: bool,
}

/// What `the lens` does besides reading out one run.
#[derive(Debug, clap::Subcommand)]
enum LensCommand {
  /// Linear CKA between two runs' full embeddings on the readings both hold, with its chance level.
  #[command(after_long_help = examples!(
    "the lens compare 3f2a9c1e 77b0d4aa",
    "the lens compare 3f2a9c1e 77b0d4aa --role validation"
  ))]
  Compare(CompareArgs),
}

/// `the lens compare A B [--role test|validation|train|calibration|all] [--device D]`.
#[derive(Debug, clap::Args)]
struct CompareArgs {
  /// Run a, named as `the lens RUN` names a run.
  a: String,
  /// Run b.
  b: String,
  /// Which rows to compare.
  #[arg(long, value_parser = closed::<LensRole>(), default_value_t = LensRole::Test)]
  role: LensRole,
  /// The device that embeds, when a run's rows were never labelled [default: `THE_DEVICE`, else the first].
  #[arg(long, value_parser = device::<DeviceSpec>())]
  device: Option<DeviceSpec>,
}

/// What `lens compare --json` prints.
#[derive(Debug, Serialize)]
struct PrintedComparison<'a> {
  /// Run a's key.
  a: Key,
  /// Run b's key.
  b: Key,
  /// The `lens.compare` artifact.
  comparison: Key,
  /// The comparison.
  content: &'a Comparison,
}

/// What `lens --json` prints.
#[derive(Debug, Serialize)]
struct Printed<'a> {
  /// The run's key.
  run: Key,
  /// The `lens.projection` artifact.
  projection: Key,
  /// The `lens.report` artifact.
  report: Key,
  /// The report.
  content: &'a Report,
}

/// Reads out the run `args.run` names.
///
/// # Errors
///
/// A run that is unknown or not finished, a device that cannot be opened when the rows must be embedded, and the
/// errors of the store and the read-outs.
pub fn run(cli: &Cli, args: &Args, cancel: &Cancel) -> Result<ExitCode> {
  if let Some(LensCommand::Compare(compared)) = &args.command {
    return run_compare(cli, compared, cancel);
  }

  let store = open_store(cli)?;
  let named = args
    .run
    .as_deref()
    .ok_or_else(|| eyre!("name a run, or `compare A B`"))?;
  let key = the::runs::list::resolve(&store, named)?;
  let space = space(&store, key, args.device, cancel)?;
  let role = args.role.name_in_labels();
  let facts = facts(&store, key, &space)?;

  let (projection, _) = project(&store, &space, args.method, role, cancel)?;
  let (found, _) = report(&store, &space, role, &facts, cancel)?;
  let projection_key = the::lens::projection::projection_recipe(
    space.embeddings,
    space.labels_key,
    args.method,
    role,
    &projection.head.params,
  )?
  .key();
  let report_key = report_recipe(space.embeddings, space.labels_key, role, &facts)?.key();

  // Pins let a reader find both without their recipes and keep them from `gc`.
  pin_outputs(&store, &key, role, args.method, &projection_key, &report_key)?;

  if cli.json {
    emit(&Printed {
      run: key,
      projection: projection_key,
      report: report_key,
      content: &found,
    })?;

    return Ok(ExitCode::SUCCESS);
  }

  anstream::println!(
    "lens of run {} on {} rows of role {}: projection {projection_key} ({}), report {report_key}",
    the::runs::pins::id(&key),
    projection.rows.len(),
    role.unwrap_or("all"),
    args.method,
  );

  if args.print {
    print(&found);
  }

  Ok(ExitCode::SUCCESS)
}

/// Compares the two runs `args` names: CKA of their full embeddings on the readings both hold.
///
/// # Errors
///
/// Runs that are unknown or not finished, runs whose rows index different readings, and the errors of the store.
fn run_compare(cli: &Cli, args: &CompareArgs, cancel: &Cancel) -> Result<ExitCode> {
  let store = open_store(cli)?;
  let a = the::runs::list::resolve(&store, &args.a)?;
  let b = the::runs::list::resolve(&store, &args.b)?;

  if a == b {
    return Err(eyre!("a run compared with itself says nothing: name two runs"));
  }

  let role = args.role.name_in_labels();
  let a_space = space(&store, a, args.device, cancel)?;
  let b_space = space(&store, b, args.device, cancel)?;
  let (found, _) = compare(&store, &a_space, &b_space, role, cancel)?;
  let key = compare_recipe(
    [a_space.embeddings, a_space.labels_key],
    [b_space.embeddings, b_space.labels_key],
    role,
  )?
  .key();

  // The pin lets the dashboard find the comparison without its recipe, and keeps it from `gc`.
  store.pin(&compare_pin(&a, &b, role), &key)?;

  if cli.json {
    emit(&PrintedComparison {
      a,
      b,
      comparison: key,
      content: &found,
    })?;

    return Ok(ExitCode::SUCCESS);
  }

  let number = |value: Option<f64>| value.map_or_else(|| "-".to_owned(), |value| format!("{value:.4}"));

  anstream::println!(
    "CKA of runs {} and {} on {} shared rows of role {}: {}  chance {}  p {}  ({key})",
    the::runs::pins::id(&a),
    the::runs::pins::id(&b),
    found.rows,
    role.unwrap_or("all"),
    number(found.value),
    number(found.chance),
    number(found.p_permutation),
  );

  Ok(ExitCode::SUCCESS)
}

/// The run's rows and labels from the store; a run whose rows were never labelled is embedded (and labelled) first.
///
/// # Errors
///
/// A run that is not finished, a device that cannot be opened, and the store's and the run's errors.
fn space(store: &Store, key: Key, requested: Option<DeviceSpec>, cancel: &Cancel) -> Result<Space> {
  let found = the::runs::artifacts::find_embeddings(store, &key, Some(NUMERICS_EPOCH))?;
  let labelled = match &found {
    Some(artifact) => find_labels(store, artifact.key())?,
    None => None,
  };

  if labelled.is_none() {
    let (compute, run) = compute_beside(store, Ok(requested), || {
      the::train::find_finished(store, &key)?
        .ok_or_else(|| eyre!("run {key} is not finished: its record is not in the store, so it has no rows to read"))
        .hint(unfinished(&key))
    })?;

    the::train::embed_with_readings(store, &run, &the::view::Role::ALL, &compute, cancel)?;
  }

  let artifact = the::runs::artifacts::find_embeddings(store, &key, Some(NUMERICS_EPOCH))?
    .ok_or_else(|| eyre!("run {key} has no stored embeddings after embedding"))?;
  let labels_key = labels_recipe(artifact.key())?.key();
  let labels = find_labels(store, artifact.key())?.ok_or_else(|| eyre!("run {key} has no stored labels"))?;
  let stored = the::runs::artifacts::read_embeddings(&artifact)?;

  Ok(Space::new(labels_key, labels, stored.vectors, stored.dim)?)
}

/// What the report reads beside the rows: the run's protocol, montages, brain-free floor features, held-out report,
/// sibling arms and targets.
///
/// # Errors
///
/// The store's errors, and a held-out report that does not read.
fn facts(store: &Store, key: Key, space: &Space) -> Result<RunFacts> {
  let summary = the::runs::list::summary(store, &key)?;
  let protocol = summary
    .as_ref()
    .map_or_else(|| "unknown".to_owned(), |summary| protocol_of(summary).to_owned());

  let mut facts = RunFacts {
    protocol,
    montages: montages(store, &space.labels.head.dataset)?,
    floor: FloorFeatures::of(store, &space.labels)?,
    ..RunFacts::default()
  };

  if let Some(summary) = &summary {
    if let Some(report) = summary.report
      && let Some(artifact) = store.get(&report)?
    {
      let held_out = the::verdict::artifacts::report::read_report(&artifact)?;

      facts.decodability = Decodability::from_cards(held_out.cards.iter().map(|(label, (_, card))| (label, card)));
      facts.scorecards = Some(report);
    }

    let mut arms: Vec<ArmRun> = the::runs::list::list(store)?
      .iter()
      .filter(|other| counts_against(summary, other))
      .map(|other| ArmRun {
        arm: other.arm.clone(),
        run: other.id.to_string(),
      })
      .collect();
    arms.sort();
    facts.arms = arms;
  }

  facts.targets = targets(store, key)?;

  Ok(facts)
}

/// A run's protocol, as the fourth part of its name says; `unknown` when its name does not say.
fn protocol_of(summary: &RunSummary) -> &str {
  summary.name.split('/').nth(3).unwrap_or("unknown")
}

/// What decides whether one run counts against another's result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Side<'a> {
  /// The experiment.
  experiment: &'a str,
  /// The dataset.
  dataset: &'a str,
  /// The protocol.
  protocol: &'a str,
  /// The held-out set.
  held_out: &'a str,
  /// Whether it finished and has a held-out report.
  reported: bool,
}

impl<'a> Side<'a> {
  /// The side of `summary`.
  fn of(summary: &'a RunSummary) -> Self {
    Self {
      experiment: &summary.experiment,
      dataset: &summary.dataset,
      protocol: protocol_of(summary),
      held_out: &summary.held_out,
      reported: summary.state == State::Finished && summary.report.is_some(),
    }
  }

  /// Whether `other` counts against this result: a finished, reported run of the same experiment and dataset, under
  /// the same protocol and held-out set.
  fn counts(&self, other: &Self) -> bool {
    other.reported
      && other.experiment == self.experiment
      && other.dataset == self.dataset
      && other.protocol == self.protocol
      && other.held_out == self.held_out
  }
}

/// Whether `other`'s run counts against `this` run's result as a control.
fn counts_against(this: &RunSummary, other: &RunSummary) -> bool {
  Side::of(this).counts(&Side::of(other))
}

/// The montage names of the neural streams of every recording of `datasets`, as their pinned indexes name them.
///
/// # Errors
///
/// The store's and the IR's errors.
fn montages(store: &Store, datasets: &[String]) -> Result<Vec<String>> {
  let mut names = BTreeSet::new();

  for dataset in datasets {
    let Some((_, index)) = the::ingest::pinned_index(store, dataset)? else {
      continue;
    };

    for entry in &index.recordings {
      let meta = crate::ir::recording_meta(store, entry)?;

      for stream in meta.streams.iter().filter(|stream| stream.kind == StreamKind::Neural) {
        names.insert(stream.montage.name.clone());
      }
    }
  }

  Ok(names.into_iter().collect())
}

/// The text targets the run trained toward, when its record names them among its inputs.
///
/// # Errors
///
/// The store's errors, and target files that do not read.
fn targets(store: &Store, key: Key) -> Result<Option<(Key, TargetVectors)>> {
  let Some(record) = store.get(&key)? else {
    return Ok(None);
  };

  for input in &record.manifest.recipe.inputs {
    let Some(artifact) = store.get(input)? else {
      continue;
    };

    if artifact.manifest.recipe.kind != "text.targets" {
      continue;
    }

    let found = the::verdict::artifacts::text::read_text_vectors(&artifact)?;
    let dim = found.vectors.dim();
    let mut order: Vec<usize> = (0..found.ids.len()).collect();
    order.sort_by_key(|&at| found.ids[at]);

    #[expect(clippy::cast_possible_truncation, reason = "text vectors are stored in f32")]
    let vectors = order
      .iter()
      .flat_map(|&at| found.vectors.row(at).iter().map(|&value| value as f32))
      .collect();

    return Ok(Some((
      *input,
      TargetVectors {
        ids: order.iter().map(|&at| found.ids[at]).collect(),
        dim,
        vectors,
      },
    )));
  }

  Ok(None)
}

/// Prints the cards and probes of `found`, one line each.
fn print(found: &Report) {
  let number = |value: Option<f64>| value.map_or_else(|| "-".to_owned(), |value| format!("{value:.4}"));

  anstream::println!(
    "role {}, protocol {}",
    found.role.as_deref().unwrap_or("all"),
    found.protocol
  );

  for card in &found.properties {
    anstream::println!(
      "  {:<32} {:<10} {:>8}  chance {:>8}  {}",
      card.name,
      card.status,
      number(card.value),
      number(card.chance),
      card.note
    );
  }

  for probe in &found.probes {
    anstream::println!(
      "  probe {:<26} {:>8}  chance {:>8}  p {:>6}  floor {:>8}  {} rows",
      probe.target,
      number(probe.value),
      number(probe.chance),
      number(probe.p_permutation),
      number(probe.floor_value),
      probe.rows
    );
  }

  if let Some(semantic) = &found.semantic {
    anstream::println!(
      "  semantic structure (RSA)          {:>8.4}  p {:.3}  over {} stimuli ({})",
      semantic.value,
      semantic.p_permutation,
      semantic.stimuli,
      semantic.caption
    );
  }

  anstream::println!("  controls run: {}", found.falsifiability.run.join(", "));
  anstream::println!("  controls not run: {}", found.falsifiability.not_run.join(", "));
}

#[cfg(test)]
mod tests {
  use super::Side;

  /// A finished, reported run of experiment `e` on `zz` under `loso` holding out `S1`.
  fn side(reported: bool, protocol: &'static str, held_out: &'static str) -> Side<'static> {
    Side {
      experiment: "e",
      dataset: "zz",
      protocol,
      held_out,
      reported,
    }
  }

  #[test]
  fn a_control_counts_only_when_finished_and_reported_under_the_same_protocol_and_held_out_set() {
    let this = side(true, "loso", "S1");

    assert!(this.counts(&side(true, "loso", "S1")));
    assert!(
      !this.counts(&side(false, "loso", "S1")),
      "a run still going or never reported"
    );
    assert!(!this.counts(&side(true, "hold_out_groups", "S1")), "another protocol");
    assert!(!this.counts(&side(true, "loso", "S2")), "another held-out set");
    assert!(
      !this.counts(&Side {
        experiment: "other",
        ..side(true, "loso", "S1")
      }),
      "another experiment"
    );
  }
}
