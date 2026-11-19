//! `the runs verify` and `the runs summary`: a run's lineage and held-out guard checked with no change to the store,
//! and Verdict's held-out leave-one-subject-out summary of a plan per arm and seed. A plan holds catalogue runs only,
//! so no scratch number enters a summary.

use std::process::ExitCode;

use color_eyre::eyre::{OptionExt as _, Result, ensure};
use serde::Serialize;
use serde_json::Value;
use the::runs::artifacts::read_json;
use the::runs::list::REPORT_JSON;
use the::store::{Cancel, Key, Store};
use the::verdict::PlanSummary;

use super::plan_key;
use crate::output::emit;

/// `the runs summary --plan PLAN [--label L]`.
#[derive(Debug, clap::Args)]
pub struct SummaryArgs {
  /// The plan.
  #[arg(long)]
  plan: String,
  /// The gallery, by the label its cards carry [default: the first gallery of the plan's first report].
  #[arg(long, visible_alias = "gallery", value_name = "L")]
  label: Option<String>,
}

/// `the runs verify (RUN | --plan PLAN)`.
#[derive(Debug, clap::Args)]
pub struct VerifyArgs {
  /// The run.
  #[arg(required_unless_present = "plan", conflicts_with = "plan")]
  run: Option<String>,
  /// Every run of this plan this store or its tier has started.
  #[arg(long)]
  plan: Option<String>,
}

/// One run's lineage as `verify` prints it.
#[derive(Debug, Serialize)]
struct Lineage {
  /// The run.
  run: Key,
  /// The links of its chain.
  links: usize,
  /// The attempts its segments name.
  attempts: Vec<u32>,
  /// The score events read.
  scores: usize,
  /// The record, when finished.
  record: Option<Key>,
  /// Every break, as one line each.
  breaks: Vec<String>,
  /// Local copies that lost to the tier's, by ordinal: not forks.
  losers: Vec<u64>,
  /// Whether nothing is broken.
  clean: bool,
}

/// What `summary --json` prints: the library's summary, and the cells it could not score as one list.
#[derive(Debug, Serialize)]
struct Summarised<'a> {
  /// The summary, with each group's `missing` cells as the library names them.
  #[serde(flatten)]
  summary: &'a PlanSummary,
  /// Every cell no card covers, across the groups.
  unscored: Vec<Unscored<'a>>,
}

/// One cell the summary could not score.
#[derive(Debug, Serialize)]
struct Unscored<'a> {
  /// The arm.
  arm: &'a str,
  /// The seed.
  seed: u64,
  /// The held-out subject.
  held_out: &'a str,
  /// Why there is no card.
  reason: &'a str,
}

/// Prints Verdict's per-arm and per-seed summary of a plan.
///
/// # Errors
///
/// An unknown plan, a plan with no report and no label given, and the summary's errors.
pub fn summary(store: &Store, args: &SummaryArgs, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let key = plan_key(store, &args.plan)?;
  let plan = the::train::Plan::read(store, &key)?;

  let label = match &args.label {
    Some(label) => label.clone(),
    None => first_label(store, &key)?,
  };
  let summary = the::train::summary(store, &plan, &label, cancel)?;

  if json {
    emit(&Summarised {
      summary: &summary,
      unscored: summary
        .unscored()
        .map(|(group, cell)| Unscored {
          arm: &group.arm,
          seed: group.seed,
          held_out: &cell.held_out,
          reason: &cell.reason,
        })
        .collect(),
    })?;

    return Ok(ExitCode::SUCCESS);
  }

  anstream::println!("plan {key}, gallery {}", summary.label);

  for group in &summary.groups {
    anstream::println!(
      "arm {} seed {}: {} fold(s) scored, {} missing",
      group.arm,
      group.seed,
      group.held_out.len(),
      group.missing.len()
    );

    if let Some(loso) = &group.summary {
      anstream::println!("{loso}");
    }
  }

  // The cells no card covers come after the table, each with the reason the library gives.
  let mut unscored = summary.unscored().peekable();

  if unscored.peek().is_some() {
    anstream::println!("not scored:");

    for (group, cell) in unscored {
      anstream::println!(
        "  arm {} seed {} held out {}: {}",
        group.arm,
        group.seed,
        cell.held_out,
        cell.reason
      );
    }
  }

  Ok(ExitCode::SUCCESS)
}

/// The first gallery label of the first report among the plan's runs.
///
/// # Errors
///
/// No run of the plan has a report here or on the tier, or one does not read.
fn first_label(store: &Store, plan: &Key) -> Result<String> {
  let report = the::runs::plan::cells(store, plan)?
    .into_iter()
    .find_map(|cell| cell.report)
    .ok_or_eyre("no run of the plan has a held-out report yet: name a gallery with --label")?;
  let artifact = store.get(&report)?.ok_or_eyre("the report is not in the store")?;
  let document: Value = read_json(&artifact, REPORT_JSON)?;

  document["cards"]
    .as_object()
    .and_then(|cards| cards.keys().next().cloned())
    .ok_or_eyre("the report scored no gallery: name one with --label")
}

/// Checks a run's lineage, or that of every started run of a plan; exits 1 when any is broken.
///
/// # Errors
///
/// An unknown run or plan, and the errors of reading a chain.
pub fn verify(store: &Store, args: &VerifyArgs, json: bool) -> Result<ExitCode> {
  let runs: Vec<String> = match (&args.run, &args.plan) {
    (Some(run), _) => vec![run.clone()],
    (None, Some(plan)) => {
      let key = plan_key(store, plan)?;
      let rows = the::runs::plan::read(store, &key)?.runs;

      // Only runs that started: a pending run has no chain to check.
      let started: Vec<String> = the::runs::list::plan(store, &rows)?
        .into_iter()
        .filter(|summary| summary.state != the::runs::list::State::Pending)
        .map(|summary| summary.key.to_hex())
        .collect();

      // A check that compared nothing must not read as clean.
      ensure!(
        !started.is_empty(),
        "no run of plan {plan} has started here or on the tier: nothing to verify"
      );

      started
    }
    (None, None) => Vec::new(),
  };

  let mut lineages = Vec::with_capacity(runs.len());

  // One run after another: each walks one chain, a few small reads.
  for run in &runs {
    let report = the::runs::verify(store, run)?;

    lineages.push(Lineage {
      run: report.run,
      links: report.links,
      attempts: report.attempts.clone(),
      scores: report.scores,
      record: report.record,
      clean: report.is_clean(),
      breaks: report.breaks.iter().map(ToString::to_string).collect(),
      losers: report.losers.iter().map(|loser| loser.ordinal).collect(),
    });
  }

  if json {
    emit(&lineages)?;
  } else {
    for lineage in &lineages {
      let state = if lineage.clean { "clean" } else { "BROKEN" };
      anstream::println!(
        "{state} {}: {} segment(s), attempts {:?}, {} score(s)",
        the::runs::pins::id(&lineage.run),
        lineage.links,
        lineage.attempts,
        lineage.scores
      );

      for line in &lineage.breaks {
        anstream::println!("  {line}");
      }

      for ordinal in &lineage.losers {
        anstream::println!("  a local copy that lost at ordinal {ordinal}; the next start sets it aside");
      }
    }
  }

  Ok(if lineages.iter().all(|lineage| lineage.clean) {
    ExitCode::SUCCESS
  } else {
    ExitCode::FAILURE
  })
}
