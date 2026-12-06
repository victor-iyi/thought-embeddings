//! `the obtain`: datasets fetched and built, and models fetched, in one call on one download budget.
//!
//! The command resolves nothing itself. [`the::obtain_plan`] turns the ids and names into plans (an unknown one is
//! refused before any request), and one [`the::hub::obtain()`] call runs every leg side by side.

use std::process::ExitCode;

use clap::ArgGroup;
use color_eyre::eyre::Result;
use serde::Serialize;
use the::hub::{DatasetObtained, HubOptions, ModelState, ObtainOptions};
use the::store::Cancel;

use crate::Cli;
use crate::host::open_store;
use crate::ingest::build::{BuildReport, report};
use crate::ingest::fetch::{FetchReport, print_fetch};
use crate::models::net::print_states;
use crate::output::emit;

/// `the obtain`: datasets fetched and built, and models fetched, in one call on one download budget.
#[derive(Debug, clap::Args)]
#[command(group(ArgGroup::new("what").required(true).multiple(true).args(["dataset", "model"])))]
pub struct Args {
  /// A dataset to fetch and build, by id; repeat the flag or separate ids with commas.
  #[arg(long, value_delimiter = ',', value_name = "DATASET")]
  dataset: Vec<String>,
  /// A model to fetch, by its name in the registry; repeat the flag or separate names with commas.
  #[arg(long, value_delimiter = ',', value_name = "MODEL")]
  model: Vec<String>,
  /// Fetch the datasets without building them.
  #[arg(long)]
  no_build: bool,
  /// Units built at once in each dataset (0 counts as 1) [default: the available cores, fewer on a small-memory
  /// machine].
  #[arg(long, value_name = "N")]
  jobs: Option<usize>,
  /// Files downloaded at once in each dataset (0 counts as 1; at most 6) [default: 6].
  #[arg(long, value_name = "N")]
  downloads: Option<usize>,
  /// List each dataset's remote again even when its pinned source index already names every file.
  #[arg(long)]
  refresh: bool,
}

/// What `--json` prints: each dataset's fetch and build beside each other, then the models' states.
#[derive(Debug, Serialize)]
struct Document<'a> {
  /// Each dataset, in the order asked.
  datasets: Vec<DatasetReport<'a>>,
  /// Each model's state after its fetch, in the order asked.
  models: &'a [ModelState],
}

/// One dataset of a [`Document`].
#[derive(Debug, Serialize)]
struct DatasetReport<'a> {
  /// The dataset id.
  dataset: &'a str,
  /// What its fetch did.
  fetch: FetchReport<'a>,
  /// What its build did; `null` with `--no-build`. Its own `"fetch"` is `null`: the fetch sits beside it.
  build: Option<BuildReport<'a>>,
}

/// Fetches and builds the datasets and fetches the models `args` names, and prints what each did.
///
/// # Errors
///
/// An unknown dataset or model (before any request is made), the first leg that fails, an interrupt, and the failure
/// to print a report.
pub fn run(cli: &Cli, args: &Args, cancel: &Cancel) -> Result<ExitCode> {
  let (mut datasets, models) = the::obtain_plan(&args.dataset, &args.model)?;

  for plan in &mut datasets {
    plan.jobs = args.jobs;
    plan.downloads = args.downloads;
    plan.refresh = args.refresh;
  }

  let store = open_store(cli)?;
  let options = ObtainOptions {
    hub: HubOptions::from_env(),
    build: !args.no_build,
  };

  let summary = the::hub::obtain(&store, datasets, &models, &options, cancel)?;

  if cli.json {
    // The registry's expectations of each build, owned here so the reports can borrow them.
    let unmet = summary
      .datasets
      .iter()
      .map(|obtained| match &obtained.built {
        Some(built) => the::data::registry::unmet(&built.dataset, built.capabilities()),
        None => Ok(Vec::new()),
      })
      .collect::<Result<Vec<_>, _>>()?;

    emit(&Document {
      datasets: summary
        .datasets
        .iter()
        .zip(&unmet)
        .map(|(obtained, unmet)| dataset_report(obtained, unmet))
        .collect(),
      models: &summary.models,
    })?;

    return Ok(ExitCode::SUCCESS);
  }

  for obtained in &summary.datasets {
    print_fetch(&obtained.fetched, false)?;

    if let Some(built) = &obtained.built {
      // The status is always success: what a run costs is in the lines it prints.
      let _success = report(&store, built, None, false)?;
    }
  }

  print_states(&summary.models);

  Ok(ExitCode::SUCCESS)
}

/// The `--json` entry of one dataset, with `unmet` the capabilities its registry entry expects that the build lacks.
fn dataset_report<'a>(obtained: &'a DatasetObtained, unmet: &'a [String]) -> DatasetReport<'a> {
  DatasetReport {
    dataset: obtained.id,
    fetch: FetchReport::new(&obtained.fetched),
    build: obtained
      .built
      .as_ref()
      .map(|built| BuildReport::new(built, None, unmet)),
  }
}
