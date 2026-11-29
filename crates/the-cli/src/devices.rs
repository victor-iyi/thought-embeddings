//! `the devices ...`: every device of every compiled-in backend, and the warm-up that compiles and tunes the shapes
//! of one epoch.
//!
//! - `ls` lists the devices this binary can open, with what each reports about itself.
//! - `warm` plans an experiment on a dataset and runs one forward and backward pass at every distinct step shape of
//!   one run per distinct recipe, so the first steps of a matrix on a fresh device do not pay for compiling and
//!   tuning kernels. Nothing of a run is stored.
//!
//! ```sh
//! the devices ls
//! the devices warm demo --dataset demo --device flex:0
//! ```

use std::process::ExitCode;

use clap::Subcommand;
use color_eyre::eyre::Result;
use serde::Serialize;
use the::compute::{BUILT, DeviceId, DeviceIdentity, DeviceSpec, Settings};
use the::store::Cancel;
use the::train::{PlanOptions, WarmReport};

use crate::Cli;
use crate::closed::device;
use crate::host::open_local_store;
use crate::output::{clip, emit, human_bytes};
use crate::train::plan::make;
use crate::train::{compute, provider};

/// The arguments of `the devices`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// What to do with the devices.
  #[command(subcommand)]
  action: Action,
}

/// The `the devices` actions.
#[derive(Debug, Subcommand)]
enum Action {
  /// List every device of every backend compiled into this binary.
  #[command(after_long_help = examples!("the devices ls", "the --json devices ls"))]
  Ls,
  /// Compile and tune the shapes of one epoch of an experiment's runs on a device; print the cost per shape.
  #[command(after_long_help = examples!(
    "the devices warm demo --dataset zuco1",
    "the devices warm demo --dataset zuco1 --device cuda:1",
  ))]
  Warm {
    /// The experiment, by its name in the workspace's catalogue.
    experiment: String,
    /// The dataset it is planned on, by id.
    #[arg(long)]
    dataset: String,
    /// The device, as `the devices ls` names it [default: `THE_DEVICE`, else the first that answers].
    #[arg(long, value_parser = device::<DeviceSpec>())]
    device: Option<DeviceSpec>,
  },
}

/// What `ls --json` prints.
#[derive(Debug, Serialize)]
struct Listing {
  /// The backends compiled into this binary.
  built: Vec<&'static str>,
  /// The devices they can open.
  devices: Vec<DeviceIdentity>,
}

/// What `warm --json` prints: one report per distinct recipe.
#[derive(Debug, Serialize)]
struct Warmed {
  /// The device that was warmed, as `metal:0`.
  device: DeviceId,
  /// Each report, in plan order.
  runs: Vec<WarmReport>,
}

/// Runs one `the devices` action and returns its exit status.
///
/// # Errors
///
/// The store, catalogue, registry or device cannot be opened, or the plan or a warm-up pass fails.
pub fn run(cli: &Cli, args: &Args, cancel: &Cancel) -> Result<ExitCode> {
  match &args.action {
    Action::Ls => ls(cli),
    Action::Warm {
      experiment,
      dataset,
      device,
    } => warm(cli, experiment, dataset, *device, cancel),
  }
}

/// Prints the devices this binary can open.
///
/// # Errors
///
/// The store holding the tuning folder cannot be opened, or the output cannot be written.
fn ls(cli: &Cli) -> Result<ExitCode> {
  let store = open_local_store(cli)?;
  let settings = Settings::in_dir(store.local(the::store::Area::Compute)?);

  let listing = Listing {
    built: BUILT.iter().map(|backend| backend.name()).collect(),
    devices: the::compute::devices(&settings),
  };

  if cli.json {
    emit(&listing)?;

    return Ok(ExitCode::SUCCESS);
  }

  anstream::println!("backends compiled in: {}", listing.built.join(", "));
  anstream::println!(
    "{:<10} {:<24} {:>10}  {:<8} floats",
    "device",
    "name",
    "memory",
    "unified"
  );

  for device in &listing.devices {
    let floats: Vec<String> = device
      .floats
      .iter()
      .map(|kind| format!("{kind:?}").to_lowercase())
      .collect();
    let memory = device.memory_bytes.map_or_else(|| "-".to_owned(), human_bytes);

    anstream::println!(
      "{:<10} {:<24} {:>10}  {:<8} {}",
      device.id,
      clip(&device.name, 24),
      memory,
      device.unified_memory,
      floats.join(",")
    );
  }

  Ok(ExitCode::SUCCESS)
}

/// Plans `experiment` on `dataset`, then warms `device` with one run per distinct recipe of the plan.
///
/// # Errors
///
/// The errors of planning, of opening the device and the registry, and of a pass.
fn warm(cli: &Cli, experiment: &str, dataset: &str, device: Option<DeviceSpec>, cancel: &Cancel) -> Result<ExitCode> {
  let store = crate::train::store(cli)?;
  let plan = make(&store, experiment, dataset, &PlanOptions::default(), cancel)?;

  let compute = compute(&store, device)?;
  let provider = provider(&compute)?;
  let mut runs = Vec::new();

  // One after the other: each pass is timed alone on the one device, and a shape's first pass is its warm-up.
  for planned in the::train::warm_runs(&plan) {
    let exec = planned.spec.recipe.exec.clone();

    runs.push(the::train::warm(
      &store,
      &planned.spec,
      &compute,
      &exec,
      &provider,
      cancel,
    )?);
  }

  let warmed = Warmed {
    device: compute.identity().id,
    runs,
  };

  if cli.json {
    emit(&warmed)?;

    return Ok(ExitCode::SUCCESS);
  }

  for report in &warmed.runs {
    anstream::println!(
      "{}: {} step(s), {} distinct shape(s), {:.0} ms on {}",
      report.run,
      report.steps,
      report.count,
      report.total_ms,
      warmed.device
    );

    for (index, shape) in report.shapes.iter().enumerate() {
      let tiles: Vec<String> = shape
        .tiles
        .iter()
        .map(|tile| format!("{}x{}", tile.windows, tile.samples))
        .collect();

      anstream::println!(
        "  shape {index}: tiles {} | {} words, {} rows, {} texts: first pass {:.0} ms",
        tiles.join(" "),
        shape.words,
        shape.rows,
        shape.texts,
        shape.first_ms
      );
    }
  }

  Ok(ExitCode::SUCCESS)
}
