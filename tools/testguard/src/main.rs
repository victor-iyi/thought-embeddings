//! The `testguard` binary: `run` the tests under budgets, `measure` one executable (used by `run` itself), or keep
//! `closures.lock` current with `closures`.

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Context as _;
use clap::{Parser, Subcommand};
use testguard::examples::Example;
use testguard::run::{Options, run};

mod closures;

/// The command line.
#[derive(Parser)]
#[command(
  version,
  about = "A memory-aware, budgeted, cached runner for the workspace's test binaries."
)]
struct Cli {
  /// What to do.
  #[command(subcommand)]
  command: Command,
}

/// The subcommands.
#[derive(Subcommand)]
enum Command {
  /// Builds the tests and examples, runs every test binary and example under the memory and time budgets, and reports.
  Run(RunArguments),
  /// Writes closures.lock; with `--check`, compares it with the files it fingerprints, without cargo; with
  /// `--verify`, computes every closure again and compares.
  Closures(ClosuresArguments),
  /// Runs one executable and prints its exit status, wall time and peak memory as one JSON line (used by `run`).
  #[command(hide = true)]
  Measure {
    /// The program and its arguments.
    #[arg(last = true, allow_hyphen_values = true, value_name = "COMMAND")]
    command: Vec<OsString>,
  },
}

/// The arguments of `closures`.
#[derive(Parser)]
struct ClosuresArguments {
  /// Only compares the file's `lock` and `manifests` lines with hashes of `Cargo.lock` and the manifests; never
  /// starts cargo.
  #[arg(long, conflicts_with = "verify")]
  check: bool,
  /// Checks, then computes every closure with `cargo tree` and fails with a diff by package if one differs.
  #[arg(long)]
  verify: bool,
  /// The workspace [default: the one this binary was built in].
  #[arg(long, value_name = "DIR")]
  root: Option<PathBuf>,
}

/// The arguments of `run`.
#[derive(Parser)]
struct RunArguments {
  /// The budgets file [default: ci/budgets.toml in the workspace].
  #[arg(long, value_name = "FILE")]
  budgets: Option<PathBuf>,
  /// A folder for the result cache; without it every binary runs.
  #[arg(long, value_name = "DIR")]
  cache: Option<PathBuf>,
  /// The fraction of usable memory the budgets of the binaries running together may add up to.
  #[arg(long, value_name = "F", default_value_t = 0.6)]
  memory_fraction: f64,
  /// One thread count (libtest and rayon) for every binary, overriding the budgets file; 0 leaves it unpinned, so
  /// each binary uses every core.
  #[arg(long, value_name = "N")]
  threads: Option<usize>,
  /// Kills a binary that runs this many seconds [default: three times its time budget, at least 120].
  #[arg(long, value_name = "SECS")]
  timeout_secs: Option<u64>,
  /// Fails before running anything if a test binary has no entry of its own in the budgets file.
  #[arg(long)]
  require_budgets: bool,
  /// Writes the report as JSON to this file.
  #[arg(long, value_name = "FILE")]
  report: Option<PathBuf>,
  /// Rewrites the budgets from this run's measurements, with 1.5 x headroom, instead of failing on them.
  #[arg(long)]
  update_budgets: bool,
  /// The folder whose git-tracked files key the cache [default: the workspace].
  #[arg(long, value_name = "DIR")]
  root: Option<PathBuf>,
  /// Runs an example from the workspace root beside the test binaries, as a job of the same scheduler: `PACKAGE:NAME
  /// [ARG ...]`, split on whitespace (so no argument may hold a space). Repeatable. Every example is built once, with
  /// `cargo build --examples` and the package and feature arguments of the test build, and judged against the budget
  /// of its key `PACKAGE:example/NAME`.
  #[arg(long = "example", value_name = "SPEC", value_parser = Example::parse)]
  examples: Vec<Example>,
  /// Arguments for `cargo test`; after a `--` of their own, for each test binary.
  #[arg(last = true, allow_hyphen_values = true, value_name = "CARGO_TEST_ARGS")]
  cargo_arguments: Vec<String>,
}

/// The workspace folder this binary was built in, or the working directory if that folder is gone.
fn workspace() -> PathBuf {
  let built_in = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");

  if built_in.join("Cargo.toml").is_file() {
    built_in.canonicalize().unwrap_or(built_in)
  } else {
    PathBuf::from(".")
  }
}

/// Runs the command line; the exit code says whether every binary passed within its budget.
fn main_inner() -> anyhow::Result<ExitCode> {
  match Cli::parse().command {
    Command::Measure { command } => {
      testguard::measure::print(&command)?;

      Ok(ExitCode::SUCCESS)
    }
    Command::Closures(arguments) => {
      let mode = match (arguments.check, arguments.verify) {
        (true, _) => closures::Mode::Check,
        (_, true) => closures::Mode::Verify,
        _ => closures::Mode::Write,
      };

      closures::run(&arguments.root.unwrap_or_else(workspace), mode)
    }
    Command::Run(arguments) => {
      let workspace = workspace();
      let guard = std::env::current_exe().context("the path of the running testguard")?;

      let options = Options {
        budgets: arguments.budgets.unwrap_or_else(|| workspace.join("ci/budgets.toml")),
        cache: arguments.cache,
        memory_fraction: arguments.memory_fraction,
        threads: arguments.threads,
        timeout_secs: arguments.timeout_secs,
        require_budgets: arguments.require_budgets,
        report: arguments.report,
        update_budgets: arguments.update_budgets,
        root: arguments.root.unwrap_or(workspace),
        cargo_arguments: arguments.cargo_arguments,
        examples: arguments.examples,
      };

      let report = run(&options, &guard)?;

      println!("{}", report.table());

      Ok(if report.success() {
        ExitCode::SUCCESS
      } else {
        ExitCode::FAILURE
      })
    }
  }
}

fn main() -> ExitCode {
  match main_inner() {
    Ok(code) => code,
    Err(error) => {
      eprintln!("testguard: {error:#}");

      ExitCode::from(2)
    }
  }
}
