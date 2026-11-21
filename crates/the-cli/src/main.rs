//! `the`: the thought-embeddings command line.
//!
//! One binary with a subcommand per stage of the pipeline. Each subcommand is a thin layer over the library crates
//! that [`the`] re-exports. The global flags (`--store`, `--remote`, `--json`, `-v`/`-q`, `--color`, `--log-json`,
//! `--trace-chrome`) apply to every subcommand and may appear before or after it.
//!
//! # Commands
//!
//! - [`datasets`](mod@datasets): `the datasets`, the dataset registry and what this store has built.
//! - [`ingest`](mod@ingest): `the ingest probe|fetch|build|status|verify`, the dataset engine.
//! - [`obtain`](mod@obtain): `the obtain`, datasets fetched and built and models fetched, in one call.
//! - [`store`](mod@store): `the store status|ls|verify|pin|unpin|pins|gc|push`, the content-addressed store.
//! - [`bench`](mod@bench): `the bench`, the benchmark suites and where every crate stands.
//! - [`verdict`](mod@verdict): `the verdict score|floors`, embeddings scored with their basis and floors.
//! - [`train`](mod@train): `the train plan|run|matrix|worker|resume`, plans and training runs of the catalogue.
//! - [`runs`](mod@runs): `the runs ls|show|events|diff|summary|verify|pause|resume|stop|seal|export|pin|unpin|rm|
//!   prune`, the runs this store knows.
//! - [`devices`](mod@devices): `the devices ls|warm`, the compiled-in backends' devices and the warm-up of an epoch's
//!   shapes.
//! - [`models`](mod@models): `the models ls|show|pin|fetch|add|verify|parity|targets|pieces`, the text models.
//! - [`parts`](mod@parts): `the parts ls|show`, the parts a recipe is made of.
//! - [`weights`](mod@weights): `the weights formats|inspect|export|import`, weight containers and a run's weights.
//! - [`embed`](mod@embed): `the embed RUN`, the thought embeddings of a finished run.
//! - [`dash`](mod@dash): `the dash`, the dashboard, and `the dash snapshot`.
//! - `transfer`, `decode` and `lens` name the phases still to come: each exits with status 2 and says which phase
//!   brings it.
//!
//! Three more modules serve every command:
//!
//! - [`host`](mod@host): what the process needs around a command. The exit statuses, the interrupt handler, the
//!   store the flags name.
//! - [`output`](mod@output): what every table and `--json` document shares.
//! - [`ir`](mod@ir): reads a dataset's index or a recording's description on its own.
//!
//! # Interrupts
//!
//! - **Ctrl-C (SIGINT) or SIGTERM, once.** The run finishes at its next checkpoint and exits with status 130.
//!   `ingest`, `verdict`, `store verify` and `store gc` have checkpoints (they start no further unit, artifact,
//!   floor or removal); a training run finishes its update, publishes a state and a segment, and leaves,
//!   and `bench` starts no further suite. The other `store` actions and `datasets` run to their end, then exit with
//!   status 130.
//! - **A second interrupt.** The process exits at once, after flushing the log files (it waits at most two seconds
//!   for them), without the closing flush below.
//! - **Closing.** However a command ends, an interrupted one included, the process then flushes the uploads its
//!   store queued for the remote tier and waits for the runtime's jobs, within [`host::CLOSE_LIMIT`] (30 seconds).
//!   Uploads not finished by then are sent by `the store push`. A background upload that failed turns a command that
//!   succeeded into exit status 1.
//! - **SIGHUP.** It is left as the process was started with it, so a run under `nohup` survives a hangup. Without
//!   `nohup` a hangup ends the process at once.
//!
//! However an `ingest` run is stopped, what it finished stays in the store: a rerun does only the rest. A training
//! run stopped by a request (`the runs stop`) exits with status 3; the same command continues it.
//!
//! # Examples
//!
//! ```sh
//! the datasets --all                                  # the whole registry
//! the ingest build --dataset zuco1 --fetch            # download, parse, lower, index and pin ZuCo 1.0
//! the obtain --dataset zuco1 --model tiny-bert        # a dataset and a model, fetched side by side
//! the verdict floors --dataset zuco1 --gallery cross-reader-band:1 --loso   # the floors a score must beat
//! the --json store verify                             # verify every artifact, as JSON
//! the -v --log-json run.jsonl --trace-chrome trace.json bench --suite store
//! the train plan demo --dataset demo --arms base --seeds 1   # keys and states of a plan; nothing trains
//! the runs ls                                         # every run this store knows
//! ```

mod bench;
mod dash;
mod datasets;
mod devices;
mod embed;
mod host;
mod ingest;
mod ir;
mod models;
mod obtain;
mod output;
mod parts;
mod runs;
mod store;
mod train;
mod verdict;
mod weights;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::PoisonError;

use clap::{ArgAction, Parser, Subcommand, ValueEnum};
use color_eyre::eyre::{Result, ensure};
use the::CrateStatus;
use the::store::Cancel;
use the::telemetry::{self, Verbosity};

use crate::host::{
  INTERRUPTED, NOT_BUILT, REMOTE_ENV, ReleaseTelemetry, TELEMETRY, close, exit_after_close, install_error_report,
  install_interrupt, open_local_store, open_store,
};

// `the bench` reports the heap each benchmark uses, and only the process's own allocator can count that. Counting is
// switched on for the counted runs of a benchmark alone; at any other time an allocation pays one relaxed load.
/// The allocator of the `the` binary: the system's, with counters that `the bench` switches on while it measures.
#[global_allocator]
static ALLOCATOR: the_bench::Tracking = the_bench::Tracking;

/// the: thought embeddings from brain recordings, built natively in Rust.
#[derive(Debug, Parser)]
#[command(name = "the", version, about, arg_required_else_help = true)]
struct Cli {
  /// Root of the local content-addressed store [default: `$THE_STORE`, else `res/store` in the enclosing
  /// thought-embeddings workspace; outside a workspace one of the two is required].
  #[arg(long, global = true)]
  store: Option<PathBuf>,

  /// An existing directory, by absolute path, used as the persistent remote tier (a mounted Google Drive folder, say)
  /// [default: `$THE_STORE_REMOTE`, from the shell or the workspace's `.env`]. Training attaches a tier only when
  /// this flag is given; bare (`--remote`, after the subcommand) it names the default tier.
  #[arg(long = "remote", global = true, num_args = 0..=1, value_name = "DIR")]
  #[expect(
    clippy::option_option,
    reason = "clap's form of a flag whose value is optional: absent, bare, or a folder"
  )]
  remote_flag: Option<Option<PathBuf>>,

  /// The remote tier every command but training opens: `--remote DIR`, else `$THE_STORE_REMOTE`.
  #[arg(skip)]
  remote: Option<PathBuf>,

  /// Whether `--remote` was given, with or without a folder: what makes training work through the tier.
  #[arg(skip)]
  remote_asked: bool,

  /// Print machine-readable JSON instead of text.
  #[arg(long, global = true)]
  json: bool,

  /// Log more: -v for debug, -vv for trace (`THE_LOG` overrides both).
  #[arg(short, long, global = true, action = ArgAction::Count, conflicts_with = "quiet")]
  verbose: u8,

  /// Log warnings and errors only.
  #[arg(short, long, global = true)]
  quiet: bool,

  /// Colour the output.
  #[arg(long, global = true, value_enum, default_value_t = ColorArg::Auto, value_name = "WHEN")]
  color: ColorArg,

  /// Append log events as JSON lines to this file: debug and above from the workspace (trace with -vv), or `THE_LOG`.
  #[arg(long, global = true, value_name = "PATH")]
  log_json: Option<PathBuf>,

  /// Write a Chrome trace of spans, filtered as --log-json is, to this file (open it in Perfetto or
  /// `chrome://tracing`).
  #[arg(long, global = true, value_name = "PATH")]
  trace_chrome: Option<PathBuf>,

  /// The subcommand to run.
  #[command(subcommand)]
  command: Command,
}

/// When to colour output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ColorArg {
  /// When the stream is a terminal and `NO_COLOR` is unset.
  Auto,
  /// Always.
  Always,
  /// Never.
  Never,
}

impl From<ColorArg> for telemetry::Color {
  fn from(color: ColorArg) -> Self {
    match color {
      ColorArg::Auto => Self::Auto,
      ColorArg::Always => Self::Always,
      ColorArg::Never => Self::Never,
    }
  }
}

impl From<ColorArg> for anstream::ColorChoice {
  fn from(color: ColorArg) -> Self {
    match color {
      ColorArg::Auto => Self::Auto,
      ColorArg::Always => Self::Always,
      ColorArg::Never => Self::Never,
    }
  }
}

/// Every `the` subcommand; the phase placeholders take no arguments.
#[derive(Debug, Subcommand)]
enum Command {
  /// The devices of every compiled-in backend, and the warm-up of one epoch's shapes.
  Devices(devices::Args),
  /// The text models of the workspace's registry: list, pin, fetch, add, verify, and what they make for a dataset.
  Models(models::Args),
  /// The parts a recipe is made of, by slot and kind.
  Parts(parts::Args),
  /// List every dataset the registry knows: implemented, planned and candidates, and which are built here.
  Datasets(datasets::Args),
  /// Fetch and build datasets and fetch models in one call, on one download budget.
  Obtain(obtain::Args),
  /// Build a dataset into the store (native parse, lowering to THE-IR), check it against an oracle, inspect it.
  Ingest {
    /// What to do with the dataset.
    #[command(subcommand)]
    action: ingest::Action,
  },
  /// Inspect and maintain the content-addressed store.
  Store {
    /// What to do with the store.
    #[command(subcommand)]
    action: store::Action,
  },
  /// Plan and train: one run, a fold x seed x arm matrix, or a worker on a published plan.
  Train {
    /// What to plan or train.
    #[command(subcommand)]
    action: train::Action,
  },
  /// The runs this store knows: list, read, compare, steer, export, keep and forget them.
  Runs {
    /// What to do with the runs.
    #[command(subcommand)]
    action: runs::Action,
  },
  /// The thought embeddings of a finished run, for one role of its fold or all of them.
  Embed(embed::Args),
  /// Weights: formats, inspection, export and import.
  Weights(weights::Args),
  /// The dashboard, and snapshots of runs or a plan as one HTML file.
  Dash(dash::Args),
  /// Score embeddings: metrics with their basis, brain-free floors, LOSO summaries.
  Verdict {
    /// What to score or rank.
    #[command(subcommand)]
    action: verdict::Action,
  },
  /// The transfer matrices: across tasks within a dataset, and across datasets (phase 5).
  Transfer,
  /// Telepath: rescoring, menu capacity and generation against eight controls (phase 6).
  Decode,
  /// Saliency, attention and latency read-outs for one reading (phase 7).
  Lens,
  /// Show where every crate stands, then run the benchmark suites (time, throughput, heap, compared with the last run).
  Bench(bench::Args),
}

/// Says on stderr which phase and crate bring `the <command>`, and returns [`NOT_BUILT`].
///
/// `status` is the status of the crate that will hold the command.
fn not_built(status: &CrateStatus, command: &str) -> ExitCode {
  anstream::eprintln!(
    "`the {command}` is not built yet: it arrives in phase {} with {} ({}).",
    status.phase,
    status.name,
    status.summary
  );

  ExitCode::from(NOT_BUILT)
}

/// Dispatches the parsed command line to its subcommand and returns the exit status it chose.
///
/// The store is opened only by the commands that need one, so `the ingest probe` and the phase placeholders run
/// without a store. `cancel` is the run's cancellation token, which the first interrupt sets.
///
/// # Errors
///
/// Whatever the subcommand returns: a store that cannot be opened, an unknown dataset, an I/O or parse failure. Also
/// an error for `the store push` without a remote tier. A cancelled run is not an error: it comes back as
/// [`INTERRUPTED`].
fn run(cli: &Cli, cancel: &Cancel) -> Result<ExitCode> {
  Ok(match &cli.command {
    Command::Ingest { action } => ingest::run(|| open_store(cli), action, cli.json, cancel)?,
    Command::Store { action } => {
      // Without a tier, `Store::push` uploads nothing and succeeds, which would read as "the remote is up to date".
      ensure!(
        cli.remote.is_some() || !matches!(action, store::Action::Push),
        "`the store push` needs a remote tier: pass --remote DIR or set THE_STORE_REMOTE"
      );

      store::run(&open_store(cli)?, action, cli.json, cancel)?
    }
    Command::Datasets(args) => datasets::run(&open_store(cli)?, args, cli.json)?,
    Command::Obtain(args) => obtain::run(cli, args, cancel)?,
    Command::Train { action } => train::run(cli, action, cancel)?,
    Command::Runs { action } => runs::run(cli, action, cancel)?,
    Command::Devices(args) => devices::run(cli, args, cancel)?,
    Command::Models(args) => models::run(cli, args, cancel)?,
    Command::Parts(args) => parts::run(cli, args, cancel)?,
    Command::Embed(args) => embed::run(cli, args, cancel)?,
    Command::Weights(args) => weights::run(cli, args, cancel)?,
    Command::Dash(args) => dash::run(cli, args, cancel)?,
    Command::Verdict { action } => verdict::run(|| open_local_store(cli), action, cli.json, cancel)?,
    Command::Transfer => not_built(&the::train::STATUS, "transfer"),
    Command::Decode => not_built(&the::telepath::STATUS, "decode"),
    Command::Lens => not_built(&the::lens::STATUS, "lens"),
    Command::Bench(args) => {
      // Reports are saved in the local store alone: a benchmark never reads or writes the remote tier.
      bench::run(open_local_store(cli)?, args, cli.json, cancel)?;

      ExitCode::SUCCESS
    }
  })
}

/// The exit status of a finished command: [`INTERRUPTED`] whenever the interrupt was taken, whatever the command
/// returned, else its own status or error.
///
/// # Errors
///
/// The command's error, unless the interrupt was taken: then whichever library raised it, the run ends as an
/// interrupted one with status 130.
fn settle(result: Result<ExitCode>, cancel: &Cancel) -> Result<ExitCode> {
  match result {
    // A command that stopped on the interrupt, whichever library raised the error, leaves with the same status.
    Err(_) if cancel.is_cancelled() => {
      anstream::eprintln!("interrupted: whatever was finished is in the store; run the same command to continue");

      Ok(ExitCode::from(INTERRUPTED))
    }
    Ok(_) if cancel.is_cancelled() => Ok(ExitCode::from(INTERRUPTED)),
    other => other,
  }
}

/// Parses the command line, installs telemetry and the interrupt handler, and runs the subcommand.
///
/// The order of the first steps matters. The workspace's `.env` is loaded before anything reads a `THE_*` variable,
/// and before the command line is parsed, so a malformed file stops every run, `the --help` included.
///
/// # Errors
///
/// A report printed by `color-eyre` (exit status 1) if the workspace's `.env` cannot be read, telemetry cannot be
/// installed (an invalid `THE_LOG`, a log file that cannot be opened) or the subcommand fails.
fn main() -> Result<ExitCode> {
  // A binary run from outside the workspace, by a path that leaves it, still finds the `res/` it was built in.
  the::store::anchor(std::path::Path::new(env!("CARGO_MANIFEST_DIR")));

  // Before anything reads a `THE_*` variable; the shell's values win over the file's.
  the::dotenv::load()?;

  let mut cli = Cli::parse();

  cli.remote_asked = cli.remote_flag.is_some();
  cli.remote = cli
    .remote_flag
    .clone()
    .flatten()
    .or_else(|| the::store::env_var(REMOTE_ENV).map(PathBuf::from));

  install_error_report(cli.color)?;
  anstream::ColorChoice::from(cli.color).write_global();

  // Held to the end of `main` (or a second interrupt): dropping it flushes the JSON log and closes the Chrome trace.
  let guard = telemetry::init(telemetry::Options {
    verbosity: Verbosity::from_flags(cli.quiet, cli.verbose),
    color: cli.color.into(),
    json_log: cli.log_json.clone(),
    chrome: cli.trace_chrome.clone(),
    ..telemetry::Options::default()
  })?;

  *TELEMETRY.lock().unwrap_or_else(PoisonError::into_inner) = Some(guard);

  let _release = ReleaseTelemetry;
  let cancel = Cancel::default();
  install_interrupt(&cancel)?;

  let result = settle(run(&cli, &cancel), &cancel);
  let interrupted = cancel.is_cancelled();

  // Before the telemetry guard drops, so the close's log lines reach the files.
  exit_after_close(result, interrupted, close(&cancel))
}

#[cfg(test)]
mod tests;
