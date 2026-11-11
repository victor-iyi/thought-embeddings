//! `the`: the thought-embeddings command line.
//!
//! One binary with a subcommand per stage of the pipeline, each a thin layer over the library crates re-exported by
//! [`the`]. The global flags (`--store`, `--remote`, `--json`, `-v`/`-q`, `--color`, `--log-json`,
//! `--trace-chrome`) apply to every subcommand and may appear before or after it.
//!
//! - [`datasets_cmd`]: `the datasets`, the dataset registry and what this store has built.
//! - [`ingest_cmd`]: `the ingest probe|fetch|build|status|verify`, the dataset engine.
//! - [`store_cmd`]: `the store status|ls|verify|pin|unpin|pins|gc|push`, the content-addressed store.
//! - [`bench`](mod@bench): `the bench`, the machine and store benchmark.
//! - `train`, `embed`, `verdict`, `transfer`, `decode` and `lens` name the phases still to come; each exits with
//!   status 2 and says which phase brings it.
//!
//! A run stopped by Ctrl-C (or SIGTERM) finishes at the next checkpoint and exits with status 130; a second
//! interrupt exits at once, after flushing the log files.
//!
//! # Examples
//!
//! ```sh
//! the datasets --all                                  # the whole registry
//! the ingest build --dataset zuco1 --fetch            # download, parse, lower, index and pin ZuCo 1.0
//! the --json store verify                             # verify every artifact, as JSON
//! the -v --log-json run.jsonl --trace-chrome trace.json bench --mib 64
//! ```

mod bench;
mod datasets_cmd;
mod ingest_cmd;
mod store_cmd;
mod text;

use std::io::IsTerminal as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Mutex, PoisonError};

use clap::{ArgAction, Parser, Subcommand, ValueEnum};
use color_eyre::config::{HookBuilder, Theme};
use color_eyre::eyre::{Result, WrapErr as _, ensure};
use the::CrateStatus;
use the::store::{Cancel, DirTier, Store};
use the::telemetry::{self, Verbosity};

/// The exit status of a run stopped by Ctrl-C or SIGTERM, as shells report a SIGINT death (128 + 2).
const INTERRUPTED: u8 = ingest_cmd::INTERRUPTED;

// Distinct from 1 (a command that ran and failed), so a script can tell "not yet" from "broken".
/// The exit status of a subcommand whose phase is not built yet.
const NOT_BUILT: u8 = 2;

/// The variable naming the remote tier when `--remote` is not given; read through [`the::store::env_var`], so the
/// workspace's `.env` can set it.
const REMOTE_ENV: &str = "THE_STORE_REMOTE";

/// the: thought embeddings from brain recordings, built natively in Rust.
#[derive(Debug, Parser)]
#[command(name = "the", version, about, arg_required_else_help = true)]
struct Cli {
  /// Root of the local content-addressed store [default: `$THE_STORE`, else `res/store` in the enclosing
  /// thought-embeddings workspace; outside a workspace one of the two is required].
  #[arg(long, global = true)]
  store: Option<PathBuf>,

  /// An existing directory, by absolute path, used as the persistent remote tier (a mounted Google Drive folder, say)
  /// [default: `$THE_STORE_REMOTE`, from the shell or the workspace's `.env`].
  #[arg(long, global = true)]
  remote: Option<PathBuf>,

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

  /// Write a Chrome trace of spans, filtered as --log-json is, to this file (open it in Perfetto or `chrome://tracing`).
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
  /// List every dataset the registry knows: implemented, planned and candidates, and which are built here.
  Datasets(datasets_cmd::Args),
  /// Build a dataset into the store (native parse, lowering to THE-IR), check it against an oracle, inspect it.
  Ingest {
    /// What to do with the dataset.
    #[command(subcommand)]
    action: ingest_cmd::Action,
  },
  /// Inspect and maintain the content-addressed store.
  Store {
    /// What to do with the store.
    #[command(subcommand)]
    action: store_cmd::Action,
  },
  /// Train the thought encoder or Telepath; one run or a fold x seed x arm matrix (phase 4).
  Train,
  /// Compute thought embeddings for a checkpoint and a view (phase 4).
  Embed,
  /// Score embeddings: metrics with their basis, brain-free floors, LOSO summaries (phase 2).
  Verdict,
  /// The transfer matrices: across tasks within a dataset, and across datasets (phase 5).
  Transfer,
  /// Telepath: rescoring, menu capacity and generation against eight controls (phase 6).
  Decode,
  /// Saliency, attention and latency read-outs for one reading (phase 7).
  Lens,
  /// Measure this machine and the store, and show where every crate stands.
  Bench(bench::Args),
}

/// The telemetry guard, where the interrupt handler can reach it: a hard exit drops it first, flushing the files.
static TELEMETRY: Mutex<Option<telemetry::Guard>> = Mutex::new(None);

/// Takes the telemetry guard out of [`TELEMETRY`]; dropping what it returns flushes the JSON log and the trace.
///
/// Returns `None` once the guard has been taken, so the files are flushed once whichever path (the end of `main`
/// or a second interrupt) gets there first. A poisoned lock is recovered rather than propagated: flushing must not
/// panic.
fn release_telemetry() -> Option<telemetry::Guard> {
  TELEMETRY.lock().unwrap_or_else(PoisonError::into_inner).take()
}

/// Releases the telemetry guard when `main` returns, by any path; it holds nothing itself.
struct ReleaseTelemetry;

impl Drop for ReleaseTelemetry {
  fn drop(&mut self) {
    drop(release_telemetry());
  }
}

// A second interrupt flushes the JSON log and closes the Chrome trace (milliseconds) before it exits, so the events
// that explain the interrupt are not lost; an event emitted while that flush runs may still be.
/// Ctrl-C (or SIGTERM) once asks running jobs to stop at their next checkpoint; a second time exits at once.
///
/// The second interrupt exits with [`INTERRUPTED`] after releasing the telemetry guard.
///
/// # Arguments
///
/// * `cancel` - the token every job of this run polls; the handler keeps a clone and cancels it on the first
///   interrupt.
///
/// # Errors
///
/// An error naming the handler if one is already installed in this process or the OS refuses it.
fn install_interrupt(cancel: &Cancel) -> Result<()> {
  let cancel = cancel.clone();

  ctrlc::set_handler(move || {
    if cancel.is_cancelled() {
      drop(release_telemetry());
      std::process::exit(i32::from(INTERRUPTED));
    }

    cancel.cancel();

    // The crate root's own target is the bare `the`, which no `the::` verbosity directive matches; name a module.
    tracing::warn!(
      target: "the::interrupt",
      "interrupted: stopping at the next checkpoint (interrupt again to exit now)"
    );
  })
  .wrap_err("cannot install the Ctrl-C handler")
}

/// Installs `color-eyre`'s report for errors that end `main`, coloured as `--color` asks for stderr.
///
/// # Arguments
///
/// * `color` - the `--color` choice; `auto` colours only when stderr is a terminal and `NO_COLOR` is unset.
///
/// # Errors
///
/// An error if a report hook is already installed in this process.
fn install_error_report(color: ColorArg) -> Result<()> {
  let colored = telemetry::Color::from(color).resolve(std::io::stderr().is_terminal());

  HookBuilder::default()
    .theme(if colored { Theme::dark() } else { Theme::new() })
    .display_env_section(false)
    .install()
}

/// Opens the store the command line names (`--store`, else [`default_root`]), with `--remote` as its remote tier.
///
/// [`default_root`]: the::store::default_root
///
/// # Arguments
///
/// * `cli` - the parsed command line; only `store` and `remote` are read.
///
/// # Errors
///
/// An error if no default root can be found (a relative `THE_STORE`, say), the store cannot be opened or created, or
/// the remote is not an existing directory given by absolute path.
fn open_store(cli: &Cli) -> Result<Store> {
  let root = match &cli.store {
    Some(root) => root.clone(),
    None => the::store::default_root()?,
  };

  let store = Store::open(root)?;

  Ok(match &cli.remote {
    Some(remote) => store.with_remote(DirTier::open(remote)?),
    None => store,
  })
}

/// Says on stderr which phase and crate bring `the <command>`, and returns [`NOT_BUILT`].
///
/// # Arguments
///
/// * `status` - the status of the crate that will implement the command.
/// * `command` - the subcommand's name, as typed after `the`.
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
/// The store is opened lazily, so `the ingest probe` and the phase placeholders run without one.
///
/// # Arguments
///
/// * `cli` - the parsed command line.
/// * `cancel` - the run's cancellation token, set by the first interrupt.
///
/// # Errors
///
/// Whatever the subcommand returns: a store that cannot be opened, an unknown dataset, an I/O or parse failure; and
/// an error for `the store push` without a remote tier. A cancelled run is not an error: it comes back as
/// [`INTERRUPTED`].
fn run(cli: &Cli, cancel: &Cancel) -> Result<ExitCode> {
  Ok(match &cli.command {
    Command::Ingest { action } => ingest_cmd::run(|| open_store(cli), action, cli.json, cancel)?,
    Command::Store { action } => {
      // Without a tier, `Store::push` uploads nothing and succeeds, which would read as "the remote is up to date".
      ensure!(
        cli.remote.is_some() || !matches!(action, store_cmd::Action::Push),
        "`the store push` needs a remote tier: pass --remote DIR or set THE_STORE_REMOTE"
      );

      store_cmd::run(&open_store(cli)?, action, cli.json)?
    }
    Command::Datasets(args) => datasets_cmd::run(&open_store(cli)?, args, cli.json)?,
    Command::Train => not_built(&the::train::STATUS, "train"),
    Command::Embed => not_built(&the::train::STATUS, "embed"),
    Command::Verdict => not_built(&the::verdict::STATUS, "verdict"),
    Command::Transfer => not_built(&the::train::STATUS, "transfer"),
    Command::Decode => not_built(&the::telepath::STATUS, "decode"),
    Command::Lens => not_built(&the::lens::STATUS, "lens"),
    Command::Bench(args) => {
      bench::run(&open_store(cli)?, args, cli.json)?;
      ExitCode::SUCCESS
    }
  })
}

/// Parses the command line, installs telemetry and the interrupt handler, and runs the subcommand.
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

  if cli.remote.is_none() {
    cli.remote = the::store::env_var(REMOTE_ENV).map(PathBuf::from);
  }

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

  let code = run(&cli, &cancel)?;

  Ok(if cancel.is_cancelled() {
    ExitCode::from(INTERRUPTED)
  } else {
    code
  })
}

#[cfg(test)]
mod tests {
  use clap::CommandFactory as _;

  use super::*;

  #[test]
  fn cli_definition_is_valid() {
    Cli::command().debug_assert();
  }

  #[test]
  fn global_flags_parse_after_the_subcommand() -> Result<(), clap::Error> {
    let cli = Cli::try_parse_from([
      "the",
      "store",
      "status",
      "-vv",
      "--color",
      "never",
      "--log-json",
      "run.jsonl",
      "--trace-chrome",
      "trace.json",
    ])?;

    assert_eq!(cli.verbose, 2);
    assert_eq!(cli.color, ColorArg::Never);
    assert_eq!(cli.log_json, Some(PathBuf::from("run.jsonl")));
    assert_eq!(cli.trace_chrome, Some(PathBuf::from("trace.json")));

    Ok(())
  }

  #[test]
  fn the_telemetry_guard_is_released_once() {
    *TELEMETRY.lock().unwrap_or_else(PoisonError::into_inner) = Some(telemetry::Guard::default());

    assert!(
      release_telemetry().is_some(),
      "the interrupt handler can take the guard"
    );

    assert!(release_telemetry().is_none(), "and nothing is dropped twice");
  }

  #[test]
  fn quiet_and_verbose_are_refused_together() {
    let error = Cli::try_parse_from(["the", "-q", "-v", "store", "status"]).err();

    assert_eq!(error.map(|e| e.kind()), Some(clap::error::ErrorKind::ArgumentConflict));
  }
}
