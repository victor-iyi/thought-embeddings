//! `zte-rs`: the command-line entry point. One binary, nine subcommands, each a thin layer over the library crates.

mod bench;
mod ingest_cmd;
mod store_cmd;

use std::io::IsTerminal as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Mutex, PoisonError};

use clap::{ArgAction, Parser, Subcommand, ValueEnum};
use color_eyre::config::{HookBuilder, Theme};
use color_eyre::eyre::{Result, WrapErr as _};
use zte::CrateStatus;
use zte::store::{Cancel, DirTier, Store};
use zte::telemetry::{self, Verbosity};

/// The exit status of a run stopped by Ctrl-C or SIGTERM, as shells report a SIGINT death (128 + 2).
const INTERRUPTED: u8 = ingest_cmd::INTERRUPTED;

/// zte-rs: thought embeddings from EEG, built natively in Rust.
#[derive(Debug, Parser)]
#[command(name = "zte-rs", version, about, arg_required_else_help = true)]
struct Cli {
  /// Root of the local content-addressed store [default: `$ZTE_STORE`, else `res/store` in the enclosing zte-rs
  /// checkout, else `zte-rs/store` in the user's data directory].
  #[arg(long, global = true)]
  store: Option<PathBuf>,

  /// An existing directory, by absolute path, used as the persistent remote tier (a mounted Google Drive folder, say).
  #[arg(long, global = true, env = "ZTE_STORE_REMOTE")]
  remote: Option<PathBuf>,

  /// Print machine-readable JSON instead of text.
  #[arg(long, global = true)]
  json: bool,

  /// Log more: -v for debug, -vv for trace (`ZTE_LOG` overrides both).
  #[arg(short, long, global = true, action = ArgAction::Count, conflicts_with = "quiet")]
  verbose: u8,

  /// Log warnings and errors only.
  #[arg(short, long, global = true)]
  quiet: bool,

  /// Colour the output.
  #[arg(long, global = true, value_enum, default_value_t = ColorArg::Auto, value_name = "WHEN")]
  color: ColorArg,

  /// Append log events as JSON lines to this file: debug and above from zte (trace with -vv), or `ZTE_LOG`.
  #[arg(long, global = true, value_name = "PATH")]
  log_json: Option<PathBuf>,

  /// Write a Chrome trace of spans, filtered as --log-json is, to this file (open it in Perfetto or `chrome://tracing`).
  #[arg(long, global = true, value_name = "PATH")]
  trace_chrome: Option<PathBuf>,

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

#[derive(Debug, Subcommand)]
enum Command {
  /// Parse the ZuCo corpus into the canonical store, check it against an independent oracle, inspect it (phase 1).
  Ingest {
    #[command(subcommand)]
    action: ingest_cmd::Action,
  },
  /// Inspect and maintain the content-addressed store.
  Store {
    #[command(subcommand)]
    action: store_cmd::Action,
  },
  /// Train the thought encoder or Scribe; one run or a fold x seed x arm matrix (phase 4).
  Train,
  /// Compute thought embeddings for a checkpoint and a view (phase 4).
  Embed,
  /// Score embeddings: metrics with their basis, brain-free floors, LOSO summaries (phase 2).
  Verdict,
  /// The per-task transfer matrix (phase 5).
  Transfer,
  /// Scribe: rescoring, menu capacity and generation against eight controls (phase 6).
  Decode,
  /// Saliency, attention and latency read-outs for one reading (phase 7).
  Lens,
  /// Measure this machine and the store, and show where every crate stands.
  Bench(bench::Args),
}

/// The telemetry guard, where the interrupt handler can reach it: a hard exit drops it first, flushing the files.
static TELEMETRY: Mutex<Option<telemetry::Guard>> = Mutex::new(None);

/// Takes the telemetry guard out of [`TELEMETRY`]; dropping what it returns flushes the JSON log and the trace.
fn release_telemetry() -> Option<telemetry::Guard> {
  TELEMETRY.lock().unwrap_or_else(PoisonError::into_inner).take()
}

/// Releases the telemetry guard when `main` returns, by any path.
struct ReleaseTelemetry;

impl Drop for ReleaseTelemetry {
  fn drop(&mut self) {
    drop(release_telemetry());
  }
}

// A second interrupt flushes the JSON log and closes the Chrome trace (milliseconds) before it exits, so the events
// that explain the interrupt are not lost; an event emitted while that flush runs may still be.
/// Ctrl-C (or SIGTERM) once asks running jobs to stop at their next checkpoint; a second time exits at once.
fn install_interrupt(cancel: &Cancel) -> Result<()> {
  let cancel = cancel.clone();
  ctrlc::set_handler(move || {
    if cancel.is_cancelled() {
      drop(release_telemetry());
      std::process::exit(i32::from(INTERRUPTED));
    }
    cancel.cancel();
    tracing::warn!("interrupted: stopping at the next checkpoint (interrupt again to exit now)");
  })
  .wrap_err("cannot install the Ctrl-C handler")
}

fn install_error_report(color: ColorArg) -> Result<()> {
  let colored = telemetry::Color::from(color).resolve(std::io::stderr().is_terminal());
  HookBuilder::default()
    .theme(if colored { Theme::dark() } else { Theme::new() })
    .display_env_section(false)
    .install()
}

fn open_store(cli: &Cli) -> Result<Store> {
  let root = match &cli.store {
    Some(root) => root.clone(),
    None => zte::store::default_root()?,
  };
  let store = Store::open(root)?;

  Ok(match &cli.remote {
    Some(remote) => store.with_remote(DirTier::open(remote)?),
    None => store,
  })
}

fn not_built(status: &CrateStatus, command: &str) -> ExitCode {
  anstream::eprintln!(
    "`zte-rs {command}` is not built yet: it arrives in phase {} with {} ({}).",
    status.phase,
    status.name,
    status.summary
  );
  ExitCode::from(2)
}

fn run(cli: &Cli, cancel: &Cancel) -> Result<ExitCode> {
  Ok(match &cli.command {
    Command::Ingest { action } => ingest_cmd::run(|| open_store(cli), action, cli.json, cancel)?,
    Command::Store { action } => store_cmd::run(&open_store(cli)?, action, cli.json)?,
    Command::Train => not_built(&zte::train::STATUS, "train"),
    Command::Embed => not_built(&zte::train::STATUS, "embed"),
    Command::Verdict => not_built(&zte::verdict::STATUS, "verdict"),
    Command::Transfer => not_built(&zte::train::STATUS, "transfer"),
    Command::Decode => not_built(&zte::scribe::STATUS, "decode"),
    Command::Lens => not_built(&zte::lens::STATUS, "lens"),
    Command::Bench(args) => {
      bench::run(&open_store(cli)?, args, cli.json)?;
      ExitCode::SUCCESS
    }
  })
}

fn main() -> Result<ExitCode> {
  let cli = Cli::parse();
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
      "zte-rs",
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
    let error = Cli::try_parse_from(["zte-rs", "-q", "-v", "store", "status"]).err();

    assert_eq!(error.map(|e| e.kind()), Some(clap::error::ErrorKind::ArgumentConflict));
  }
}
