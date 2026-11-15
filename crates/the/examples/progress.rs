//! Telemetry as a host installs it: a console, a progress bar for a span that asks for one, and an optional JSON log.
//!
//! `cargo run -p the --example progress`
//!
//! It needs no data and takes no arguments. Run it in a terminal to see the bar; piped, the bar is not drawn and only
//! the log lines print. `-v` shows a debug event per unit, `-q` only warnings. A path after the flags also writes
//! every event to that file as JSON lines:
//!
//! ```sh
//! cargo run -p the --example progress -- -v res/logs/progress.jsonl
//! ```
//!
//! `--help` lists every argument.

use std::path::PathBuf;
use std::time::Duration;

use clap::{ArgAction, Parser};
use the::telemetry::{self, IndicatifSpanExt as _, Options, Verbosity};

/// Installs telemetry, then pretends to work on some units so there is progress to show.
fn main() -> Result<(), telemetry::TelemetryError> {
  let args = Arguments::parse();

  // 1. Install telemetry once, early. The guard is held until `main` returns: dropping it flushes the JSON log.
  let _guard = telemetry::init(Options {
    verbosity: Verbosity::from_flags(args.quiet, args.verbose),
    json_log: args.json_log,
    ..Options::default()
  })?;

  // 2. Open a span that asks for a bar. A span draws one only if it declares `indicatif.pb_show`; the bar's length
  //    is the number of steps.
  let span = tracing::info_span!(target: TARGET, "units", total = UNITS, indicatif.pb_show = tracing::field::Empty);
  span.pb_set_length(UNITS);

  let entered = span.enter();

  // 3. Do the work: an event per unit (shown with `-v`), and one step of the bar.
  for unit in 0..UNITS {
    std::thread::sleep(UNIT_TIME);
    tracing::debug!(target: TARGET, unit, "unit done");
    span.pb_inc(1);
  }

  // 4. Leave the span, which removes its bar, and say what was done.
  drop(entered);
  tracing::info!(target: TARGET, units = UNITS, "all units done");

  Ok(())
}

/// Shows a console, a progress bar and an optional JSON log, as a host installs them.
#[derive(Debug, Parser)]
struct Arguments {
  /// Also append every event to this file, as JSON lines; its folders are created.
  json_log: Option<PathBuf>,
  /// More detail (`-v` debug, `-vv` trace); `THE_LOG` overrides it.
  #[arg(short, long, action = ArgAction::Count, conflicts_with = "quiet")]
  verbose: u8,
  /// Warnings and errors only; `THE_LOG` overrides it.
  #[arg(short, long)]
  quiet: bool,
}

/// How many units the pretend job processes.
const UNITS: u64 = 20;

/// How long each pretend unit takes, so the bar is visible.
const UNIT_TIME: Duration = Duration::from_millis(40);

// The default filters show the workspace's own targets at info and dependencies at warn. An example's module path is
// its file name (`progress`), so its events name a workspace target to be shown like a library crate's.
/// The `tracing` target of every event and span here.
const TARGET: &str = "the::example";
