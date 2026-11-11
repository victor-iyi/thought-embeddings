//! Telemetry as a host installs it: a console, a progress bar for an opted-in span, and an optional JSON log.
//!
//! Run it in a terminal to see the bar (`cargo run -p the --example progress`); piped, the bar is
//! not drawn and only the log lines print. `-v` shows the per-unit debug events, and a path after the flags also
//! writes every event to that file as JSON lines:
//!
//! ```sh
//! cargo run -p the --example progress -- -v res/logs/progress.jsonl
//! ```

use std::path::PathBuf;
use std::time::Duration;

use the::telemetry::{self, IndicatifSpanExt as _, Options, Verbosity};

/// How many units the pretend job processes.
const UNITS: u64 = 20;

/// How long each pretend unit takes, so the bar is visible.
const UNIT_TIME: Duration = Duration::from_millis(40);

// The default filters show the workspace's own targets at info and dependencies at warn; an example's module path is
// its file name (`progress`), so its events name a workspace target to be shown like a library crate's.
/// The `tracing` target of every event and span here.
const TARGET: &str = "the::example";

fn main() -> Result<(), telemetry::TelemetryError> {
  let args: Vec<String> = std::env::args().skip(1).collect();
  let verbose = u8::try_from(args.iter().filter(|arg| *arg == "-v").count()).unwrap_or(u8::MAX);
  let json_log = args.iter().find(|arg| !arg.starts_with('-')).map(PathBuf::from);

  // Held until `main` returns: dropping it flushes the JSON log.
  let _guard = telemetry::init(Options {
    verbosity: Verbosity::from_flags(false, verbose),
    json_log,
    ..Options::default()
  })?;

  // A span draws a bar only if it declares `indicatif.pb_show`; its length is the number of steps.
  let span = tracing::info_span!(target: TARGET, "units", total = UNITS, indicatif.pb_show = tracing::field::Empty);
  span.pb_set_length(UNITS);

  let entered = span.enter();

  for unit in 0..UNITS {
    std::thread::sleep(UNIT_TIME);
    tracing::debug!(target: TARGET, unit, "unit done");
    span.pb_inc(1);
  }

  drop(entered);
  tracing::info!(target: TARGET, units = UNITS, "all units done");

  Ok(())
}
