//! Telemetry's promises that depend on the environment (`THE_LOG`, `NO_COLOR`) or on the one global subscriber.
//!
//! Each test re-runs this test binary as a child process with only that test selected and the environment it needs,
//! so no test sets a variable another can see (no `unsafe` `set_var`) and each child installs its own subscriber.

use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex, PoisonError};

use the::telemetry::{self, Color, Options, Record, Verbosity};
use tracing::Level;

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Set in a child process: run the test body instead of spawning.
const CHILD: &str = "THE_TELEMETRY_TEST_CHILD";

/// Runs `body` in a child process of this test binary, with `THE_LOG` and `NO_COLOR` removed and `env` set.
///
/// # Arguments
///
/// * `name` - the calling test's function name, selected exactly in the child.
/// * `env` - the variables the child runs with.
/// * `body` - the test itself; runs only in the child.
fn in_child(name: &str, env: &[(&str, &str)], body: impl FnOnce() -> TestResult) -> TestResult {
  if std::env::var_os(CHILD).is_some() {
    return body();
  }

  let output = Command::new(std::env::current_exe()?)
    .args([name, "--exact", "--nocapture", "--test-threads=1"])
    .env(CHILD, "1")
    .env_remove(telemetry::LOG_ENV)
    .env_remove("NO_COLOR")
    .envs(env.iter().copied())
    .output()?;

  let (stdout, stderr) = (
    String::from_utf8_lossy(&output.stdout),
    String::from_utf8_lossy(&output.stderr),
  );

  assert!(output.status.success(), "child {name} failed:\n{stdout}\n{stderr}");
  assert!(stdout.contains("1 passed"), "the child ran {name}:\n{stdout}");

  Ok(())
}

/// The `(level, message)` of every event forwarded, shared with the callback.
type Seen = Arc<Mutex<Vec<(Level, String)>>>;

/// Installs telemetry at `verbosity` with no console and a forward layer recording into the returned list.
fn forwarding(verbosity: Verbosity) -> Result<(telemetry::Guard, Seen), telemetry::TelemetryError> {
  let seen: Seen = Arc::default();
  let sink = Arc::clone(&seen);

  let options = Options {
    verbosity,
    console: false,
    ..Options::default()
  };

  let guard = telemetry::init_with_forward(options, move |record: &Record<'_>| {
    sink
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .push((record.level, record.message.clone()));
  })?;

  Ok((guard, seen))
}

/// The messages forwarded so far.
fn messages(seen: &Seen) -> Vec<String> {
  seen
    .lock()
    .unwrap_or_else(PoisonError::into_inner)
    .iter()
    .map(|(_, message)| message.clone())
    .collect()
}

/// The JSON log's lines, after its guard was dropped.
fn log_lines(path: &Path) -> Result<Vec<serde_json::Value>, Box<dyn std::error::Error>> {
  std::fs::read_to_string(path)?
    .lines()
    .map(|line| serde_json::from_str(line).map_err(Into::into))
    .collect()
}

#[test]
fn a_blank_the_log_falls_back_to_the_verbosity() -> TestResult {
  in_child(
    "a_blank_the_log_falls_back_to_the_verbosity",
    &[(telemetry::LOG_ENV, "  ")],
    || {
      let dir = tempfile::tempdir()?;
      let log = dir.path().join("run.jsonl");

      let guard = telemetry::init(Options {
        verbosity: Verbosity::Quiet,
        console: false,
        json_log: Some(log.clone()),
        ..Options::default()
      })?;

      // The file's fallback records the workspace's debug events; a blank filter would record nothing below error.
      tracing::debug!(target: "the_test", "kept");
      tracing::trace!(target: "the_test", "too fine");
      drop(guard);

      let lines = log_lines(&log)?;
      assert_eq!(lines.len(), 1, "{lines:?}");
      assert_eq!(lines[0]["message"], "kept");

      Ok(())
    },
  )
}

#[test]
fn the_log_also_filters_the_forwarded_events() -> TestResult {
  in_child(
    "the_log_also_filters_the_forwarded_events",
    &[(telemetry::LOG_ENV, "warn")],
    || {
      // Normal forwards INFO and above, but THE_LOG=warn asks for less, and the host sees what its console would.
      let (_guard, seen) = forwarding(Verbosity::Normal)?;
      tracing::info!(target: "the_test", "filtered by THE_LOG");
      tracing::warn!(target: "the_test", "forwarded");

      assert_eq!(messages(&seen), ["forwarded"]);

      Ok(())
    },
  )
}

#[test]
fn the_forward_layer_stops_at_the_verbosity_level_even_when_the_log_asks_for_more() -> TestResult {
  in_child(
    "the_forward_layer_stops_at_the_verbosity_level_even_when_the_log_asks_for_more",
    &[(telemetry::LOG_ENV, "trace")],
    || {
      let (_guard, seen) = forwarding(Verbosity::Debug)?;
      tracing::trace!(target: "the_test", "finer than the verbosity");
      tracing::debug!(target: "the_test", "at the verbosity");
      tracing::info!(target: "the_test", "above it");

      assert_eq!(messages(&seen), ["at the verbosity", "above it"]);

      Ok(())
    },
  )
}

#[test]
fn without_the_log_quiet_forwards_warnings_only() -> TestResult {
  in_child("without_the_log_quiet_forwards_warnings_only", &[], || {
    let (_guard, seen) = forwarding(Verbosity::Quiet)?;
    tracing::info!(target: "the_test", "hidden");
    tracing::warn!(target: "the_test", "shown");

    assert_eq!(
      *seen.lock().unwrap_or_else(PoisonError::into_inner),
      [(Level::WARN, "shown".to_owned())]
    );

    Ok(())
  })
}

#[test]
fn an_empty_no_color_still_colours_a_terminal() -> TestResult {
  in_child(
    "an_empty_no_color_still_colours_a_terminal",
    &[("NO_COLOR", "")],
    || {
      assert!(
        Color::Auto.resolve(true),
        "NO_COLOR applies only when set and not empty"
      );

      assert!(!Color::Auto.resolve(false));

      Ok(())
    },
  )
}

#[test]
fn a_set_no_color_turns_auto_colour_off() -> TestResult {
  in_child("a_set_no_color_turns_auto_colour_off", &[("NO_COLOR", "1")], || {
    assert!(!Color::Auto.resolve(true));
    assert!(Color::Always.resolve(true), "an explicit choice wins over NO_COLOR");

    Ok(())
  })
}

#[test]
fn without_no_color_auto_colours_a_terminal() -> TestResult {
  in_child("without_no_color_auto_colours_a_terminal", &[], || {
    assert!(Color::Auto.resolve(true));

    Ok(())
  })
}

// Several threads emitting at once outrun the log's one writer thread and fill its bounded queue (128 000 lines)
// several times over, so a lossy writer would drop events here.
/// How many threads emit the burst.
const EMITTERS: usize = 8;

/// How many events each emitter sends.
const PER_EMITTER: usize = 60_000;

#[test]
fn the_json_log_keeps_every_event_of_a_burst() -> TestResult {
  in_child("the_json_log_keeps_every_event_of_a_burst", &[], || {
    let dir = tempfile::tempdir()?;
    let log = dir.path().join("run.jsonl");

    let guard = telemetry::init(Options {
      verbosity: Verbosity::Quiet,
      console: false,
      json_log: Some(log.clone()),
      ..Options::default()
    })?;

    std::thread::scope(|scope| {
      for emitter in 0..EMITTERS {
        scope.spawn(move || {
          for n in 0..PER_EMITTER {
            tracing::debug!(target: "the_test", emitter, n, "burst");
          }
        });
      }
    });

    drop(guard);

    let text = std::fs::read_to_string(&log)?;
    assert_eq!(text.lines().count(), EMITTERS * PER_EMITTER, "no event was dropped");

    Ok(())
  })
}
