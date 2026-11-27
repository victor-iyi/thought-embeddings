//! Stage marks: a guard that appends a `start` line to the session's `stages.jsonl` when it opens and a `stop` line
//! when it closes.

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::error::{NbError, NbResult};

/// The marks file in a session folder.
pub const STAGES_FILE: &str = "stages.jsonl";

/// How a stage's work ended: a hit is work the store already held, so it is never counted as cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageOutcome {
  /// The work was done here.
  Computed,
  /// The work continued from a state an earlier attempt kept.
  Resumed,
  /// The store already held the result.
  Hit,
}

impl StageOutcome {
  /// The word the marks file uses.
  #[must_use]
  pub const fn word(self) -> &'static str {
    match self {
      Self::Computed => "computed",
      Self::Resumed => "resumed",
      Self::Hit => "hit",
    }
  }
}

// Dropping an open guard (a `?` that left early, a panic) still writes its stop line, with no outcome, so a stage
// never stays open in the marks.
/// An open stage. [`Stage::close`] writes its stop line with an outcome; dropping it writes one without.
#[derive(Debug)]
pub struct Stage {
  /// The marks file; `None` outside a session, where a stage writes nothing.
  file: Option<PathBuf>,
  /// The stage's id.
  id: String,
  /// Its short name.
  name: String,
  /// Its labels: `experiment`, `dataset`, `plan`, `run` where they apply.
  labels: BTreeMap<String, String>,
  /// Whether the stop line is written.
  closed: bool,
}

impl Stage {
  /// Opens the stage `name` with `labels`, writing its marks in the session folder `session` (`None`: nowhere).
  ///
  /// # Errors
  ///
  /// [`NbError::Io`] when the marks file cannot be appended to.
  pub fn open_in(session: Option<&Path>, name: &str, labels: &[(&str, &str)]) -> NbResult<Self> {
    let stage = Self {
      file: session.map(|folder| folder.join(STAGES_FILE)),
      id: uuid::Uuid::new_v4().to_string(),
      name: name.to_owned(),
      labels: labels.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect(),
      closed: false,
    };

    // The writer's pid tells a reader of the marks which process to look for when a stage has no stop line: one that
    // was killed never dropped its guard.
    stage.mark(&json!({
      "t": now(),
      "event": "start",
      "stage": stage.id,
      "name": stage.name,
      "labels": stage.labels,
      "pid": std::process::id(),
    }))?;

    Ok(stage)
  }

  /// Adds the label `key` (a run key learnt after the stage opened, say); it is written with the stop line.
  pub fn label(&mut self, key: &str, value: &str) {
    self.labels.insert(key.to_owned(), value.to_owned());
  }

  /// Closes the stage with `outcome`.
  ///
  /// # Errors
  ///
  /// [`NbError::Io`] when the marks file cannot be appended to.
  pub fn close(mut self, outcome: StageOutcome) -> NbResult<()> {
    self.closed = true;

    self.stop(Some(outcome))
  }

  /// Writes the stop line with `outcome` (`null` when there is none).
  fn stop(&self, outcome: Option<StageOutcome>) -> NbResult<()> {
    self.mark(&json!({
      "t": now(),
      "event": "stop",
      "stage": self.id,
      "name": self.name,
      "labels": self.labels,
      "outcome": outcome.map(StageOutcome::word),
    }))
  }

  // One `write_all` of one whole line on a file opened for append: concurrent writers (two kernels on one session
  // folder) interleave whole lines, never parts of them.
  /// Appends `line` to the marks file, when there is one.
  fn mark(&self, line: &Value) -> NbResult<()> {
    let Some(file) = &self.file else { return Ok(()) };

    let mut text = line.to_string();
    text.push('\n');

    OpenOptions::new()
      .create(true)
      .append(true)
      .open(file)
      .and_then(|mut handle| handle.write_all(text.as_bytes()))
      .map_err(NbError::io(file))
  }
}

impl Drop for Stage {
  fn drop(&mut self) {
    if !self.closed {
      // A failed write here has no caller to tell; a reader of the marks sees a stop with no outcome as interrupted.
      let _ = self.stop(None);
    }
  }
}

/// Seconds since the Unix epoch, as a float.
fn now() -> f64 {
  SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .map_or(0.0, |elapsed| elapsed.as_secs_f64())
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The marks file of `folder`, one JSON value per line.
  fn marks(folder: &Path) -> Vec<Value> {
    std::fs::read_to_string(folder.join(STAGES_FILE))
      .unwrap_or_default()
      .lines()
      .filter_map(|line| serde_json::from_str(line).ok())
      .collect()
  }

  #[test]
  fn a_closed_stage_writes_a_start_and_a_stop_with_its_outcome() -> Result<(), Box<dyn std::error::Error>> {
    let session = tempfile::tempdir()?;

    let mut stage = Stage::open_in(Some(session.path()), "run", &[("experiment", "demo")])?;
    stage.label("run", "5dfce7e5");
    stage.close(StageOutcome::Hit)?;

    let lines = marks(session.path());
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["event"], "start");
    assert!(lines[0].get("outcome").is_none(), "a start line carries no outcome");
    assert_eq!(
      lines[0]["pid"],
      std::process::id(),
      "a start line names the process that writes it"
    );
    assert_eq!(lines[1]["event"], "stop");
    assert_eq!(lines[1]["outcome"], "hit");
    assert_eq!(lines[1]["stage"], lines[0]["stage"], "both lines name the same stage");
    assert_eq!(lines[1]["labels"]["run"], "5dfce7e5");
    assert!(lines[1]["t"].as_f64() >= lines[0]["t"].as_f64());

    Ok(())
  }

  #[test]
  fn a_dropped_stage_stops_without_an_outcome() -> Result<(), Box<dyn std::error::Error>> {
    let session = tempfile::tempdir()?;

    drop(Stage::open_in(Some(session.path()), "plan", &[])?);

    let lines = marks(session.path());
    assert_eq!(lines.len(), 2);
    assert!(lines[1]["outcome"].is_null());

    Ok(())
  }

  #[test]
  fn outside_a_session_a_stage_writes_nothing() -> NbResult<()> {
    Stage::open_in(None, "run", &[])?.close(StageOutcome::Computed)
  }
}
