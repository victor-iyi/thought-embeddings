//! The report: one entry per test binary, bench target and example, as a table on standard output and as JSON for CI to keep.

use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::budgets::{MIB, Verdict};
use crate::error::{GuardError, io_at};
use crate::fsio::write_atomic;

/// What happened to one binary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
  /// It ran and its tests passed.
  Passed,
  /// It ran and failed, or was ended by a signal.
  Failed,
  /// It passed before and nothing it could read has changed, so it did not run.
  Cached,
  /// It ran past its time limit and was killed.
  TimedOut,
}

/// One binary's result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
  /// The budget key, `package:target`.
  pub key: String,
  /// What happened.
  pub outcome: Outcome,
  /// The verdict against the budget; always `within` for a cached binary, which was not measured.
  pub verdict: Verdict,
  /// Wall time, in seconds; 0 for a cached binary.
  pub wall_secs: f64,
  /// Peak resident memory, in bytes; 0 for a cached binary.
  pub max_rss_bytes: u64,
  /// The memory budget, in MiB.
  pub budget_rss_mib: u64,
  /// The time budget, in seconds.
  pub budget_wall_secs: u64,
  /// The thread count the binary ran with; 0 when it was left unpinned (all cores).
  pub threads: usize,
  /// Whether the budget was measured on the operating system of the run; if not, the loose memory limit applied.
  #[serde(default = "calibrated_by_default")]
  pub calibrated: bool,
}

/// What a report written before budgets had per-system sections means: calibrated.
const fn calibrated_by_default() -> bool {
  true
}

/// How much work the run did that could have been done twice: exact counts, not timings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Work {
  /// `cargo test --no-run` invocations.
  pub test_builds: u32,
  /// `cargo build --examples` invocations.
  pub example_builds: u32,
  /// `git ls-files` calls.
  pub tracked_listings: u32,
  /// Passes over the contents of the tracked tree.
  pub tree_digests: u32,
  /// Example runs started.
  pub examples: u32,
}

impl Work {
  /// The one line the table closes with.
  #[must_use]
  pub fn line(&self) -> String {
    let counted = |count: u32, noun: &str| format!("{count} {noun}{}", if count == 1 { "" } else { "s" });

    format!(
      "work: {}, {}, {} git ls-files, {}; {}",
      counted(self.test_builds, "test build"),
      counted(self.example_builds, "example build"),
      self.tracked_listings,
      counted(self.tree_digests, "tree digest"),
      counted(self.examples, "example"),
    )
  }
}

/// The whole run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
  /// The memory the run considered usable, in bytes.
  pub memory_bytes: u64,
  /// The fraction of it the running binaries' budgets may add up to.
  pub memory_fraction: f64,
  /// The most binaries that ran at once.
  pub max_running: usize,
  /// Whether this run rewrote the budgets, in which case memory verdicts do not fail it.
  pub update_budgets: bool,
  /// One entry per binary, bench target and example, sorted by key.
  pub entries: Vec<Entry>,
  /// What the run did once; a report written before this was counted reads as all zeros.
  #[serde(default)]
  pub work: Work,
}

impl Report {
  /// Whether the run passed: no binary failed or timed out, and none went over its memory budget (unless budgets were rewritten).
  #[must_use]
  pub fn success(&self) -> bool {
    self.entries.iter().all(|entry| {
      !matches!(entry.outcome, Outcome::Failed | Outcome::TimedOut)
        && (self.update_budgets || entry.verdict != Verdict::OverMemory)
    })
  }

  /// The table, one row per binary and a closing line, with the advice for each failure.
  #[must_use]
  pub fn table(&self) -> String {
    let width = self
      .entries
      .iter()
      .map(|entry| entry.key.len())
      .max()
      .unwrap_or(0)
      .max(6);

    let mut text = format!(
      "{:<width$}  {:<7}  {:>8}  {:>10}  {:>10}  verdict\n",
      "binary", "result", "wall s", "peak MiB", "budget MiB"
    );

    for entry in &self.entries {
      let result = match entry.outcome {
        Outcome::Passed => "passed",
        Outcome::Failed => "FAILED",
        Outcome::Cached => "cached",
        Outcome::TimedOut => "TIMEOUT",
      };

      let verdict = match entry.verdict {
        Verdict::Within => "ok",
        Verdict::Slow => "slow (over its time budget)",
        Verdict::Grew => "GREW (budget not measured on this system)",
        Verdict::OverMemory => "OVER MEMORY BUDGET",
      };

      // Writing to a `String` cannot fail.
      let _ = writeln!(
        text,
        "{:<width$}  {:<7}  {:>8.1}  {:>10.1}  {:>10}  {verdict}",
        entry.key,
        result,
        entry.wall_secs,
        mib(entry.max_rss_bytes),
        entry.budget_rss_mib,
      );
    }

    let _ = writeln!(
      text,
      "{} binaries: {} passed, {} cached, {} failed, {} timed out; budgets may add up to {:.0} MiB ({:.0}% of the {:.0} MiB usable), at most {} binaries at once",
      self.entries.len(),
      self.count(Outcome::Passed),
      self.count(Outcome::Cached),
      self.count(Outcome::Failed),
      self.count(Outcome::TimedOut),
      mib(self.memory_bytes) * self.memory_fraction,
      self.memory_fraction * 100.0,
      mib(self.memory_bytes),
      self.max_running,
    );

    for entry in self.entries.iter().filter(|entry| entry.verdict == Verdict::OverMemory) {
      let _ = writeln!(
        text,
        "{} peaked at {:.1} MiB against a budget of {} MiB (limit {:.1} MiB); if that growth is intended, run \
         `testguard run --update-budgets -- <the same arguments>` and commit ci/budgets.toml",
        entry.key,
        mib(entry.max_rss_bytes),
        entry.budget_rss_mib,
        mib(crate::budgets::fail_limit_bytes(entry.budget_rss_mib, entry.calibrated)),
      );
    }

    for entry in self.entries.iter().filter(|entry| entry.verdict == Verdict::Grew) {
      let _ = writeln!(
        text,
        "{} peaked at {:.1} MiB against a budget of {} MiB that was not measured on this operating system; run \
         `testguard run --update-budgets -- <the same arguments>` here and commit ci/budgets.toml to make it a gate",
        entry.key,
        mib(entry.max_rss_bytes),
        entry.budget_rss_mib,
      );
    }

    text.push_str(&self.work.line());
    text.push('\n');

    text
  }

  /// Writes the report as JSON to `path`, creating the folder.
  ///
  /// # Errors
  ///
  /// [`GuardError::Io`] if the file cannot be written.
  pub fn write_json(&self, path: &Path) -> Result<(), GuardError> {
    if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
      std::fs::create_dir_all(parent).map_err(io_at(parent.display()))?;
    }

    let text = serde_json::to_string_pretty(self).map_err(|error| GuardError::Measure(error.to_string()))?;

    write_atomic(path, text + "\n")
  }

  /// How many entries have this outcome.
  fn count(&self, outcome: Outcome) -> usize {
    self.entries.iter().filter(|entry| entry.outcome == outcome).count()
  }
}

/// Bytes as MiB, for display.
#[expect(
  clippy::cast_precision_loss,
  reason = "a figure for display; a byte count loses nothing that shows"
)]
fn mib(bytes: u64) -> f64 {
  bytes as f64 / MIB as f64
}

#[cfg(test)]
mod tests;
