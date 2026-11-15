//! Budgets: the peak memory and wall time each test binary is allowed, and the verdict on a measurement.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{GuardError, io_at};

/// Bytes in a mebibyte.
pub const MIB: u64 = 1 << 20;

/// Memory, in MiB, a binary without an entry may use.
pub const DEFAULT_RSS_MIB: u64 = 512;

/// Wall time, in seconds, a binary without an entry may take.
pub const DEFAULT_WALL_SECS: u64 = 300;

// Short runs swing by seconds with the machine's load, so no budget is written below this; a warning must mean something.
/// The least wall time, in seconds, `--update-budgets` writes.
const MIN_WALL_SECS: u64 = 10;

/// Flat allowance, in MiB, added on top of the proportional one before a binary fails a calibrated memory budget.
const SLACK_MIB: u64 = 64;

/// Flat allowance, in MiB, before a binary fails a budget that was not calibrated on this operating system.
const UNCALIBRATED_SLACK_MIB: u64 = 128;

// A budget is written from a measurement times this, so ordinary run-to-run noise never trips it.
/// Headroom, as a fraction, that `--update-budgets` adds to a measurement.
const UPDATE_FACTOR: f64 = 1.5;

/// What one test binary may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budget {
  /// Peak resident memory, in MiB.
  pub rss_mib: u64,
  /// Wall time, in seconds.
  pub wall_secs: u64,
  /// Threads for libtest and rayon; `None` takes a fair share of the cores.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub threads: Option<usize>,
}

impl Default for Budget {
  fn default() -> Self {
    Self {
      rss_mib: DEFAULT_RSS_MIB,
      wall_secs: DEFAULT_WALL_SECS,
      threads: None,
    }
  }
}

/// The verdict on one measurement against its budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
  /// Inside the budget.
  Within,
  /// Slower than the budget; a warning only.
  Slow,
  /// Past the calibrated allowance but inside the loose one: the budget was not measured on this operating system.
  Grew,
  /// Over the memory budget by more than the allowance; the run fails.
  OverMemory,
}

/// The budgets file: a default and one entry per binary, keyed `package:target`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budgets {
  /// For binaries without an entry.
  #[serde(default)]
  pub default: Budget,
  /// Entries by key (`the-store:npy`, `the-adapter:lib`, `the-cli:bin/the`), measured on no operating system in
  /// particular.
  #[serde(default)]
  pub binary: BTreeMap<String, Budget>,
  /// Entries measured on Linux; the strict budget there.
  #[serde(default, skip_serializing_if = "OsBudgets::is_empty")]
  pub linux: OsBudgets,
  /// Entries measured on macOS; the strict budget there.
  #[serde(default, skip_serializing_if = "OsBudgets::is_empty")]
  pub macos: OsBudgets,
}

/// The entries measured on one operating system.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OsBudgets {
  /// Entries by key.
  #[serde(default)]
  pub binary: BTreeMap<String, Budget>,
}

impl OsBudgets {
  /// Whether there are no entries.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.binary.is_empty()
  }
}

/// The operating system a run is on, for choosing which entries are calibrated for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Os {
  /// Linux.
  Linux,
  /// macOS.
  MacOs,
  /// Anything else: no section is calibrated for it.
  Other,
}

impl Os {
  /// The operating system this program was built for.
  #[must_use]
  pub const fn current() -> Self {
    if cfg!(target_os = "linux") {
      Self::Linux
    } else if cfg!(target_os = "macos") {
      Self::MacOs
    } else {
      Self::Other
    }
  }
}

/// The budget a binary is judged against, and how far to trust it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolved {
  /// The budget.
  pub budget: Budget,
  /// Whether it was measured on this operating system; if not, the memory limit is the loose one.
  pub calibrated: bool,
}

impl Budgets {
  /// Reads the file at `path`; a file that does not exist gives the built-in defaults.
  ///
  /// # Errors
  ///
  /// [`GuardError::Io`] if the file exists and cannot be read, [`GuardError::Budgets`] if it does not parse.
  pub fn load(path: &Path) -> Result<Self, GuardError> {
    let text = match std::fs::read_to_string(path) {
      Ok(text) => text,
      Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
      Err(error) => return Err(io_at(path.display())(error)),
    };

    Self::parse(&text).map_err(|message| GuardError::Budgets {
      path: path.display().to_string(),
      message,
    })
  }

  /// Parses the text of a budgets file.
  ///
  /// # Errors
  ///
  /// The parser's message if the text is not valid.
  pub fn parse(text: &str) -> Result<Self, String> {
    toml::from_str(text).map_err(|error| error.to_string())
  }

  /// The section of `os`, if it has one.
  fn section(&self, os: Os) -> Option<&OsBudgets> {
    match os {
      Os::Linux => Some(&self.linux),
      Os::MacOs => Some(&self.macos),
      Os::Other => None,
    }
  }

  /// The budget for `key` on `os`: the section of `os` is calibrated; the shared entry, an entry of another system's
  /// section or the default is not.
  #[must_use]
  pub fn resolve(&self, key: &str, os: Os) -> Resolved {
    if let Some(budget) = self.section(os).and_then(|section| section.binary.get(key)) {
      return Resolved {
        budget: *budget,
        calibrated: true,
      };
    }

    let budget = self
      .binary
      .get(key)
      .or_else(|| self.linux.binary.get(key))
      .or_else(|| self.macos.binary.get(key))
      .copied()
      .unwrap_or(self.default);

    Resolved {
      budget,
      calibrated: false,
    }
  }

  /// The budget for `key` on this operating system.
  #[must_use]
  pub fn get(&self, key: &str) -> Budget {
    self.resolve(key, Os::current()).budget
  }

  /// Whether `key` has an entry of its own, in the shared list or in any system's section.
  #[must_use]
  pub fn is_explicit(&self, key: &str) -> bool {
    self.binary.contains_key(key) || self.linux.binary.contains_key(key) || self.macos.binary.contains_key(key)
  }

  /// The keys in `keys` that have no entry of their own, in the order given.
  #[must_use]
  pub fn missing<'a>(&self, keys: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    keys
      .into_iter()
      .filter(|key| !self.is_explicit(key))
      .map(str::to_owned)
      .collect()
  }

  /// Sets the entry for `key` on `os` from a measurement, with headroom; keeps an explicit thread count.
  pub fn record(&mut self, key: &str, rss_bytes: u64, wall_secs: f64, os: Os) {
    let threads = self.resolve(key, os).budget.threads;
    let budget = Budget {
      rss_mib: scaled_mib(rss_bytes),
      wall_secs: scaled_secs(wall_secs),
      threads,
    };

    let target = match os {
      Os::Linux => &mut self.linux.binary,
      Os::MacOs => &mut self.macos.binary,
      Os::Other => &mut self.binary,
    };

    target.insert(key.to_owned(), budget);
  }

  /// The file's text, entries sorted by key, under a header saying how it was made.
  ///
  /// # Errors
  ///
  /// The serializer's message if the budgets cannot be written as TOML.
  pub fn render(&self) -> Result<String, String> {
    let body = toml::to_string(self).map_err(|error| error.to_string())?;

    Ok(format!(
      "# Memory and time budgets per test binary, read by `testguard run`.\n\
       # Rewrite from measurements with: testguard run --update-budgets -- <cargo test arguments>\n\
       # An entry in [linux.binary] or [macos.binary] was measured on that system: the binary fails when its peak memory\n\
       # passes 1.25 x rss_mib + {SLACK_MIB} MiB. Any other entry fails only past 2 x rss_mib + {UNCALIBRATED_SLACK_MIB} MiB and warns past the\n\
       # strict limit. Passing wall_secs only warns. The peak is the largest single process of the test's tree, not a sum.\n\n{body}"
    ))
  }
}

/// The memory, in bytes, a calibrated binary may reach before the run fails: 1.25 x its budget plus a flat allowance.
#[must_use]
pub fn rss_limit_bytes(budget_mib: u64) -> u64 {
  budget_mib.saturating_mul(MIB).saturating_mul(5) / 4 + SLACK_MIB * MIB
}

/// The memory, in bytes, a binary may reach before the run fails: the calibrated limit, or 2 x its budget plus a larger
/// allowance when the budget was not measured on this operating system.
#[must_use]
pub fn fail_limit_bytes(budget_mib: u64, calibrated: bool) -> u64 {
  if calibrated {
    rss_limit_bytes(budget_mib)
  } else {
    budget_mib.saturating_mul(MIB).saturating_mul(2) + UNCALIBRATED_SLACK_MIB * MIB
  }
}

/// Judges a measurement against a budget; `calibrated` says whether it was measured on this operating system.
#[must_use]
pub fn judge(max_rss_bytes: u64, wall_secs: f64, budget: Budget, calibrated: bool) -> Verdict {
  if max_rss_bytes > fail_limit_bytes(budget.rss_mib, calibrated) {
    return Verdict::OverMemory;
  }

  if max_rss_bytes > rss_limit_bytes(budget.rss_mib) {
    return Verdict::Grew;
  }

  // Compared as the whole seconds a budget is written in, so a binary at its budget is not slow.
  if wall_secs > f64::from(u32::try_from(budget.wall_secs).unwrap_or(u32::MAX)) {
    return Verdict::Slow;
  }

  Verdict::Within
}

/// A measurement times [`UPDATE_FACTOR`], in whole MiB rounded up, at least 1.
fn scaled_mib(bytes: u64) -> u64 {
  let mib = bytes.div_ceil(MIB);

  // Integer arithmetic: 1.5 x = x + x / 2, rounded up.
  (mib + mib.div_ceil(2)).max(1)
}

/// A wall time times [`UPDATE_FACTOR`], in whole seconds rounded up, at least [`MIN_WALL_SECS`].
#[expect(
  clippy::cast_possible_truncation,
  clippy::cast_sign_loss,
  reason = "the value is finite, non-negative and capped to u32 range just before the cast"
)]
fn scaled_secs(wall_secs: f64) -> u64 {
  let scaled = (wall_secs.max(0.0) * UPDATE_FACTOR).ceil().min(f64::from(u32::MAX));

  (scaled as u64).max(MIN_WALL_SECS)
}

#[cfg(test)]
mod tests;
