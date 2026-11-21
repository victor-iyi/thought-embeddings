//! Whole-process measurement: a benchmark that runs in a child process of its own.
//!
//! The most memory a process ever had resident (its "max RSS") is a high-water mark that cannot be reset. So a
//! workload whose whole-process memory matters, such as building a full dataset, cannot share a process with other
//! benchmarks. [`Suite::bench_process`](crate::Suite::bench_process) starts the running executable again with
//! `--child <benchmark name>`, twice. The first child runs that one routine once with heap counting off and prints
//! one line of JSON: the routine's wall time and the child's own `getrusage` figures. The second child (`--child-heap`)
//! runs it once more with counting on, and reports its heap figures. Counting costs time on every allocation, so
//! the timed child never counts. The parent reads both lines.
//!
//! Max RSS counts everything resident in the timed child: heap, stacks, the program itself, the pages of
//! memory-mapped files that were touched, and what the child did before the routine (reading the environment, the
//! suite's other set-up). That base is a few MiB. The heap figures beside it count the routine's heap alone.
//!
//! ```
//! if let Some(usage) = the_bench::ProcessUsage::now() {
//!   assert!(usage.max_rss_bytes > 0, "this process has pages in memory");
//! }
//! ```

use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};

use crate::alloc::Heap;
use crate::error::{BenchError, io};
use crate::measure::Throughput;
use crate::options::Options;

/// What the operating system says a process used, from `getrusage(RUSAGE_SELF)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessUsage {
  /// The most memory the process had resident at once, in bytes: the "max RSS".
  pub max_rss_bytes: u64,
  /// CPU time spent in the program's own code, summed over its threads, in nanoseconds.
  pub user_ns: u64,
  /// CPU time the kernel spent on the process's behalf, in nanoseconds.
  pub system_ns: u64,
  /// Blocks the process read from storage (`ru_inblock`); 0 in a report written before it was counted.
  #[serde(default)]
  pub block_reads: u64,
}

impl ProcessUsage {
  /// This process's figures so far; `None` where the system has no `getrusage`, or it fails.
  #[cfg(unix)]
  #[must_use]
  pub fn now() -> Option<Self> {
    use nix::sys::resource::{UsageWho, getrusage};
    use nix::sys::time::TimeValLike as _;

    let usage = getrusage(UsageWho::RUSAGE_SELF).ok()?;

    Some(Self {
      max_rss_bytes: rss_bytes(usage.max_rss(), cfg!(target_vendor = "apple")),
      user_ns: u64::try_from(usage.user_time().num_nanoseconds()).unwrap_or(0),
      system_ns: u64::try_from(usage.system_time().num_nanoseconds()).unwrap_or(0),
      block_reads: u64::try_from(usage.block_reads()).unwrap_or(0),
    })
  }

  /// This process's figures so far; `None` where the system has no `getrusage`, or it fails.
  #[cfg(not(unix))]
  #[must_use]
  pub fn now() -> Option<Self> {
    None
  }
}

// `ru_maxrss` is in bytes on Apple systems and in kilobytes everywhere else.
/// A `getrusage` maximum resident set size in bytes, whatever unit the system reports it in.
#[cfg_attr(
  not(any(unix, test)),
  expect(dead_code, reason = "only a system with getrusage has a figure to convert")
)]
fn rss_bytes(max_rss: impl TryInto<u64>, apple: bool) -> u64 {
  let reported = max_rss.try_into().unwrap_or(0);

  if apple { reported } else { reported.saturating_mul(1024) }
}

/// The one line a child prints: what its benchmark measured.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ChildLine {
  /// The benchmark the child ran, so a stray line of the routine's own output is not mistaken for the result.
  pub(crate) child: String,
  /// Whether the child counted the heap; the timed child never does.
  #[serde(default)]
  pub(crate) counted: bool,
  /// Wall time of the routine alone, in nanoseconds.
  pub(crate) wall_ns: f64,
  /// What the routine got through, if the benchmark said.
  pub(crate) throughput: Option<Throughput>,
  /// The routine's heap figures.
  pub(crate) heap: Option<Heap>,
  /// The whole child's figures, read after the routine.
  pub(crate) usage: Option<ProcessUsage>,
}

/// Runs the process benchmark `name` in a child process and returns what the child reported: its time with
/// counting off, or with `counted` its heap figures.
///
/// The child is this executable, started in this run's mode; its error output goes where this process's goes.
///
/// # Errors
///
/// [`BenchError::Io`] if the child cannot be started, and [`BenchError::Child`] if it fails, prints no result, or
/// counted when it should not have (or the other way round).
pub(crate) fn spawn(name: &str, options: &Options, counted: bool) -> Result<ChildLine, BenchError> {
  let executable = std::env::current_exe().map_err(io("the running executable"))?;

  let output = Command::new(&executable)
    .args(options.child_args(name, counted))
    .stdin(Stdio::null())
    .stderr(Stdio::inherit())
    .output()
    .map_err(io(&executable))?;

  let failed = |reason: String| BenchError::Child {
    name: name.to_owned(),
    reason,
  };

  if !output.status.success() {
    return Err(failed(format!("it ended with {}", output.status)));
  }

  let line = find_line(&String::from_utf8_lossy(&output.stdout), name)
    .ok_or_else(|| failed("it printed no result".to_owned()))?;

  if line.counted != counted {
    return Err(failed(format!(
      "it was asked to count the heap: {counted}, and counted: {}",
      line.counted
    )));
  }

  Ok(line)
}

/// The result line for `name` in a child's output: the last line that is one.
pub(crate) fn find_line(output: &str, name: &str) -> Option<ChildLine> {
  output
    .lines()
    .rev()
    .filter_map(|line| serde_json::from_str::<ChildLine>(line).ok())
    .find(|line| line.child == name)
}

#[cfg(test)]
mod tests {
  use super::*;

  /// A result line for the benchmark `name`.
  fn line(name: &str) -> ChildLine {
    ChildLine {
      child: name.to_owned(),
      counted: true,
      wall_ns: 1.5e9,
      throughput: Some(Throughput::Bytes(1 << 30)),
      heap: Some(Heap {
        peak_bytes: 4096,
        allocations: 3,
        allocated_bytes: 8192,
      }),
      usage: Some(ProcessUsage {
        max_rss_bytes: 64 << 20,
        user_ns: 900_000_000,
        system_ns: 100_000_000,
        block_reads: 0,
      }),
    }
  }

  #[test]
  fn max_rss_is_bytes_on_apple_systems_and_kilobytes_elsewhere() {
    assert_eq!(rss_bytes(52_428_800_i64, true), 52_428_800);
    assert_eq!(rss_bytes(51_200_i64, false), 52_428_800);
    assert_eq!(rss_bytes(-1_i64, false), 0, "a negative figure is no figure");
    assert_eq!(rss_bytes(i64::MAX, false), u64::MAX, "the conversion cannot wrap");
  }

  #[test]
  fn the_result_line_is_found_among_whatever_else_the_routine_printed() -> Result<(), serde_json::Error> {
    let wanted = serde_json::to_string(&line("corpus/build"))?;
    let other = serde_json::to_string(&line("corpus/other"))?;
    let output = format!("building...\n{{\"progress\": 0.5}}\n{other}\n{wanted}\ndone\n");

    assert_eq!(find_line(&output, "corpus/build"), Some(line("corpus/build")));
    assert_eq!(find_line(&output, "corpus/other"), Some(line("corpus/other")));
    assert_eq!(find_line(&output, "corpus/none"), None);
    assert_eq!(find_line("", "corpus/build"), None);

    Ok(())
  }

  #[test]
  fn a_line_without_heap_or_usage_figures_still_reads() -> Result<(), serde_json::Error> {
    let bare = ChildLine {
      throughput: None,
      heap: None,
      usage: None,
      ..line("a/b")
    };

    assert_eq!(find_line(&serde_json::to_string(&bare)?, "a/b"), Some(bare));

    Ok(())
  }

  #[test]
  fn a_usage_line_saved_before_block_reads_reads_it_as_zero() -> Result<(), serde_json::Error> {
    let saved = r#"{"max_rss_bytes": 67108864, "user_ns": 900000000, "system_ns": 100000000}"#;
    let usage: ProcessUsage = serde_json::from_str(saved)?;

    assert_eq!(usage.block_reads, 0);
    assert_eq!(usage.max_rss_bytes, 64 << 20);

    Ok(())
  }

  #[cfg(unix)]
  #[test]
  fn this_process_reports_its_own_usage() {
    let before = ProcessUsage::now();

    assert!(before.is_some_and(|usage| usage.max_rss_bytes > 0));

    // A megabyte or more of pages, so the figure is plainly in bytes: in kilobytes it would be a few thousand.
    assert!(before.is_some_and(|usage| usage.max_rss_bytes > 1 << 20));
  }
}
