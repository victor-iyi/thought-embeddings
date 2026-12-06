//! One benchmark's result ([`Measurement`]) and what its closure may return ([`BodyResult`]).

use serde::{Deserialize, Serialize};

use crate::alloc::Heap;
use crate::error::BenchError;
use crate::measure::{Ops, Stats, Throughput};
use crate::process::ProcessUsage;

/// What one benchmark measured: one row of a report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measurement {
  /// The benchmark's name, `area/thing/variant`.
  pub name: String,
  /// The time per iteration.
  pub time: Stats,
  /// Iterations timed together in one sample.
  pub iterations: u64,
  /// What one iteration gets through, if the benchmark said.
  pub throughput: Option<Throughput>,
  /// What one iteration did to the heap, each figure the smallest over the counted runs; `None` when the counting
  /// allocator is not installed.
  pub heap: Option<Heap>,
  /// How far the counted runs disagreed, figure by figure (largest minus smallest); zero for a body whose figures
  /// are exact, `None` when only one run was counted.
  #[serde(default)]
  pub heap_range: Option<Heap>,
  /// What the operating system says the child used; `None` unless this is a process benchmark.
  pub process: Option<ProcessUsage>,
  /// What one iteration asked of a counted probe, exactly; `None` unless the benchmark named a counter.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub ops: Option<Ops>,
}

/// What a benchmark's closure may return: nothing, or a `Result` whose error fails the suite.
///
/// So a closure with no fallible set-up needs no `Ok(())`, and one with fallible set-up can use `?`.
pub trait BodyResult {
  /// The closure's result as a `Result`.
  ///
  /// # Errors
  ///
  /// The closure's own error.
  fn into_result(self) -> Result<(), BenchError>;
}

impl BodyResult for () {
  fn into_result(self) -> Result<(), BenchError> {
    Ok(())
  }
}

impl BodyResult for Result<(), BenchError> {
  fn into_result(self) -> Self {
    self
  }
}
