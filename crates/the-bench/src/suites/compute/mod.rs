//! The `compute` suite: what a device can do and what warm-up costs.
//!
//! | Benchmarks | What one iteration does | The rate counts |
//! |---|---|---|
//! | `matmul/{f32,f16,bf16}` | one matrix product of `[4096, 256]` by `[256, 1024]` at that precision, then a device wait; a precision the device does not compute in is skipped with a note | multiply-adds |
//! | `upload/{16mib,256mib}` | moves that many bytes of f32 from the host into a tensor, then a device wait | bytes |
//! | `gather/rows` | takes the rows of a step's word table into its readings, then a device wait | rows taken |
//! | `first-step/cold` | builds a tiny encoder and a step of a shape this process has not run, and trains one step (not an empty tuning folder: see below) | steps |
//! | `first-step/warm` | trains the same tiny step again after one run of it | steps |
//! | `masks/host` | builds the dropout masks of a step's temporal sites on the host and uploads them | mask elements |
//! | `masks/device` | builds the same masks on the device | mask elements |
//!
//! Every routine ends in a device wait, so on a GPU a row is the device's time and not the time to queue the work.
//! A quick run is always on Flex and uses tiny shapes; a full run is on the device `THE_DEVICE` names, `auto`
//! without it. When the device is not the CPU, the report's machine names it, and reports of two devices on one
//! host never compare.
//!
//! # Uploads
//!
//! On a device that shares the host's memory (the CPU backend, an Apple GPU) the tensor may take the host buffer as
//! it is, so an upload row there is the cost of handing it over and its byte rate says little; on a device with
//! memory of its own it is the cost of the copy across the bus.
//!
//! # The masks
//!
//! The two mask sources give the same bits, which the suite checks at the real size before it times either. The
//! real size is the temporal sites of one step of the default recipe: about 68,000 tokens as wide as the temporal
//! stack, at each of its four sites. No setting reads a report. When the device is the faster source on this machine,
//! the suite prints the line `[exec] masks = "device"` under the table, for its owner to set in a recipe.
//!
//! # Cold and warm
//!
//! The cold row is the cost of a shape this process has not run, not of an empty tuning folder: the compute runtime
//! takes its settings once per process, so a run cannot swap in a fresh folder. It builds a new model and a step of
//! a new shape for every iteration, which is what meeting a shape costs a device; the first iteration of the first
//! cold row also pays for compiling the kernels, which later ones do not. The tuning folder is the store's, so a run
//! against a new, empty store (`THE_STORE`) starts with none.

pub(crate) mod device;
mod first;
mod kernels;
mod masks;

use crate::error::BenchError;
use crate::suite::Suite;

/// Runs the compute suite.
///
/// # Errors
///
/// [`BenchError::Other`] when the device does not resolve, [`BenchError::Check`] if the two mask sources disagree,
/// and [`BenchError::Benchmark`] if a routine fails.
///
/// # Examples
///
/// ```
/// use the_bench::{BenchError, Options};
///
/// // Only the gather, on Flex.
/// let options = Options { filters: vec!["gather/".to_owned()], ..Options::quick() };
/// let run = the_bench::run("compute", the_bench::suites::compute, &options)?;
///
/// let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();
/// assert_eq!(names, ["gather/rows"]);
/// # Ok::<(), BenchError>(())
/// ```
pub fn compute(suite: &mut Suite) -> Result<(), BenchError> {
  let compute = device::shared(suite)?;

  suite.note(device::describe(compute));

  kernels::benchmarks(suite, compute)?;
  first::benchmarks(suite, compute)?;
  masks::benchmarks(suite, compute)
}

#[cfg(test)]
mod tests;
