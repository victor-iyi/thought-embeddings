//! The `nn` suite: the thought encoder a stage at a time, and one whole training step of it and of the windowed model.
//!
//! | Benchmarks | What one iteration does | The rate counts |
//! |---|---|---|
//! | `stage/<stage>/forward` | runs one stage forward over every tile (or the readings) of a step, then waits for the device | multiply-adds of the stage |
//! | `stage/<stage>/backward` | runs that stage forward, then backward from the sum of its output, then waits | three times its multiply-adds |
//! | `encoder/step` | one training step of the encoder: forward, backward from the sum of the sentence vectors, a wait | three times the forward multiply-adds |
//! | `windowed/step` | the windowed model's step, on fixed windows | readings |
//! | `cost/closed-form` | evaluates the closed forms over the step's exact and padded lengths | windows and readings |
//! | `forward/uploads-per-batch` | one encoder forward over the step, its shapes seen before; `ops` counts tables uploaded | |
//! | `forward/uploads-per-batch/unheld` | the same forward with every constant table built at its use | |
//! | `build/fresh`, `build/fresh/round-trip` | `Model::build`, then `named`; or then `to_bpk` and `from_bpk` | |
//! | `load/held-out`, `load/held-out/filled` | `init::skeleton`, or `Model::build`, then `from_bpk` of the step's model | |
//!
//! The stages are `fit` (forward only: it has no weights), `projection`, `stem`, `temporal-attention`,
//! `temporal-feed-forward`, `temporal-stack`, `pool`, `word-stack` and `head`. The stack is the encoder's own
//! temporal stack with its dropout. The two rows before it run the same blocks' own attention half and feed-forward
//! half, each through every layer, so they say what the halves of the real block cost.
//!
//! # The lengths
//!
//! A full run builds a step of 64 readings. With `--corpus ID`, their word counts and each word's window are the
//! built dataset's own, as the default recipe frames it, read from the store the run uses. Without it they come from
//! a synthetic histogram whose quantiles run from 51 to 770 samples a window (median 121) and from 1 to 37 words a
//! reading (median 11). The windows are grouped into tiles by the default ladder's token class, as the feed groups
//! them. A note under the table
//! says which lengths were used. A quick run uses a few windows and an encoder of a few thousand parameters, whatever
//! `--corpus` names.
//!
//! # Where the time goes
//!
//! Every row is closed by a device wait, so on a GPU it is the device's time and not the time to queue the work.
//! The dropout masks are the host's, uploaded with the batch, and the `encoder/step` row checks that no site had to
//! build its mask on the device. A backward row is a forward and a backward pass together: read the backward pass
//! from the difference of the two rows.
//!
//! The closed forms are printed in the notes: the parameters module by module, one step's multiply-adds as it needs
//! them and as the device runs them, and what each stage row counts. The rate column of each stage row is then
//! multiply-adds a second.

mod constants;
mod corpus;
mod lengths;
mod stages;
pub(crate) mod step;
mod whole;

pub(crate) use self::lengths::Workload;
use self::stages::Context;
use self::step::{Prepared, Sizes};
use the::store::Store;

use super::compute::device;
use crate::error::BenchError;
use crate::suite::Suite;

/// Readings in a full run's step.
const READINGS: usize = 64;

/// Runs the nn suite.
///
/// # Errors
///
/// [`BenchError::Other`] when the device does not resolve or a model cannot be made, and [`BenchError::Benchmark`]
/// if a benchmark fails.
///
/// # Examples
///
/// ```
/// use the_bench::{BenchError, Options};
///
/// // Only the closed forms, on the quick step.
/// let options = Options { filters: vec!["cost/".to_owned()], ..Options::quick() };
/// let run = the_bench::run("nn", the_bench::suites::nn, &options)?;
///
/// let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();
/// assert_eq!(names, ["cost/closed-form"]);
/// # Ok::<(), BenchError>(())
/// ```
pub fn nn(suite: &mut Suite) -> Result<(), BenchError> {
  let quick = suite.quick();
  let compute = device::shared(suite)?;
  let sizes = Sizes::of(quick);
  let (workload, origin) = lengths(suite, &sizes)?;

  // One step for every benchmark, made by whichever runs first.
  let mut context = None;
  let make = || Context::make(Prepared::make(compute, sizes.clone(), workload.clone(), true)?);

  stages::benchmarks(suite, &mut context, &make, compute)?;
  whole::benchmarks(suite, &mut context, &make, compute, &workload)?;
  constants::benchmarks(suite, &mut context, &make, compute)?;

  if let Some(context) = &context {
    suite.note(device::describe(compute));
    suite.note(workload.describe(&origin));
    suite.note(format!(
      "step: {} tiles of up to {} windows, {} readings of {} slots",
      context.step.layout.tiles.len(),
      context.step.sizes.tile_cap,
      context.step.layout.rows,
      context.step.layout.words
    ));
  }

  Ok(())
}

/// The lengths of the step and where they came from: a few short windows for a quick run, the first `--corpus`
/// dataset's own for a full run that names one, else the histogram.
///
/// # Errors
///
/// [`BenchError::Store`] if the store cannot be found or opened, [`BenchError::Other`] if there is no store to read
/// the dataset from, and what [`corpus::workload`] returns.
fn lengths(suite: &mut Suite, sizes: &Sizes) -> Result<(Workload, String), BenchError> {
  let named = suite.options().corpus.clone();

  if suite.quick() {
    if !named.is_empty() {
      suite.note("lengths: a quick run does not read --corpus");
    }

    return Ok((Workload::tiny(), "a few short windows, for a quick run".to_owned()));
  }

  let Some(dataset) = named.first() else {
    return Ok((Workload::histogram(READINGS), Workload::histogram_origin()));
  };

  if named.len() > 1 {
    suite.note(format!("lengths: only the first --corpus dataset is read, {dataset}"));
  }

  let root = the::store::default_root()?;

  if !root.is_dir() {
    return Err(BenchError::other(format!(
      "--corpus {dataset}: there is no store at {} to read it from; build it there first",
      root.display()
    )));
  }

  corpus_lengths(&Store::open(root)?, dataset, sizes)
}

/// The lengths of `dataset` in `store` for a step at `sizes`, and where they came from.
///
/// # Errors
///
/// What [`corpus::workload`] returns.
fn corpus_lengths(store: &Store, dataset: &str, sizes: &Sizes) -> Result<(Workload, String), BenchError> {
  // A token is four samples, as the ladder counts them, and a window past the encoder's tokens is refused by a run.
  let longest = sizes.config.max_tokens.saturating_mul(4);
  let (workload, cut) = corpus::workload(store, dataset, READINGS, longest)?;

  Ok((
    workload,
    format!("{dataset}, as the default recipe frames it, {cut} windows cut to {longest} samples"),
  ))
}

#[cfg(test)]
mod tests;
