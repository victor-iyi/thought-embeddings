//! The `feed` suite: whether the device ever waits for a batch: planning, packing, the ladder and a whole step.
//!
//! | Benchmarks | What one iteration does | The rate counts |
//! |---|---|---|
//! | `plan/epoch` | the feed's worker plans every step of one epoch (tiles by ladder shape, word places, loss masks), packing nothing | steps |
//! | `pack/tiles` | packs the tiles of a few steps from the frame, as the stream feed's worker does | bytes of samples |
//! | `step/resident` | a few whole steps with the samples gathered from an arena on the device | steps |
//! | `step/stream` | the same steps with each tile packed on the host and uploaded | steps |
//! | `ladder/pow2` | the same, the window count of a tile rounded up to a power of two | steps |
//! | `ladder/step64` | the same, rounded up to a multiple of 64 | steps |
//! | `step/masks-host` | the same, dropout masks drawn on the host and uploaded with the batch | steps |
//! | `step/masks-device` | the same, masks drawn on the device | steps |
//! | `side-table/uploads-per-step` | one epoch of steps as the step thread receives them, each step's integer tables in one side table | none: uploads a step |
//! | `gradcache/pack-on-worker` | one epoch of chunked steps, the chunks packed on the feed's worker; the step thread's share | none: time |
//! | `windowed/step-thread` | one epoch of the windowed model's steps on fixated words from a fresh feed: each plan and its fixed windows, laid out on the worker, uploaded; the step thread's share | steps |
//!
//! A step is the feed's next batch, the encoder forward from it, a backward pass from the sum of the sentence
//! vectors and a wait for the device: the work between two optimiser updates, without the update.
//!
//! # The pairs
//!
//! Three of the open questions are pairs of rows here: resident or stream, powers of two or multiples of 64, masks
//! on the host or on the device (the fourth, composed or direct, is the `train` suite's). Before either row of a pair
//! is timed, the first step of each side runs through one model and the two sentence vectors must agree (to the bound
//! the note under the table prints), so the rows are timings of the same result. A pair never changes a default: when
//! the other side is faster, a note prints the `[exec]` line a machine sets, and nothing else changes. `ladder/*` also
//! prints the waste factor of each ladder: the padded samples a step's tiles hold over the samples its windows have,
//! which is the stem's padded multiply-adds over its exact ones and a proxy for the layers after it. Each pair's check
//! is also a unit test of its own.
//!
//! # The dataset
//!
//! The readers of the `view` suite, written for this suite and sized so that an epoch is about eight steps, in one
//! fold of a leave-one-subject-out split. Its windows are short and all of one token class, so only the window count
//! of a tile moves between steps; real lengths come from a built dataset, which the `nn` suite reads with
//! `--corpus`. A quick run uses a handful of short sentences and the demo recipe's tiny encoder on Flex.
//! `windowed/*` reads fixated words instead: the reading cohort of the view's test fixtures, under the windowed recipe
//! of the training crate's test helpers.

mod pairs;
mod planning;
pub(crate) mod rig;
mod side;
mod windowed;

use crate::error::BenchError;
use crate::suite::Suite;
use crate::suites::compute::device;

use self::rig::LazyRig;

/// Runs the feed suite.
///
/// # Errors
///
/// [`BenchError::Other`] when the device does not resolve or the dataset cannot be made, [`BenchError::Benchmark`] if
/// a benchmark fails, or if the two sides of a pair give different results.
///
/// # Examples
///
/// ```
/// use the_bench::{BenchError, Options};
///
/// // Only the planning of an epoch, on the quick dataset.
/// let options = Options { filters: vec!["plan/".to_owned()], ..Options::quick() };
/// let run = the_bench::run("feed", the_bench::suites::feed, &options)?;
///
/// let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();
/// assert_eq!(names, ["plan/epoch"]);
/// # Ok::<(), BenchError>(())
/// ```
pub fn feed(suite: &mut Suite) -> Result<(), BenchError> {
  let compute = device::shared(suite)?;
  let mut lazy = LazyRig::new(compute, suite.quick());

  planning::benchmarks(suite, &mut lazy)?;
  pairs::benchmarks(suite, &mut lazy)?;
  pairs::waste(suite, lazy.built())?;
  side::benchmarks(suite, &mut lazy)?;
  windowed::benchmarks(suite)?;

  if let Some(rig) = lazy.built() {
    if !suite.options().corpus.is_empty() {
      suite.note(
        "feed: --corpus is not read here; the dataset is synthetic (the `nn` suite reads a built dataset's lengths)",
      );
    }

    suite.note(device::describe(compute));
    suite.note(format!(
      "feed: {} subjects of {} sentences in two tasks, {} channels; the recipe is {}",
      rig.shape.subjects,
      rig.shape.sentences,
      rig.shape.channels,
      if rig.quick {
        "the demo's, at its tiny sizes"
      } else {
        "the default"
      }
    ));
  }

  Ok(())
}
