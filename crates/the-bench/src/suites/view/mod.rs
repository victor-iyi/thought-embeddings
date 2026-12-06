//! The `view` suite: the views over THE-IR, each built and then asked for again.
//!
//! | Benchmarks | What one iteration does | The rate counts |
//! |---|---|---|
//! | `epochs/<policy>/build` | builds the epochs of every fixation under one policy: `all`, `first`, `largest`, `concat` | fixations |
//! | `epochs/window/build` | builds the epochs of a fixed window around every fixation's onset | fixations |
//! | `epochs/all/read` | reads every sample of every fixation's epoch through the view, on all cores | bytes of samples read |
//! | `nan/build` | scans every sample of the stream for NaN | bytes of samples |
//! | `masks/build` | builds the masks of the words over the fixation epochs | fixation epochs |
//! | `splits/units+loso/build` | builds the table of sentences that a split places, and the first split over it | sentences |
//! | `splits/<protocol>/build` | builds the split of one protocol, with that table already there | sentences |
//! | `frame/fold` | derives the frame over every fixation, in the first fold of a LOSO split over sentences | fixations |
//! | `fit/zscore/build` | fits a z-score on the training epochs of that frame | bytes of samples read |
//! | `fit/euclidean/build` | fits a Euclidean alignment per subject on every epoch with a role in that fold | bytes of samples read |
//! | `fit/hit` | asks the frame again for the z-score it holds | channels |
//! | `pack/train` | packs every training epoch through the z-score into a reused batch | bytes of samples packed |
//! | `pack/step` | packs one training step of 256 epochs through the z-score into a reused batch | epochs |
//! | `pack/step/euclidean` | the same step through a per-subject Euclidean alignment | epochs |
//! | `resample/build` | resamples every recording from 500 Hz to 250 Hz, for a frame over every fixation | bytes of samples |
//! | `band/build` | the classic bands of every fixation: each sentence's span band-passed, its envelope averaged | bytes of samples |
//! | `band/hit` | asks the frame again for the band power the store holds | fixations |
//! | `band/long` | the classic bands of every trial over one span many blocks long, in a dataset of its own | bytes of samples |
//! | `band/long/half` | the same over a span half as long | bytes of samples |
//! | `legs/serial` | the cohort of twelve subjects: every leg of a fold in turn, from a view with its recordings open | none: read events |
//! | `open/narrowed` | a view narrowed to one task: epochs, masks and a split, built cold | none: recording opens |
//! | `fit/loso-12-folds/cold` | a per-subject fit in each of twelve folds, into a store with no fits | folds |
//! | `fit/loso-12-folds/cold/zscore-subject` | the per-subject z-score of `fit/loso-12-folds/cold`, each subject's sums stored once and shared by the folds | distinct training epochs |
//! | `fit/loso-12-folds/cold/<transform>-pool` | a z-score or an alignment pooled over the training epochs of each of the twelve folds | folds |
//! | `fit/loso-12-folds/cold/<transform>-pool/105-channels` | the same over twelve readers of 40 sentences each, on 105 channels | folds |
//! | `fit/euclidean/build/128-channels` | a per-subject alignment in one fold of a four-subject cohort 128 channels wide, cold | subjects |
//! | `prefetch/36-recordings/slow-tier` | fetches 36 recordings that only the tier holds with `View::prefetch`, then opens them one by one | recordings |
//! | `legs/serial/process` | `legs/serial` in a process of its own, for its CPU time and largest resident size (only in the bench target) | recordings |
//! | `prepare/cold` | the same legs through `View::prepare`, in a process of its own (only in the bench target) | recordings |
//! | `resample/publish-overlap` | a cold frame of the twelve-subject cohort at 250 Hz: each publish overlaps the next build (only in the bench target) | recordings |
//! | `prefetch+fit/slow-tier` | `View::prefetch`, then a cold `View::prepare` of fold 0 with a z-score, in a process of its own (only in the bench target) | recordings |
//! | `*/hit` | asks the same `View` again for a view the store holds | as its build; `nan/hit` counts NaN runs |
//!
//! The protocols are `loso`, `loso-stimulus`, `transfer-task` and `enrollment`.
//!
//! # The dataset
//!
//! The dataset is made up for this suite: subjects who read sentences in two tasks, with a fixation event for every
//! look at a word. It has the shape of the synthetic datasets that the view crate tests on, at a size this suite
//! chooses. A note under the table says how large it was.
//!
//! # What a build starts from
//!
//! A build starts from a store that holds the dataset and none of its views. Set-up removes every view with a
//! garbage collection before each iteration, so each iteration builds, and checks that it did.
//!
//! A build also starts from a `View` whose recordings are open. Set-up asks for the sentence epochs first, which
//! opens them all. So a build row is the work of the view and its publication, which is synced to disk as the store
//! always does. It is not the opening of the recordings: the `ir` suite measures that.
//!
//! What a view is made from is built in set-up too. The masks get their epochs and their NaN scan. A split gets its
//! table of sentences, with one exception: `splits/units+loso/build` builds the table and the split together.
//! Take `splits/loso/build` away from it to read what the table alone costs.
//!
//! # What a hit does
//!
//! A hit asks the same `View` a second time. The store finds the artifact, and the view maps its tables and checks
//! them. Each hit checks that it came back as `Hit` under the same key.
//!
//! # Heap
//!
//! The NaN scan, the fits, packing and resampling read samples. The scan reads the part files in pieces; the others
//! read through memory maps, which are not heap. A fit holds a few chunks of epochs and their sums. `pack/step` reuses
//! its batch, so once the first pack has sized it, a step allocates only its per-epoch bookkeeping. Every other view
//! is made from the tables of events and extents. `band/long` cuts its one span into blocks, so its heap is about one
//! batch of blocks however long the span is: `band/long/half` peaks at about the same.

#[cfg(feature = "fixtures")]
mod baseline;
pub(crate) mod dataset;
mod epochs;
#[cfg(feature = "fixtures")]
mod fit_pool;
#[cfg(feature = "fixtures")]
mod fit_subject;
mod frames;
mod long;
mod masks;
#[cfg(all(feature = "fixtures", not(test)))]
mod prepare;
mod splits;

use self::dataset::Shape;
use crate::error::BenchError;
use crate::suite::Suite;

/// Runs the view suite.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a benchmark fails: the dataset cannot be written, a view cannot be built or read, or
/// a result is not what the benchmark must measure (a build that found its artifact, say).
///
/// # Examples
///
/// ```
/// use the_bench::{BenchError, Options};
///
/// // Only the NaN scan, on the quick dataset: built once, then found again.
/// let options = Options { filters: vec!["nan/".to_owned()], ..Options::quick() };
/// let run = the_bench::run("view", the_bench::suites::view, &options)?;
///
/// let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();
/// assert_eq!(names, ["nan/build", "nan/hit"]);
/// # Ok::<(), BenchError>(())
/// ```
pub fn view(suite: &mut Suite) -> Result<(), BenchError> {
  let shape = suite.sized(Shape::FULL, Shape::QUICK);

  // One dataset for every benchmark, written by whichever runs first.
  let mut readers = None;

  epochs::benchmarks(suite, shape, &mut readers)?;
  masks::benchmarks(suite, shape, &mut readers)?;
  splits::benchmarks(suite, shape, &mut readers)?;
  frames::benchmarks(suite, shape, &mut readers)?;
  long::benchmarks(suite)?;

  #[cfg(feature = "fixtures")]
  baseline::benchmarks(suite)?;

  #[cfg(feature = "fixtures")]
  fit_subject::benchmarks(suite)?;

  #[cfg(feature = "fixtures")]
  fit_pool::benchmarks(suite)?;

  #[cfg(all(feature = "fixtures", not(test)))]
  prepare::benchmarks(suite)?;

  if let Some(readers) = &readers {
    suite.note(readers.note());
  }

  Ok(())
}

#[cfg(test)]
mod tests;
