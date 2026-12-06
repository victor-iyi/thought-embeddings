//! The `corpus` suite: a real dataset, built from its source folder, each build in a child process of its own.
//!
//! | Benchmarks | What the one run does | The rate counts |
//! |---|---|---|
//! | `corpus/<id>/build` | builds the whole dataset into an empty scratch store: every unit parsed, lowered, indexed | bytes of source files |
//! | `corpus/<id>/largest-unit` | builds the dataset's largest unit alone, the same way | bytes of that unit's files |
//! | `corpus/<id>/fit/loso-zscore-subject` | a per-subject z-score of the fixation epochs in every fold of a leave-one-subject-out split over sentences, into a store with the dataset and no fit | folds |
//!
//! It runs only when asked: `cargo bench -p the-bench --bench corpus -- --corpus <id>`, where `<id>` names a
//! dataset that has an adapter. Without `--corpus`, or when the dataset's source folder is missing
//! ([`default_source`]: `$THE_DATA/<id>`, else the workspace's `res/data/<id>`), the suite prints one line saying it
//! skipped, and measures nothing. An id that no adapter implements is an error.
//!
//! Each build runs twice, each time in a child process of its own ([`Suite::bench_process`]): once timed with heap
//! counting off, once counted for its heap. So beside its wall time and its heap the row shows the timed child's max
//! RSS (the most memory it ever had resident, mapped files included) and its CPU time. The engine runs as many units
//! at once as it does by default, and the CPU time is summed over all its threads. One run is not enough to judge a
//! change in time, so a later run shows the change without calling it faster or slower.
//!
//! The largest unit alone shows what one unit costs with no other unit running beside it. The engine starts the
//! largest unit first, so it is also the unit a whole build waits on longest.
//!
//! The fit row builds the dataset once in its child, before the clock, then fits every fold from a view with no fit
//! and no stored sums: the work of the view suite's `fit/loso-12-folds/cold/zscore-subject` on a real dataset.

use std::path::Path;

use std::time::Duration;

use the::adapter::{Adapter, IngestError, Job, Lowering, Native, Source, Unit};
use the::ingest::{Options, build, default_source};
use the::ir::{DatasetCard, DatasetId, EventKind, StreamKind};
use the::store::{FileEntry, GcOptions, Outcome, Producer, Store};
use the::view::{Epoch, Fit, Per, Protocol, Signal, Split, View};

use crate::error::{BenchError, check};
use crate::suite::Suite;

/// The line a run prints when no dataset was asked for.
const NOT_ASKED: &str =
  "corpus: skipped: no dataset was asked for. Run `cargo bench -p the-bench --bench corpus -- --corpus <id>`.";

/// Runs the corpus suite on every dataset named by `--corpus` whose source folder exists: its two builds, then its
/// fits.
///
/// # Errors
///
/// [`BenchError::Ingest`] for an id no adapter implements, and [`BenchError::Child`] or [`BenchError::Benchmark`] if
/// a build fails.
///
/// # Examples
///
/// ```
/// use the_bench::{BenchError, Options};
///
/// // No `--corpus`: nothing is built, and the table is one line that says so.
/// let run = the_bench::run("corpus", the_bench::suites::corpus, &Options::quick())?;
///
/// assert!(run.report.measurements.is_empty());
/// assert!(run.table().starts_with("corpus: skipped"));
/// # Ok::<(), BenchError>(())
/// ```
pub fn corpus(suite: &mut Suite) -> Result<(), BenchError> {
  corpus_from(suite, default_source)
}

/// [`corpus`], with `locate` saying where each dataset's source folder is.
///
/// # Errors
///
/// As [`corpus`].
fn corpus_from(
  suite: &mut Suite,
  locate: impl Fn(&str) -> Result<std::path::PathBuf, IngestError>,
) -> Result<(), BenchError> {
  let ids = suite.options().corpus.clone();

  if ids.is_empty() {
    suite.note(NOT_ASKED);

    return Ok(());
  }

  for id in &ids {
    // An id no adapter implements is a mistake on the command line, not a dataset that is missing.
    let adapter = the::data::adapter(id)?;

    match locate(id) {
      Ok(source) => {
        dataset(suite, adapter, &source)?;
        fits(suite, adapter, &source)?;
      }
      Err(error) => suite.note(format!("corpus: {id}: skipped: {error}")),
    }
  }

  Ok(())
}

/// Adds the benchmarks of one dataset: `corpus/<id>/build` and `corpus/<id>/largest-unit`, each in a child process.
///
/// `adapter` reads the dataset in `source`. The corpus suite calls this for each real dataset it was asked for; a
/// test can call it on a small synthetic one.
///
/// # Errors
///
/// [`BenchError::Child`] if a child fails or does not report, and [`BenchError::Benchmark`] if a build fails or does
/// not do all of its work.
///
/// # Examples
///
/// ```no_run
/// use the_bench::{BenchError, Suite};
///
/// // A suite of one real dataset, wherever its source folder is: the first that has an adapter.
/// fn first(suite: &mut Suite) -> Result<(), BenchError> {
///   let id = the::data::IMPLEMENTED[0];
///   let source = the::ingest::default_source(id)?;
///
///   the_bench::suites::corpus::dataset(suite, the::data::adapter(id)?, &source)
/// }
///
/// the_bench::main!(first);
/// ```
pub fn dataset(suite: &mut Suite, adapter: &dyn Adapter, source: &Path) -> Result<(), BenchError> {
  let id = adapter.id();
  let beside = suite.options().hash_beside_parse;

  suite.bench_process(&format!("corpus/{id}/build"), |b| {
    build_once(b, adapter, source, beside)
  })?;

  suite.bench_process(&format!("corpus/{id}/largest-unit"), |b| {
    build_once(b, &Largest(adapter), source, beside)
  })
}

/// Adds `corpus/<id>/fit/loso-zscore-subject` for the dataset `adapter` reads in `source`, in a child process.
///
/// The row needs fixation events with neural samples (`neural.fixation`): on a dataset without them the view refuses
/// the epochs and the row fails, naming that capability.
///
/// # Errors
///
/// [`BenchError::Child`] if the child fails or does not report.
fn fits(suite: &mut Suite, adapter: &dyn Adapter, source: &Path) -> Result<(), BenchError> {
  let id = adapter.id();

  suite.bench_process(&format!("corpus/{id}/fit/loso-zscore-subject"), |b| {
    fit_folds(b, adapter, source)
  })
}

/// Builds the dataset `adapter` finds in `source` into a scratch store before the clock, then fits a per-subject
/// z-score in every fold of a leave-one-subject-out split, from a view with no fit and no stored sums.
///
/// # Errors
///
/// The engine's or the view's error, or [`BenchError::Benchmark`] if the dataset has no fixation epochs or a fit was
/// found rather than computed.
fn fit_folds(b: &mut crate::Bencher<'_>, adapter: &dyn Adapter, source: &Path) -> Result<(), BenchError> {
  let store = b.scratch_store()?;
  let id = adapter.id();

  build(&store, adapter, source, &Options::default())?;

  let per_subject = Fit::zscore().per_of(Per::Subject);
  let folds = Legs::cold(&store, id)?.splits.folds().len();

  check(folds > 1, "the dataset splits into folds")?;
  b.throughput_items(folds as u64);

  b.try_iter_with_setup(
    || Legs::cold(&store, id),
    |legs| {
      for fold in 0..folds {
        let fitted = legs
          .frame
          .clone()
          .fold(&legs.masks, &legs.splits, fold)?
          .fit(&per_subject)?;

        check(fitted.outcome() == Outcome::Created, "each fold's fit is computed")?;
      }

      Ok(legs)
    },
  )
}

/// What every fold's fit starts from: the fixation epochs of the dataset's neural stream, their sentence masks, a
/// leave-one-subject-out split over sentences, and the frame.
struct Legs {
  /// The masks of the sentences over the epochs.
  masks: the::view::Masks,
  /// The split.
  splits: the::view::Splits,
  /// The frame over every epoch.
  frame: the::view::Frame,
}

impl Legs {
  /// The legs of the dataset pinned as `id`, after every view of `store` is removed, so no fit and no sum is left.
  ///
  /// # Errors
  ///
  /// The store's or the view's error, and [`BenchError::Benchmark`] if the dataset has no fixation epochs.
  fn cold(store: &Store, id: &str) -> Result<Self, BenchError> {
    // No pin reaches a view, so a collection that spares nothing for its age leaves only the dataset.
    store.gc(GcOptions {
      apply: true,
      min_age: Duration::ZERO,
      ..GcOptions::default()
    })?;

    let view = View::open(store, id)?;
    let stream = view.stream(StreamKind::Neural)?.to_owned();
    let epochs = view.epochs(&Epoch::new(EventKind::Fixation, stream))?;

    check(!epochs.is_empty(), "the dataset has fixation epochs")?;

    let masks = view.masks(&epochs, EventKind::Sentence)?;
    let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
    let frame = view.frame(&epochs, &Signal::default())?;

    Ok(Self { masks, splits, frame })
  }
}

// Runs in the child only: everything the build needs is made here, so the parent never holds it.
/// Builds the dataset `adapter` finds in `source` into an empty scratch store, once, and checks that it did all of
/// its work; `beside` hashes a source beside a parse that reads by address.
///
/// # Errors
///
/// The engine's error, or [`BenchError::Benchmark`] if a unit was found rather than built.
fn build_once(
  b: &mut crate::Bencher<'_>,
  adapter: &dyn Adapter,
  source: &Path,
  beside: bool,
) -> Result<(), BenchError> {
  let found = adapter.discover(source)?;
  let (units, bytes) = (found.len(), found.iter().map(|unit| unit.bytes).sum());

  let store = b.scratch_store()?;
  let options = Options::default().with_hash_beside_parse(beside);

  b.throughput_bytes(bytes);

  b.try_iter(|| {
    let built = build(&store, adapter, source, &options)?;

    check(
      built.lowered() == units && built.outcome == Outcome::Created,
      "every unit is lowered into an empty store, and a new index is made",
    )?;

    Ok(built)
  })
}

// The engine starts the largest unit first, so this is the unit a build waits on longest.
/// A dataset's adapter that finds only the largest of its units: the most bytes, then the first name.
struct Largest<'a>(&'a dyn Adapter);

impl Adapter for Largest<'_> {
  fn id(&self) -> &'static DatasetId {
    self.0.id()
  }

  fn card(&self) -> DatasetCard {
    self.0.card()
  }

  fn expected(&self) -> &'static str {
    self.0.expected()
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    Ok(largest(self.0.discover(root)?).into_iter().collect())
  }

  fn native(&self) -> Option<&dyn Native> {
    self.0.native()
  }

  fn lowering(&self) -> Producer {
    self.0.lowering()
  }

  fn lowering_params(&self) -> serde_json::Value {
    self.0.lowering_params()
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    self.0.lower(input, sources, dir, job)
  }
}

/// The unit with the most bytes; of several, the one whose name sorts first.
fn largest(units: Vec<Unit>) -> Option<Unit> {
  units
    .into_iter()
    .max_by(|a, b| a.bytes.cmp(&b.bytes).then_with(|| b.name.cmp(&a.name)))
}

#[cfg(test)]
mod tests {
  use std::path::PathBuf;

  use super::*;
  use crate::options::Options as RunOptions;
  use crate::run::Home;
  use crate::testing::TestResult;

  /// A unit called `name` of `bytes` bytes.
  fn unit(name: &str, bytes: u64) -> Unit {
    Unit {
      name: name.to_owned(),
      subject: name.to_owned(),
      session: None,
      task: None,
      files: vec![name.to_owned()],
      bytes,
    }
  }

  /// A source folder that is never there.
  fn nowhere(id: &str) -> Result<PathBuf, IngestError> {
    Err(IngestError::UnknownDataset {
      dataset: id.to_owned(),
      implemented: &[],
    })
  }

  #[test]
  fn the_largest_unit_is_the_one_with_most_bytes_and_ties_go_to_the_first_name() {
    let picked = largest(vec![unit("b", 5), unit("c", 9), unit("a", 9), unit("d", 1)]);

    assert_eq!(picked.map(|unit| unit.name), Some("a".to_owned()));
    assert_eq!(largest(Vec::new()).map(|unit| unit.name), None);
  }

  #[test]
  fn without_corpus_the_suite_prints_one_line_and_measures_nothing() -> TestResult {
    let (_root, store) = crate::testing::store()?;
    let run = crate::run_in(&Home::in_store(store), "corpus", corpus, &RunOptions::quick())?;

    assert_eq!(run.report.measurements, []);
    assert_eq!(run.notes, [NOT_ASKED]);
    assert_eq!(run.table(), format!("{NOT_ASKED}\n"));

    Ok(())
  }

  #[test]
  fn a_dataset_whose_source_folder_is_missing_is_skipped_with_one_line() -> TestResult {
    let (_root, store) = crate::testing::store()?;

    let id = the::data::IMPLEMENTED[0];

    let options = RunOptions {
      corpus: vec![id.to_owned()],
      ..RunOptions::quick()
    };

    let run = crate::run_in(
      &Home::in_store(store),
      "corpus",
      |suite| corpus_from(suite, nowhere),
      &options,
    )?;

    assert_eq!(run.report.measurements, []);
    assert_eq!(run.notes.len(), 1);
    assert!(
      run.notes[0].starts_with(&format!("corpus: {id}: skipped: ")),
      "{:?}",
      run.notes
    );
    assert_eq!(run.table().lines().count(), 1, "{}", run.table());

    Ok(())
  }

  #[test]
  fn a_dataset_no_adapter_implements_is_an_error_not_a_skip() -> TestResult {
    let (_root, store) = crate::testing::store()?;

    let options = RunOptions {
      corpus: vec!["no-such-dataset".to_owned()],
      ..RunOptions::quick()
    };

    let failed = crate::run_in(
      &Home::in_store(store),
      "corpus",
      |suite| corpus_from(suite, nowhere),
      &options,
    );

    assert!(
      matches!(failed, Err(BenchError::Ingest(IngestError::UnknownDataset { .. }))),
      "{failed:?}"
    );

    Ok(())
  }
}
