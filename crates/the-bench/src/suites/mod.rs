//! The suites: one function per area of the system.
//!
//! A suite reaches the system only through the facade's public API (`the::store`, `the::ir`, ...), as any other user
//! would. It builds its inputs itself from synthetic, deterministic data, and makes them tiny in quick mode. Its
//! benchmarks are named `area/thing/variant`; a name describes the full run, whatever quick mode shrinks.
//!
//! Each suite has a bench target of one line in `benches/`, so `cargo bench -p the-bench --bench store` runs one.
//!
//! | Suite | What it measures |
//! |---|---|
//! | [`store`](mod@store) | the content-addressed store: hashing, publishing, verifying, file writers, upkeep |
//! | [`io`](mod@io) | the async runtime and its bridges: first use, `block_on`, `compute`, `ordered`, `Flight`, a lane, permits |
//! | [`formats`](mod@formats) | the readers of source formats: MAT v5, MAT v7.3, HDF5 datasets, sample conversion |
//! | [`ir`](mod@ir) | THE-IR: writing, opening and reading a recording, the dataset index, the text table |
//! | [`ingest`](mod@ingest) | the engine on a whole dataset: a first build, a rerun that does nothing, a verify |
//! | [`data`](mod@data) | the dataset adapters, a stage at a time: the parse, the lowering, the digest |
//! | [`view`](mod@view) | the views over THE-IR: epochs under every policy, the NaN scan, masks, splits; built and hit |
//! | [`verdict`](mod@verdict) | scoring and floors at ZuCo scale: the blocked cosine against a plain loop, the tie kernel, the bootstrap, a floor from the store |
//! | [`corpus`](mod@corpus) | a real dataset built from its source folder, in a child process; only with `--corpus <id>` |
//! | [`compute`](mod@compute) | what a device can do and what warm-up costs |
//! | [`nn`](mod@nn) | the models, a stage at a time, and their cost |
//! | [`feed`](mod@feed) | whether the device ever waits for a batch |
//! | [`train`](mod@train) | a training step composed of parts against one written directly, GradCache, slots, resume |
//! | [`weights`](mod@weights) | the cost of every weight format, written and read |
//! | [`runs`](mod@runs) | the journal, segments, the reader and retention |
//! | [`net`](mod@net) | downloads: connections, requests and bytes of a fetch, a resume, a cancel, the Hub's fetch, pin and add |
//! | [`dash`](mod@dash) | the dashboard server: a run page, the live strip, a snapshot, a backfilled stream, idle connections |
//! | [`journey`](mod@journey) | the paths a user takes today, in series: obtain, follow, tabs, a matrix |
//! | [`text`](mod@text) | tokenising, the BERT forward pass on a tiny fixture, and building targets |

pub mod compute;
pub mod corpus;
#[cfg(all(test, feature = "fixtures"))]
mod counts;
#[cfg(feature = "fixtures")]
pub mod dash;
#[cfg(feature = "fixtures")]
pub mod data;
#[cfg(feature = "fixtures")]
pub mod feed;
#[cfg(feature = "fixtures")]
pub mod formats;
pub mod ingest;
pub mod io;
pub mod ir;
#[cfg(feature = "fixtures")]
pub mod journey;
#[cfg(feature = "fixtures")]
pub mod net;
pub mod nn;
#[cfg(test)]
mod probe;
#[cfg(feature = "fixtures")]
mod reads;
#[cfg(feature = "fixtures")]
pub mod runs;
mod script;
mod signal;
#[cfg(feature = "fixtures")]
mod slow;
pub mod store;
mod synthetic;
pub mod text;
#[cfg(feature = "fixtures")]
pub mod train;
pub mod verdict;
pub mod view;
pub mod weights;

pub use self::compute::compute;
pub use self::corpus::corpus;
#[cfg(feature = "fixtures")]
pub use self::dash::dash;
#[cfg(feature = "fixtures")]
pub use self::data::data;
#[cfg(feature = "fixtures")]
pub use self::feed::feed;
#[cfg(feature = "fixtures")]
pub use self::formats::formats;
pub use self::ingest::ingest;
pub use self::io::io;
pub use self::ir::ir;
#[cfg(feature = "fixtures")]
pub use self::journey::journey;
#[cfg(feature = "fixtures")]
pub use self::net::net;
pub use self::nn::nn;
#[cfg(feature = "fixtures")]
pub use self::runs::runs;
pub use self::store::store;
pub use self::text::text;
#[cfg(feature = "fixtures")]
pub use self::train::train;
pub use self::verdict::verdict;
pub use self::view::view;
pub use self::weights::weights;
use the_store::Closed;

use crate::error::BenchError;
use crate::run::SuiteFn;

/// A suite, by the name its bench target, its report and `the bench --suite` give it.
///
/// Every suite has a name in every build; [`SuiteName::run`] says whether this build has its function, since the
/// suites that use test writers or test helpers sit behind the `fixtures` feature.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Closed)]
#[closed(rename_all = "snake_case", kind = "suite")]
pub enum SuiteName {
  /// [`store`](mod@store).
  Store,
  /// [`io`](mod@io).
  Io,
  /// `formats`: needs the `fixtures` feature.
  Formats,
  /// [`ir`](mod@ir).
  Ir,
  /// [`ingest`](mod@ingest).
  Ingest,
  /// `data`: needs the `fixtures` feature.
  Data,
  /// [`view`](mod@view).
  View,
  /// [`verdict`](mod@verdict).
  Verdict,
  /// [`corpus`](mod@corpus): builds a real dataset in child processes of its own bench target.
  Corpus,
  /// [`compute`](mod@compute).
  Compute,
  /// [`nn`](mod@nn).
  Nn,
  /// `feed`: needs the `fixtures` feature.
  Feed,
  /// `train`: needs the `fixtures` feature.
  Train,
  /// [`weights`](mod@weights).
  Weights,
  /// `runs`: needs the `fixtures` feature.
  Runs,
  /// `net`: needs the `fixtures` feature.
  Net,
  /// `dash`: needs the `fixtures` feature.
  Dash,
  /// `journey`: needs the `fixtures` feature.
  Journey,
  /// [`text`](mod@text).
  Text,
}

impl SuiteName {
  /// Whether the suite uses test writers or test helpers, and so exists only in a build with the `fixtures` feature.
  #[must_use]
  pub const fn needs_fixtures(self) -> bool {
    matches!(
      self,
      Self::Formats | Self::Data | Self::Feed | Self::Train | Self::Runs | Self::Net | Self::Dash | Self::Journey
    )
  }

  /// The suite's function, or `None` when this build leaves it out (see [`SuiteName::needs_fixtures`]).
  #[must_use]
  pub const fn run(self) -> Option<SuiteFn> {
    Some(match self {
      Self::Store => store,
      Self::Io => io,
      Self::Ir => ir,
      Self::Ingest => ingest,
      Self::View => view,
      Self::Verdict => verdict,
      Self::Corpus => corpus,
      Self::Compute => compute,
      Self::Nn => nn,
      Self::Weights => weights,
      Self::Text => text,
      #[cfg(feature = "fixtures")]
      Self::Formats => formats,
      #[cfg(feature = "fixtures")]
      Self::Data => data,
      #[cfg(feature = "fixtures")]
      Self::Feed => feed,
      #[cfg(feature = "fixtures")]
      Self::Train => train,
      #[cfg(feature = "fixtures")]
      Self::Runs => runs,
      #[cfg(feature = "fixtures")]
      Self::Net => net,
      #[cfg(feature = "fixtures")]
      Self::Dash => dash,
      #[cfg(feature = "fixtures")]
      Self::Journey => journey,
      #[cfg(not(feature = "fixtures"))]
      Self::Formats | Self::Data | Self::Feed | Self::Train | Self::Runs | Self::Net | Self::Dash | Self::Journey => {
        return None;
      }
    })
  }
}

/// Every suite this build has, with its function, in [`SuiteName::ALL`]'s order.
pub fn built() -> impl Iterator<Item = (SuiteName, SuiteFn)> {
  SuiteName::ALL
    .into_iter()
    .filter_map(|name| name.run().map(|run| (name, run)))
}

// A filtered-out benchmark never runs its closure, so an input made inside the closure costs nothing then. An input
// that several benchmarks share is made by the first of them that runs, and kept for the rest.
/// The value in `slot`, made by `make` if this is the first benchmark to need it.
///
/// # Errors
///
/// `make`'s own error; the slot then stays empty.
pub(crate) fn lazily<T>(slot: &mut Option<T>, make: impl FnOnce() -> Result<T, BenchError>) -> Result<&T, BenchError> {
  Ok(match slot {
    Some(value) => value,
    empty => empty.insert(make()?),
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::options::Options;
  use crate::run::Home;
  use crate::testing::TestResult;

  #[test]
  fn a_shared_input_is_made_once_and_only_when_asked_for() -> TestResult {
    let mut slot = None;
    let mut made = 0;

    for _ in 0..3 {
      let value = lazily(&mut slot, || {
        made += 1;

        Ok(vec![1_u8, 2, 3])
      })?;

      assert_eq!(value, &[1, 2, 3]);
    }

    assert_eq!(made, 1);

    let mut failing: Option<u8> = None;
    assert!(lazily(&mut failing, || Err(BenchError::NoScratch)).is_err());
    assert_eq!(failing, None, "a failed input is tried again by the next benchmark");

    Ok(())
  }

  #[test]
  fn every_suite_keeps_its_name_and_is_built_unless_it_needs_the_fixtures() {
    // The names are what reports were saved under and what bench targets are called; they never change.
    assert_eq!(
      SuiteName::NAMES,
      [
        "store", "io", "formats", "ir", "ingest", "data", "view", "verdict", "corpus", "compute", "nn", "feed",
        "train", "weights", "runs", "net", "dash", "journey", "text",
      ]
    );

    for name in SuiteName::ALL {
      assert_eq!(
        name.run().is_some(),
        !name.needs_fixtures() || cfg!(feature = "fixtures"),
        "{name}"
      );
    }
  }

  // The smoke run of the bench targets covers this too; here it runs under `cargo test` with the workspace's tests.
  #[test]
  fn every_suite_runs_in_quick_mode_and_names_each_benchmark_once() -> TestResult {
    // The suites that measure nothing here, and no other: the corpus suite without `--corpus`, and the suites that
    // are registered before their benchmarks are written. A suite that gains a benchmark fails below until its name
    // leaves this list.
    const EMPTY: &[&str] = &["corpus"];

    let (_root, store) = crate::testing::store()?;
    let home = Home::in_store(store);

    for (suite, run) in built() {
      let name = suite.name();
      let run = crate::run_in(&home, name, run, &Options::quick())?;
      let measured = &run.report.measurements;

      // Without `--corpus` the corpus suite measures nothing on purpose; its own tests cover that.
      assert_eq!(
        measured.is_empty(),
        EMPTY.contains(&name),
        "{name}: a suite measures nothing exactly when `EMPTY` names it"
      );

      assert!(
        measured.iter().all(|m| m.time.samples == 1 && m.iterations == 1),
        "{name}"
      );

      assert!(
        measured.iter().all(|m| m.name.split('/').count() >= 2),
        "{name}: names are area/thing"
      );
    }

    Ok(())
  }
}
