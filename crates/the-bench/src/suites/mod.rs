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
use crate::error::BenchError;
use crate::run::SuiteFn;

/// The suites that need the `fixtures` feature: they use test writers or test helpers.
pub const FIXTURES: &[&str] = &["formats", "data", "feed", "train", "runs", "net", "dash", "journey"];

/// Every suite of this build, by name. Without the `fixtures` feature the suites of [`FIXTURES`] are left out.
pub const ALL: &[(&str, SuiteFn)] = &[
  ("store", store),
  ("io", io),
  #[cfg(feature = "fixtures")]
  ("formats", formats),
  ("ir", ir),
  ("ingest", ingest),
  #[cfg(feature = "fixtures")]
  ("data", data),
  ("view", view),
  ("verdict", verdict),
  ("corpus", corpus),
  ("compute", compute),
  ("nn", nn),
  #[cfg(feature = "fixtures")]
  ("feed", feed),
  #[cfg(feature = "fixtures")]
  ("train", train),
  ("weights", weights),
  #[cfg(feature = "fixtures")]
  ("runs", runs),
  #[cfg(feature = "fixtures")]
  ("net", net),
  #[cfg(feature = "fixtures")]
  ("dash", dash),
  #[cfg(feature = "fixtures")]
  ("journey", journey),
  ("text", text),
];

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
  fn suites_are_listed_once_under_the_name_of_their_function() {
    let names: std::collections::HashSet<&str> = ALL.iter().map(|(name, _)| *name).collect();

    assert_eq!(names.len(), ALL.len());

    for name in [
      "store", "io", "ir", "ingest", "view", "verdict", "corpus", "compute", "nn", "weights", "text",
    ] {
      assert!(names.contains(name), "{name}");
    }

    // The suites that use test writers or helpers come and go with the feature that builds them.
    for name in FIXTURES {
      assert_eq!(names.contains(name), cfg!(feature = "fixtures"), "{name}");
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

    for (name, suite) in ALL {
      let run = crate::run_in(&home, name, suite, &Options::quick())?;
      let measured = &run.report.measurements;

      // Without `--corpus` the corpus suite measures nothing on purpose; its own tests cover that.
      assert_eq!(
        measured.is_empty(),
        EMPTY.contains(name),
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
