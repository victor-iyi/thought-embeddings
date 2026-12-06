//! The background publisher: many small creates on a store with a tier behind it, uploading in the background.
//!
//! The workload is the one of `tier/create-many/16` (small creates in a row, a folder behind the counting slow tier),
//! with `Store::with_publisher(Publisher::default())` on the handle. One row ends when the last create returns (the
//! caller's wait), the other when the flush that follows returns. Each row hands the probe's count to the harness
//! as its `ops`.

use the::store::testing::tier::Probe;
use the::store::{Cancel, Determinism, Outcome, Publisher, Recipe, Store};

use super::{producer, window};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::slow::{TIER_LATENCY, with_slow_tier};

/// Small artifacts each row makes in a row, as `tier/create-many/16` does.
const MANY: usize = 16;

/// The same in a quick run, as `tier/create-many` does.
const QUICK_MANY: usize = 4;

/// Bytes in the one file of each small artifact, as `tier/create-many` writes.
const SMALL_BYTES: usize = 256;

/// The recipe of small artifact `turn` of the row `label`.
fn recipe(label: &str, turn: usize) -> Result<Recipe, BenchError> {
  Ok(Recipe::new("bench.tier", producer()).params(&serde_json::json!({ "label": label, "turn": turn }))?)
}

/// A store whose uploads may still be queued: dropping it, outside the timed routine, waits for them, so one
/// iteration's uploads never run into the next one's set-up.
struct Flushing(Store);

impl Drop for Flushing {
  fn drop(&mut self) {
    // A failure here is the tier's, and the next iteration starts on fresh folders.
    let _ = self.0.flush_uploads(&Cancel::new());
  }
}

/// The publisher rows of the store suite.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a store or tier call fails, or a result is not the one a row must measure.
pub(super) fn benchmarks(suite: &mut Suite, buffer: &[u8]) -> Result<(), BenchError> {
  let many = suite.sized(MANY, QUICK_MANY);
  let latency = suite.sized(TIER_LATENCY, std::time::Duration::ZERO);

  create_many(suite, buffer, many, latency, false)?;
  create_many(suite, buffer, many, latency, true)
}

/// `tier/create-many/16/publisher-on` (`flush` false: the caller's wait) and `.../publisher-on+flush` (`flush`
/// true: until every upload is on the tier).
fn create_many(
  suite: &mut Suite,
  buffer: &[u8],
  many: usize,
  latency: std::time::Duration,
  flush: bool,
) -> Result<(), BenchError> {
  let name = if flush {
    "tier/create-many/16/publisher-on+flush"
  } else {
    "tier/create-many/16/publisher-on"
  };

  suite.bench(name, |b| {
    let scratch = b.scratch();
    let probe = Probe::new(latency);
    let reader = probe.clone();

    b.throughput_items(many as u64);
    b.ops("tier calls", move || reader.total());

    b.try_iter_with_setup(
      || {
        let drive = scratch.dir()?;
        let (local, store) = with_slow_tier(scratch, drive.path(), &probe)?;

        Ok((drive, local, store.with_publisher(Publisher::default())))
      },
      |(drive, local, store)| {
        for turn in 0..many {
          let recipe = recipe("create-many", turn)?;

          let (_, outcome) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
            Ok(std::fs::write(
              dir.join("part-000.bin"),
              window(buffer, 0, 1, SMALL_BYTES, turn),
            )?)
          })?;

          check(outcome == Outcome::Created, "each artifact is made here")?;
        }

        if flush {
          let flushed = store.flush_uploads(&Cancel::new())?;

          check(flushed.uploads == many, "every create queued one upload")?;
        }

        // Dropped after the timed routine: the guard flushes before the folders go.
        Ok((Flushing(store), drive, local))
      },
    )
  })
}
