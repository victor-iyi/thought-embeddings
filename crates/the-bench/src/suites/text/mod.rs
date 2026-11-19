//! The `text` suite: sentences a second: tokenising, the BERT forward pass on a tiny fixture, and building targets.
//!
//! | Benchmarks | What one iteration does | The rate counts |
//! |---|---|---|
//! | `tokenize/batch` | prefixes and tokenises a batch of sentences on all cores | sentences |
//! | `bert/forward` | encodes a batch of sentences with the tiny BERT: tokenise, batch by length, run, pool, normalise | sentences |
//! | `targets/build` | builds the `text.targets` artifact of a table of sentences in an empty store: tokens, then vectors | sentences |
//!
//! The model is the tiny BERT the text crate's tests share: two layers of width 64 with random weights. Its files are
//! read from the workspace by a path under its root. A binary run outside a workspace has no such folder, and the
//! suite then skips `bert/forward` and `targets/build` with a note; `tokenize/batch` needs only the tokeniser file and
//! skips with the same note. The suite always runs on Flex, since targets are computed there whatever device a run
//! uses. The sentences are made up, in a small vocabulary the tiny tokeniser knows pieces of.

mod fixture;

use self::fixture::{Fixture, sentences};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::compute::device;

/// Sentences a full run tokenises and encodes.
const FULL_SENTENCES: usize = 2048;

/// Sentences a quick run does.
const QUICK_SENTENCES: usize = 6;

/// Runs the text suite.
///
/// # Errors
///
/// [`BenchError::Other`] when the device or the fixture cannot be made, and [`BenchError::Benchmark`] if a benchmark
/// fails.
///
/// # Examples
///
/// ```
/// use the_bench::{BenchError, Options};
///
/// // Only the tokeniser, on the quick batch.
/// let options = Options { filters: vec!["tokenize/".to_owned()], ..Options::quick() };
/// let run = the_bench::run("text", the_bench::suites::text, &options)?;
///
/// assert!(run.report.measurements.len() <= 1, "one row, or none outside a workspace");
/// # Ok::<(), BenchError>(())
/// ```
pub fn text(suite: &mut Suite) -> Result<(), BenchError> {
  // Targets are computed on Flex whatever device a run names.
  let compute = device::flex(suite)?;
  let count = suite.sized(FULL_SENTENCES, QUICK_SENTENCES);
  let texts = sentences(count);

  let Some(fixture) = Fixture::locate()? else {
    suite.note("text: skipped: the tiny BERT's files are not in a workspace here");

    return Ok(());
  };

  let cancel = the::store::Cancel::new();

  suite.bench("tokenize/batch", |b| {
    let tokenizer = fixture.tokenizer()?;

    b.throughput_items(count as u64);

    b.try_iter(|| {
      let rows = tokenizer
        .encode_all(fixture.prefix(), &texts, &cancel)
        .map_err(BenchError::other)?;

      check(rows.len() == count, "every sentence is tokenised")?;

      Ok(rows)
    })
  })?;

  suite.bench("bert/forward", |b| {
    let store = fixture.store(b.scratch())?;
    let encoder = fixture.encoder(&store, compute)?;
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();

    b.throughput_items(count as u64);

    b.try_iter(|| {
      let vectors = encoder.encode(&refs, &cancel).map_err(BenchError::other)?;

      check(vectors.len() == count * encoder.dim(), "a vector for every sentence")?;

      Ok(vectors)
    })
  })?;

  suite.bench("targets/build", |b| {
    let scratch = b.scratch().clone();
    let table = Fixture::texts(&texts);

    b.throughput_items(count as u64);

    b.try_iter_with_setup(
      || fixture.store(&scratch),
      |store| {
        let stored = the::text::targets(
          &store,
          fixture.entry(),
          &table,
          the::verdict::artifacts::text::TextLevel::Sentence,
          compute,
          &cancel,
        )
        .map_err(BenchError::other)?;

        check(
          stored.outcome == the::store::Outcome::Created && stored.dim > 0,
          "the targets are built, not found",
        )?;

        Ok((stored, store))
      },
    )
  })?;

  suite.note(device::describe(compute));

  Ok(())
}

#[cfg(test)]
mod tests;
