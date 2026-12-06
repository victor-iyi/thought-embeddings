//! The `data` suite: the dataset adapters, one stage at a time.
//!
//! | Benchmarks | What one iteration does |
//! |---|---|
//! | `zuco1/parse` | parses a ZuCo 1.0 results file (MAT v5, `single` samples) into its L2 form |
//! | `zuco1/lower` | lowers that L2 form into a THE-IR recording |
//! | `zuco1/digest` | digests that L2 form, as the parity check does before it compares |
//! | `zuco2/*` | the same three stages on a ZuCo 2.0 results file (MAT v7.3, `double` samples) |
//! | `zuco/place/strided` | places each fixation's EEG in its sentence's buffer or a neighbour's, row by row |
//! | `zuco/place/indexed` | the same, each buffer's first channel copied out once and scanned in order |
//!
//! Each corpus gets one synthetic results file. Both files hold the same sentences, words and fixations; each is in
//! its corpus's own container and sample class. A file is laid out as a real one is. Most fixations repeat rows of
//! their sentence's EEG, a few hold rows of their own, a few have no EEG at all, and every fifth word was never
//! looked at. So the parse has its usual search to do: where in a sentence each fixation's EEG already is.
//!
//! The three stages run through the adapter's own traits, one at a time, on the inputs the engine would hand them:
//!
//! - The parse reads the file as a first build does: once, front to back, fingerprinted in the same pass.
//! - The lowering and the digest read the L2 form as a published store artifact.
//!
//! A stage writes into a plain folder. Publishing what it wrote (hashing, syncing, installing) is no part of its
//! row: the [`store`](mod@super::store) and [`ingest`](mod@super::ingest) suites measure that.
//!
//! Every rate counts the same bytes: the samples the results file holds, in the class the file stores them in. So
//! the three rows of a corpus say how fast one file's content goes through each stage. A stage need not touch all
//! of those bytes. L2 stores a fixation's EEG once where the file says it twice, and the lowering of `single`
//! samples takes L2's sample files as they are. A `double` file holds twice the bytes of a `single` file for the
//! same samples. A note under the table gives each file's size, and the size of what is made from it.
//!
//! Before any clock starts, each file is parsed once and the parse's own report is compared with what was written:
//! every sentence, word and fixation, and where each fixation's EEG was found. Each iteration then checks that it
//! wrote the same files, or made the same digest, as that first run.

mod content;
mod search;
mod shape;
mod stages;

use the::data::zuco::{Corpus, Summary, Task};
use the::data::{zuco1, zuco2};

use self::search::Searches;
use self::shape::Shape;
use self::stages::Fixture;
use crate::error::{BenchError, check};
use crate::scratch::Scratch;
use crate::suite::Suite;
use crate::suites::lazily;

/// The corpora with a synthetic results file: every one the system has an adapter for.
const CORPORA: [&Corpus; 2] = [&zuco1::ZUCO1, &zuco2::ZUCO2];

/// The subject the synthetic file is said to come from.
const SUBJECT: &str = "S01";

/// The task it is said to come from: one that both corpora recorded.
const TASK: Task = Task::Nr;

/// Runs the data suite.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a benchmark fails: a synthetic file cannot be written, an adapter refuses it or does
/// not find in it what was written, or a stage does not give what it gave the first time.
pub fn data(suite: &mut Suite) -> Result<(), BenchError> {
  let shape = suite.sized(Shape::FULL, Shape::QUICK);

  for corpus in CORPORA {
    benchmarks(suite, corpus, shape)?;
  }

  placements(suite, shape)
}

/// The search alone, both ways: `zuco/place/strided` and `zuco/place/indexed`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a segment is not placed where the shape put it.
fn placements(suite: &mut Suite, shape: Shape) -> Result<(), BenchError> {
  let searches = Searches::of(shape);

  // Checked once before any clock starts, so a row cannot time a search that finds the wrong rows.
  searches.strided()?;
  searches.indexed()?;

  for (name, indexed) in [("zuco/place/strided", false), ("zuco/place/indexed", true)] {
    suite.bench(name, |b| {
      b.throughput_bytes(searches.buffer_bytes());

      b.try_iter(|| {
        if indexed {
          searches.indexed()
        } else {
          searches.strided()
        }
      })
    })?;
  }

  suite.note(format!(
    "zuco/place: {} segments against {} of sentence buffers.",
    searches.segments(),
    crate::table::bytes(searches.buffer_bytes()),
  ));

  Ok(())
}

/// The benchmarks of one corpus: `<id>/parse`, `<id>/lower` and `<id>/digest`.
fn benchmarks(suite: &mut Suite, corpus: &'static Corpus, shape: Shape) -> Result<(), BenchError> {
  let id = corpus.dataset;
  let sample_bytes = shape.sample_bytes(corpus.precision);

  // One file and its L2 form for the three benchmarks, made by whichever runs first.
  let mut fixture = None;

  suite.bench(&format!("{id}/parse"), |b| {
    let scratch = b.scratch();
    let fixture = lazily(&mut fixture, || prepare(scratch, corpus, shape))?;

    b.throughput_bytes(sample_bytes);

    b.try_iter_with_setup(
      || scratch.dir(),
      |dir| {
        let entries = fixture.parse(dir.path())?;

        // Returned, so the folder is removed after the clock has stopped.
        Ok((dir, entries))
      },
    )
  })?;

  suite.bench(&format!("{id}/lower"), |b| {
    let scratch = b.scratch();
    let fixture = lazily(&mut fixture, || prepare(scratch, corpus, shape))?;

    b.throughput_bytes(sample_bytes);

    b.try_iter_with_setup(
      || scratch.dir(),
      |dir| {
        let entries = fixture.lower(dir.path())?;

        Ok((dir, entries))
      },
    )
  })?;

  suite.bench(&format!("{id}/digest"), |b| {
    let scratch = b.scratch();
    let fixture = lazily(&mut fixture, || prepare(scratch, corpus, shape))?;

    b.throughput_bytes(sample_bytes);

    b.try_iter(|| fixture.digest())
  })?;

  if let Some(fixture) = &fixture {
    suite.note(format!(
      "{id}: a results file of {} holding {} of samples; its L2 form takes {}, and its recording holds {} of samples.",
      crate::table::bytes(fixture.source_bytes()),
      crate::table::bytes(sample_bytes),
      crate::table::bytes(fixture.native_bytes()),
      crate::table::bytes(fixture.recorded_bytes()),
    ));
  }

  Ok(())
}

/// The name of the synthetic results file, as both corpora name theirs.
fn file_name() -> String {
  format!("results{SUBJECT}_{}.mat", TASK.name())
}

/// Writes the synthetic results file of `corpus` and runs each stage on it once.
///
/// # Errors
///
/// As [`Fixture::new`], and [`BenchError::Check`] if the parse does not report every sentence, word and fixation
/// that was written, each fixation's EEG where it was put.
fn prepare(scratch: &Scratch, corpus: &'static Corpus, shape: Shape) -> Result<Fixture, BenchError> {
  let bytes = content::file(corpus.precision, shape)?;
  let fixture = Fixture::new(scratch, corpus, &file_name(), &bytes)?;
  let summary: Summary = serde_json::from_value(fixture.summary()?)?;

  check(
    shape.census().agrees(shape, &summary),
    "the parse finds every sentence, word and fixation that was written",
  )?;

  Ok(fixture)
}

#[cfg(test)]
mod tests;
