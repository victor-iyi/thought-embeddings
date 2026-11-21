//! The `ingest` suite: the engine, run on a whole synthetic dataset.
//!
//! | Benchmarks | What one iteration does | The rate counts |
//! |---|---|---|
//! | `build/cold` | builds the dataset into an empty store: every file parsed, lowered and indexed | bytes of source files |
//! | `build/rerun` | builds it again into the same store: everything is found and nothing is done | source files |
//! | `build/rerun-touched` | builds it again after every source's time stamp changed, its bytes unchanged | bytes of source files |
//! | `verify/cold` | digests every unit of a fresh build and compares it with its reference digest | bytes of samples digested |
//! | `fetch-build/cold/serial` | a process benchmark: fetches a demo dataset from a host that pauses before each reply, then builds it, one file at a time (only in the bench target) | files |
//! | `fetch-build/cold/pipelined` | the same dataset and host through `fetch_and_build_blocking`: each file built as it lands, one file and one unit at a time (only in the bench target) | files |
//! | `verify/rerun` | verifies a verified build again: every digest and every comparison is found | source files |
//!
//! The dataset is made up for this suite, so the engine is measured on a dataset that no adapter of the system
//! reads. Each subject has one binary file of trials: a sentence, and the samples recorded while it was read. The
//! adapter does as little as an adapter can. Its native parse copies the samples into one array, hashed as it is
//! written. Its lowering takes that array into the recording as it is. Its digest hashes every text and every
//! sample. So these rows measure the engine around the adapter: how it spreads units over the cores, reads and
//! fingerprints each source in one pass, publishes every stage in the store, and indexes the result. What a real
//! format's parse costs is in the [`data`](mod@super::data) suite.
//!
//! A cold build gets an empty store of its own on every iteration. That store knows no source's fingerprint and
//! holds no artifact, so every unit takes the path of a first build. Each iteration checks that it did: every unit
//! parsed and lowered, and a new index made. A rerun checks the opposite, that nothing was done. Cold describes the
//! store only: the source files were written a moment earlier, so the operating system still has them cached.
//!
//! A verify publishes two small artifacts for each unit, its digest and the comparison, and then both indexes
//! again. Every publication is synced to disk, as the store always does. The reference digests are made from the
//! trials themselves, before any file is written, so a unit that passes went through the file and the parse whole.
//!
//! The engine runs as many units at once as it does by default, which depends on the machine. A note under the
//! table says how many.

mod adapter;
#[cfg(all(feature = "fixtures", not(test)))]
mod cold;
mod format;

use std::path::{Path, PathBuf};

use rayon::prelude::*;
use the::adapter::parity::{self, Digest};
use the::ingest::{BuildSummary, Options, UnitRecord, VerifySummary, build, verify};
use the::store::Outcome;

use self::adapter::{DATASET, Digester, EXTENSION, Trials};
use self::format::{Trial, encode};
use crate::error::{BenchError, check, io};
use crate::scratch::{Scratch, ScratchStore};
use crate::suite::Suite;
use crate::suites::lazily;
use crate::suites::script::Script;
use crate::suites::signal::signal;
use crate::suites::synthetic::subject_name;

/// Words in each sentence the subjects read.
const WORDS: usize = 8;

/// The size of the dataset.
#[derive(Clone, Copy, Debug)]
struct Shape {
  /// Subjects: one source file, one unit and one recording each.
  subjects: usize,
  /// Trials of the subjects with the fewest.
  trials: usize,
  /// Samples in one row.
  channels: usize,
  /// Rows of samples in one trial.
  rows: usize,
}

impl Shape {
  /// A full run: a dozen files of a few megabytes each, with one second of samples to a trial.
  const FULL: Self = Self {
    subjects: 12,
    trials: 24,
    channels: 64,
    rows: 500,
  };

  /// A quick run: three files of a few trials.
  const QUICK: Self = Self {
    subjects: 3,
    trials: 2,
    channels: 4,
    rows: 8,
  };

  // The engine starts the largest unit first. With files of four sizes it has an order to find.
  /// Trials of subject number `subject`: up to three quarters more than the fewest.
  fn trials_of(self, subject: usize) -> usize {
    self.trials * (4 + subject % 4) / 4
  }

  /// Trials of the subject with the most.
  fn most_trials(self) -> usize {
    (0..self.subjects)
      .map(|subject| self.trials_of(subject))
      .max()
      .unwrap_or(0)
  }

  // Every subject reads the script from its start, so a sentence is shared as soon as two subjects reach it.
  /// Sentences that at least two subjects read.
  fn shared_sentences(self) -> usize {
    let mut trials: Vec<usize> = (0..self.subjects).map(|subject| self.trials_of(subject)).collect();
    trials.sort_unstable();

    trials.iter().rev().nth(1).copied().unwrap_or(0)
  }

  /// Bytes of the samples of every subject.
  fn sample_bytes(self) -> u64 {
    let trials: usize = (0..self.subjects).map(|subject| self.trials_of(subject)).sum();

    (trials * self.rows * self.channels * size_of::<f32>()) as u64
  }

  // One buffer per subject, and each trial a window of it, one row further on than the trial before: no two trials
  // hold the same samples, and no two subjects the same buffer.
  /// The samples that every trial of subject number `subject` is cut from.
  fn samples(self, subject: usize) -> Vec<f32> {
    signal((self.rows + self.trials_of(subject)) * self.channels, subject as u64)
  }

  /// The samples of trial number `trial`, cut from a subject's `samples`.
  fn window(self, samples: &[f32], trial: usize) -> &[f32] {
    &samples[trial * self.channels..(trial + self.rows) * self.channels]
  }
}

/// The dataset on disk, written once for every benchmark of the suite.
struct Dataset {
  /// The folder holding everything below; removed when this is dropped.
  _dir: tempfile::TempDir,
  /// The source folder: one file per subject.
  source: PathBuf,
  /// The folder of reference digests: one per subject, each beside a note of the source it describes.
  references: PathBuf,
  /// What the dataset holds.
  shape: Shape,
  /// The sizes of the source files, summed.
  source_bytes: u64,
  /// How the engine runs: its own default.
  options: Options,
}

impl Dataset {
  // Each subject is made, written and digested on a core of its own.
  /// Writes the source file and the reference digest of every subject into a scratch folder.
  fn write(scratch: &Scratch, shape: Shape) -> Result<Self, BenchError> {
    let dir = scratch.dir()?;
    let source = dir.path().join(DATASET);
    let references = dir.path().join("references");

    std::fs::create_dir_all(&source).map_err(io(&source))?;
    std::fs::create_dir_all(&references).map_err(io(&references))?;

    let script = Script::new(shape.most_trials(), WORDS);

    let source_bytes = (0..shape.subjects)
      .into_par_iter()
      .map(|subject| write_subject(shape, subject, &script, &source, &references))
      .try_reduce(|| 0, |bytes, more| Ok(bytes + more))?;

    Ok(Self {
      _dir: dir,
      source,
      references,
      shape,
      source_bytes,
      options: Options::default(),
    })
  }

  /// A fresh store with the dataset built into it, and nothing verified yet.
  fn built(&self, scratch: &Scratch) -> Result<ScratchStore, BenchError> {
    let store = scratch.store()?;
    let built = build(&store, &Trials, &self.source, &self.options)?;

    check(
      self.is_first_build(&built),
      "a build into an empty store does all the work",
    )?;

    Ok(store)
  }

  /// Whether `built` did everything a first build does: parsed and lowered every unit, recorded every source file
  /// at its full size, and made a new index that joins the subjects on the sentences they share.
  fn is_first_build(&self, built: &BuildSummary) -> bool {
    let units = self.shape.subjects;
    let recorded: u64 = built.source.units.iter().map(UnitRecord::source_bytes).sum();

    recorded == self.source_bytes
      && built.parsed() == units
      && built.lowered() == units
      && built.outcome == Outcome::Created
      && built.index.recordings.len() == units
      && built.index.shared_texts == self.shape.shared_sentences() as u64
  }

  /// Whether `verified` compared every unit with its reference, passed them all, and got each comparison the way
  /// `outcome` says: made now, or found.
  fn is_verified(&self, verified: &VerifySummary, outcome: Outcome) -> bool {
    verified.source.verified
      && verified.dataset.is_some()
      && verified.checked() == self.shape.subjects
      && verified.units.iter().all(|unit| unit.outcome == Some(outcome))
  }

  /// One line for the reader: what the dataset holds and how the engine was run on it.
  fn note(&self) -> String {
    format!(
      "ingest: {} source files of {} in all, holding {} of samples; the engine ran {} units at once.",
      self.shape.subjects,
      crate::table::bytes(self.source_bytes),
      crate::table::bytes(self.shape.sample_bytes()),
      self.options.jobs.clamp(1, self.shape.subjects),
    )
  }
}

/// The trials of subject number `subject`: the first sentences of `script`, each over its window of `samples`.
fn trials<'a>(shape: Shape, subject: usize, script: &'a Script, samples: &'a [f32]) -> Vec<Trial<'a>> {
  script.sentences()[..shape.trials_of(subject)]
    .iter()
    .enumerate()
    .map(|(trial, sentence)| Trial {
      text: &sentence.text,
      samples: shape.window(samples, trial),
    })
    .collect()
}

/// Writes subject number `subject`: its source file into `source`, and its reference digest into `references` with
/// a note of the file it describes. Returns the file's size.
fn write_subject(
  shape: Shape,
  subject: usize,
  script: &Script,
  source: &Path,
  references: &Path,
) -> Result<u64, BenchError> {
  let name = subject_name(subject);
  let samples = shape.samples(subject);
  let trials = trials(shape, subject, script, &samples);

  let bytes = encode(shape.channels, &trials).map_err(BenchError::other)?;
  let file = source.join(format!("{name}{EXTENSION}"));

  std::fs::write(&file, &bytes).map_err(io(&file))?;

  let digest = references.join(format!("{name}.json"));

  std::fs::write(&digest, parity::to_json(&reference(&trials))?).map_err(io(&digest))?;

  // The engine refuses a reference that was made from another file than the one it indexed.
  let described = serde_json::json!({ "source_blake3": blake3::hash(&bytes).to_hex().as_str() });
  let sidecar = references.join(format!("{name}.source.json"));

  std::fs::write(&sidecar, serde_json::to_vec(&described)?).map_err(io(&sidecar))?;

  Ok(bytes.len() as u64)
}

/// Sets the time stamp of every file in `source` to a time no earlier turn used, leaving its bytes as they are, and
/// returns the path of the last file touched.
fn touch(source: &Path, turn: u64) -> Result<PathBuf, BenchError> {
  let stamp = std::time::UNIX_EPOCH + std::time::Duration::from_secs(86_400 + turn);
  let mut last = source.to_path_buf();

  for entry in std::fs::read_dir(source).map_err(io(source))? {
    let path = entry.map_err(io(source))?.path();
    let file = std::fs::File::options().write(true).open(&path).map_err(io(&path))?;

    file.set_modified(stamp).map_err(io(&path))?;
    last = path;
  }

  Ok(last)
}

// Made from the trials themselves, before any file exists: what the parse of the file must agree with.
/// The reference digest of `trials`.
fn reference(trials: &[Trial<'_>]) -> Digest {
  let mut digester = Digester::new();
  let mut bytes = Vec::new();

  for trial in trials {
    digester.text(trial.text);

    bytes.clear();
    bytes.extend(trial.samples.iter().flat_map(|sample| sample.to_le_bytes()));

    digester.samples(&bytes);
  }

  digester.finish()
}

/// Runs the ingest suite.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a benchmark fails: the dataset cannot be written, the engine refuses a build or a
/// verify, or a run did not do what the benchmark must measure (a cold build that found an artifact, say).
pub fn ingest(suite: &mut Suite) -> Result<(), BenchError> {
  let shape = suite.sized(Shape::FULL, Shape::QUICK);

  // One dataset for every benchmark, written by whichever runs first.
  let mut dataset = None;

  suite.bench("build/cold", |b| {
    let scratch = b.scratch();
    let dataset = lazily(&mut dataset, || Dataset::write(scratch, shape))?;

    b.throughput_bytes(dataset.source_bytes);

    b.try_iter_with_setup(
      || scratch.store(),
      |store| {
        let built = build(&store, &Trials, &dataset.source, &dataset.options)?;
        check(dataset.is_first_build(&built), "every unit is parsed and lowered")?;

        // Returned, so the store is removed after the clock has stopped.
        Ok((store, built))
      },
    )
  })?;

  suite.bench("build/rerun", |b| {
    let scratch = b.scratch();
    let dataset = lazily(&mut dataset, || Dataset::write(scratch, shape))?;

    let store = scratch.store()?;
    let first = build(&store, &Trials, &dataset.source, &dataset.options)?;

    b.throughput_items(shape.subjects as u64);

    b.try_iter(|| {
      let again = build(&store, &Trials, &dataset.source, &dataset.options)?;

      check(
        again.nothing_done() && again.key == first.key && again.source_key == first.source_key,
        "the rerun finds everything in place",
      )?;

      Ok(again)
    })
  })?;

  // A copy, a restore from backup or a `touch` changes a file's time stamp and not its bytes; the store then no longer
  // trusts the fingerprint it remembered, and the build must find out again that nothing changed.
  suite.bench("build/rerun-touched", |b| {
    let scratch = b.scratch();
    let dataset = lazily(&mut dataset, || Dataset::write(scratch, shape))?;

    let store = scratch.store()?;
    let first = build(&store, &Trials, &dataset.source, &dataset.options)?;
    let mut turn = 0;

    b.throughput_bytes(dataset.source_bytes);

    b.try_iter_with_setup(
      || {
        turn += 1;

        let touched = touch(&dataset.source, turn)?;
        check(
          store.cached_fingerprint(&touched)?.is_none(),
          "the store forgot the touched file",
        )?;

        Ok(())
      },
      |()| {
        let again = build(&store, &Trials, &dataset.source, &dataset.options)?;

        check(
          again.key == first.key && again.source_key == first.source_key,
          "the build after a touch gives the same dataset",
        )?;

        Ok(again)
      },
    )
  })?;

  suite.bench("verify/cold", |b| {
    let scratch = b.scratch();
    let dataset = lazily(&mut dataset, || Dataset::write(scratch, shape))?;

    b.throughput_bytes(shape.sample_bytes());

    // A fresh build for each iteration: a store that has verified once holds every digest.
    b.try_iter_with_setup(
      || dataset.built(scratch),
      |store| {
        let verified = verify(&store, &Trials, &dataset.references, &dataset.options)?;

        check(
          dataset.is_verified(&verified, Outcome::Created),
          "every unit is digested and passes",
        )?;

        Ok((store, verified))
      },
    )
  })?;

  suite.bench("verify/rerun", |b| {
    let scratch = b.scratch();
    let dataset = lazily(&mut dataset, || Dataset::write(scratch, shape))?;

    let store = dataset.built(scratch)?;
    verify(&store, &Trials, &dataset.references, &dataset.options)?;

    b.throughput_items(shape.subjects as u64);

    b.try_iter(|| {
      let again = verify(&store, &Trials, &dataset.references, &dataset.options)?;

      check(
        dataset.is_verified(&again, Outcome::Hit),
        "the rerun digests and compares nothing",
      )?;

      Ok(again)
    })
  })?;

  // A process benchmark starts its own executable again as a child. The library's unit-test executable is libtest's
  // and cannot be that child, so the row runs in the bench target, which `cargo test --benches` runs in quick mode.
  #[cfg(all(feature = "fixtures", not(test)))]
  cold::benchmarks(suite)?;

  if let Some(dataset) = &dataset {
    suite.note(dataset.note());
  }

  Ok(())
}

#[cfg(test)]
mod tests;
