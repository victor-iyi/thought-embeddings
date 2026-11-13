//! A suite: the benchmarks of one area, written as one function over a [`Suite`].
//!
//! The function builds its inputs and calls [`Suite::bench`] once per benchmark. Each call names the benchmark and
//! hands a closure a [`Bencher`]; the closure does its set-up, then calls one of the bencher's `iter` methods on the
//! routine to measure. Benchmarks the command line filtered out are skipped without running their closure.
//!
//! ```
//! use the_bench::{BenchError, Options, Suite, check};
//!
//! fn hashing(suite: &mut Suite) -> Result<(), BenchError> {
//!   let buffer = suite.bytes(1 << 20); // deterministic bytes; fewer in quick mode
//!
//!   suite.bench("blake3/one-core", |b| {
//!     b.throughput_bytes(buffer.len() as u64);
//!     b.iter(|| blake3::hash(&buffer));
//!   })?;
//!
//!   suite.bench("blake3/checked", |b| {
//!     let expected = blake3::hash(&buffer); // set-up: never timed
//!
//!     b.try_iter(|| {
//!       let hash = blake3::hash(&buffer);
//!       check(hash == expected, "the hash is the same every time")?;
//!
//!       Ok(hash)
//!     })
//!   })?;
//!
//!   Ok(())
//! }
//!
//! let run = the_bench::run("hashing", hashing, &Options::quick())?;
//! let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();
//! assert_eq!(names, ["blake3/one-core", "blake3/checked"]);
//! # Ok::<(), BenchError>(())
//! ```

use std::collections::HashSet;
use std::io::IsTerminal as _;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::alloc::{Heap, Tracking};
use crate::error::BenchError;
use crate::measure::{Bencher, Mode, Stats, Throughput, one_sample};
use crate::options::Options;
use crate::process::{self, ChildLine, ProcessUsage};
use crate::scratch::{Scratch, ScratchStore};

/// The most bytes [`Suite::bytes`] makes in quick mode.
const QUICK_BYTES: usize = 64 << 10;

/// Bytes each rayon job of [`random_bytes`] fills: a multiple of eight, so every job starts on a whole word.
const FILL_CHUNK: usize = 64 << 10;

// Only ever written to a terminal: the progress line is off when the error stream is a pipe or a file.
/// Returns the cursor to the start of the line and erases the line, so the next progress text replaces the last.
const CLEAR_LINE: &str = "\r\x1b[2K";

/// What one benchmark measured: one row of a report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measurement {
  /// The benchmark's name, `area/thing/variant`.
  pub name: String,
  /// The time per iteration.
  pub time: Stats,
  /// Iterations timed together in one sample.
  pub iterations: u64,
  /// What one iteration gets through, if the benchmark said.
  pub throughput: Option<Throughput>,
  /// What one iteration did to the heap, each figure the smallest over the counted runs; `None` when the counting
  /// allocator is not installed.
  pub heap: Option<Heap>,
  /// How far the counted runs disagreed, figure by figure (largest minus smallest); zero for a body whose figures
  /// are exact, `None` when only one run was counted.
  #[serde(default)]
  pub heap_range: Option<Heap>,
  /// What the operating system says the child used; `None` unless this is a process benchmark.
  pub process: Option<ProcessUsage>,
}

/// What a benchmark's closure may return: nothing, or a `Result` whose error fails the suite.
///
/// So a closure with no fallible set-up needs no `Ok(())`, and one with fallible set-up can use `?`.
pub trait BodyResult {
  /// The closure's result as a `Result`.
  ///
  /// # Errors
  ///
  /// The closure's own error.
  fn into_result(self) -> Result<(), BenchError>;
}

impl BodyResult for () {
  fn into_result(self) -> Result<(), BenchError> {
    Ok(())
  }
}

impl BodyResult for Result<(), BenchError> {
  fn into_result(self) -> Self {
    self
  }
}

/// The benchmarks of one area, as they run: it hands out inputs and scratch space and collects the measurements.
#[derive(Debug)]
pub struct Suite {
  /// The suite's name: `store`, `formats`, ...
  name: String,
  /// How this run behaves.
  options: Options,
  /// Where scratch folders go.
  scratch: Scratch,
  /// The benchmarks measured so far, in the order they ran.
  measurements: Vec<Measurement>,
  /// Every benchmark name seen, measured or filtered out, to refuse a repeat.
  names: HashSet<String>,
  /// Lines for the reader, shown under the table.
  notes: Vec<String>,
  /// Whether this process, as a child, ran the benchmark it was started for.
  child_ran: bool,
  /// Whether to show which benchmark is running: only on a terminal.
  progress: bool,
}

/// What a suite leaves behind when its function returns.
#[derive(Debug)]
pub(crate) struct Finished {
  /// Every measurement, in the order the benchmarks ran.
  pub(crate) measurements: Vec<Measurement>,
  /// The suite's notes.
  pub(crate) notes: Vec<String>,
  /// Whether a child process ran its benchmark.
  pub(crate) child_ran: bool,
}

impl Suite {
  /// A suite named `name` that runs as `options` say and keeps its scratch folders in `scratch`.
  pub(crate) fn new(name: &str, options: Options, scratch: Scratch) -> Self {
    let progress = options.child.is_none() && std::io::stderr().is_terminal();

    Self {
      name: name.to_owned(),
      options,
      scratch,
      measurements: Vec::new(),
      names: HashSet::new(),
      notes: Vec::new(),
      child_ran: false,
      progress,
    }
  }

  /// The suite's name.
  #[must_use]
  pub fn name(&self) -> &str {
    &self.name
  }

  /// How this run behaves.
  #[must_use]
  pub fn options(&self) -> &Options {
    &self.options
  }

  /// Whether this is a quick run: every benchmark once, on tiny inputs.
  #[must_use]
  pub fn quick(&self) -> bool {
    self.options.quick
  }

  /// `full` in a full run and `quick` in a quick one: the size of an input, how many of them to make, or a whole
  /// description of what to build.
  #[must_use]
  pub fn sized<T>(&self, full: T, quick: T) -> T {
    if self.options.quick { quick } else { full }
  }

  /// `len` deterministic pseudo-random bytes ([`random_bytes`]); at most 64 KiB of them in quick mode.
  #[must_use]
  pub fn bytes(&self, len: usize) -> Vec<u8> {
    random_bytes(self.sized(len, len.min(QUICK_BYTES)))
  }

  /// A fresh, empty folder for a suite's input files, removed when dropped. It is on the same disk as the store.
  ///
  /// # Errors
  ///
  /// [`BenchError::NoScratch`] outside a workspace and without `THE_STORE`; [`BenchError::Io`] if the folder cannot
  /// be made.
  pub fn scratch_dir(&self) -> Result<tempfile::TempDir, BenchError> {
    self.scratch.dir()
  }

  /// A fresh, empty store, removed when dropped. It is on the same disk as the real store.
  ///
  /// # Errors
  ///
  /// As [`Suite::scratch_dir`], and [`BenchError::Store`] if the store cannot be opened.
  pub fn scratch_store(&self) -> Result<ScratchStore, BenchError> {
    self.scratch.store()
  }

  /// Adds a line for the reader under the table: a skipped benchmark and why, say.
  pub fn note(&mut self, line: impl Into<String>) {
    self.notes.push(line.into());
  }

  /// Measures one benchmark, unless the command line filtered it out.
  ///
  /// `body` does the benchmark's set-up and then calls one of the [`Bencher`]'s `iter` methods, once.
  ///
  /// # Errors
  ///
  /// - [`BenchError::Duplicate`] if the suite already has a benchmark called `name`.
  /// - [`BenchError::NotMeasuredOnce`] if `body` measured nothing, or measured twice.
  /// - [`BenchError::Benchmark`] if `body` or its routine failed.
  pub fn bench<R: BodyResult>(
    &mut self,
    name: &str,
    body: impl FnOnce(&mut Bencher<'_>) -> R,
  ) -> Result<(), BenchError> {
    // A child process exists for one process benchmark; every other benchmark is its parent's.
    if self.options.child.is_some() || !self.claim(name)? {
      return Ok(());
    }

    self.announce(name);

    let mode = if self.options.quick { Mode::Quick } else { Mode::Full };
    let mut bencher = Bencher::new(name, mode, &self.scratch);
    let measured = body(&mut bencher).into_result().and_then(|()| bencher.finish());
    let (timing, throughput) = measured.map_err(|error| failed(name, error))?;

    self.measurements.push(Measurement {
      name: name.to_owned(),
      time: timing.stats,
      iterations: timing.iterations,
      throughput,
      heap: timing.heap,
      heap_range: timing.heap_range,
      process: None,
    });

    Ok(())
  }

  // The parent never calls `body`: each child does, once, so its max RSS belongs to this routine. In a child the code
  // between benchmarks still runs, so a process benchmark keeps its inputs inside `body`.
  /// Measures one benchmark in child processes of its own, for its whole-process memory (see [`process`]).
  ///
  /// The routine runs once in a child that times it with heap counting off; that child's max RSS and CPU time join
  /// the usual figures. When this process counts the heap, a second child runs the routine once more, counted, for
  /// the heap figures. The time is one run, so a later run never calls it faster or slower.
  ///
  /// # Errors
  ///
  /// As [`Suite::bench`], and [`BenchError::Child`] if a child process fails or does not report.
  pub fn bench_process<R: BodyResult>(
    &mut self,
    name: &str,
    body: impl FnOnce(&mut Bencher<'_>) -> R,
  ) -> Result<(), BenchError> {
    if let Some(child) = &self.options.child {
      if child != name {
        return Ok(());
      }

      // This process is a child: run the routine once, timed or counted, and report on one line.
      let counted = self.options.child_heap;
      let mode = if counted { Mode::CountedOnce } else { Mode::TimedOnce };

      let mut bencher = Bencher::new(name, mode, &self.scratch);
      let measured = body(&mut bencher).into_result().and_then(|()| bencher.finish());
      let (timing, throughput) = measured.map_err(|error| failed(name, error))?;

      let line = ChildLine {
        child: name.to_owned(),
        counted,
        wall_ns: timing.stats.median_ns,
        throughput,
        heap: timing.heap,
        usage: ProcessUsage::now(),
      };

      println!("{}", serde_json::to_string(&line)?);
      self.child_ran = true;

      return Ok(());
    }

    if !self.claim(name)? {
      return Ok(());
    }

    self.announce(name);

    let timed = process::spawn(name, &self.options, false)?;

    // The children are this executable: they count exactly when this process can.
    let heap = if Tracking::installed() {
      process::spawn(name, &self.options, true)?.heap
    } else {
      None
    };

    self.measurements.push(Measurement {
      name: name.to_owned(),
      time: one_sample(timed.wall_ns),
      iterations: 1,
      throughput: timed.throughput,
      heap,
      heap_range: None,
      process: timed.usage,
    });

    Ok(())
  }

  /// Records `name` as one of the suite's benchmarks and says whether the filter lets it run.
  ///
  /// # Errors
  ///
  /// [`BenchError::Duplicate`] if the name was already used.
  fn claim(&mut self, name: &str) -> Result<bool, BenchError> {
    if !self.names.insert(name.to_owned()) {
      return Err(BenchError::Duplicate(name.to_owned()));
    }

    Ok(self.options.matches(name))
  }

  /// Shows which benchmark is running, on one line that the next one overwrites.
  fn announce(&self, name: &str) {
    if self.progress {
      eprint!("{CLEAR_LINE}  {} · {name}", self.name);
    }
  }

  /// Ends the suite: clears the progress line and gives up what was collected.
  pub(crate) fn finish(self) -> Finished {
    if self.progress {
      eprint!("{CLEAR_LINE}");
    }

    Finished {
      measurements: self.measurements,
      notes: self.notes,
      child_ran: self.child_ran,
    }
  }
}

/// The error of a benchmark that failed, naming the benchmark.
fn failed(name: &str, error: BenchError) -> BenchError {
  match error {
    // These name the benchmark already.
    BenchError::NotMeasuredOnce(_) | BenchError::Child { .. } => error,
    other => BenchError::Benchmark {
      name: name.to_owned(),
      source: Box::new(other),
    },
  }
}

// Random-looking, so no layer below (a compressing file system, zstd) makes a timing flatter than real data would.
// Each word depends only on its position, so the bytes are the same however many threads fill the buffer.
/// `len` deterministic pseudo-random bytes: the same on every machine and every run, filled on all cores.
///
/// # Examples
///
/// ```
/// let bytes = the_bench::random_bytes(1000);
///
/// assert_eq!(bytes, the_bench::random_bytes(1000));
/// assert_eq!(bytes[..8], the_bench::random_bytes(8)[..], "a longer buffer starts with the shorter one");
/// assert_ne!(bytes[..8], bytes[8..16]);
/// ```
#[must_use]
pub fn random_bytes(len: usize) -> Vec<u8> {
  let mut bytes = vec![0_u8; len];

  bytes.par_chunks_mut(FILL_CHUNK).enumerate().for_each(|(chunk, piece)| {
    let first_word = (chunk * (FILL_CHUNK / 8)) as u64;
    let (words, tail) = piece.as_chunks_mut::<8>();

    for (word, index) in words.iter_mut().zip(first_word..) {
      *word = mix(index).to_le_bytes();
    }

    let last = mix(first_word + words.len() as u64).to_le_bytes();
    tail.copy_from_slice(&last[..tail.len()]);
  });

  bytes
}

/// The `index`-th word of the pseudo-random stream: the `SplitMix64` output function over a counter.
pub(crate) fn mix(index: u64) -> u64 {
  let mut word = index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
  word = (word ^ (word >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
  word = (word ^ (word >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);

  word ^ (word >> 31)
}

#[cfg(test)]
mod tests;
