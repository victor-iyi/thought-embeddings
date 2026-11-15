//! # the-bench
//!
//! The benchmarks of thought-embeddings. A run measures the benchmarks of one area (a *suite*) and prints one table
//! with a row per benchmark: its time, its throughput, the heap it used, and how it compares with the run before.
//! The table is also saved, as a report in the store, so the next run has something to compare with.
//!
//! It works with Rust's own benchmark support: each suite is a bench target, so `cargo bench` runs it.
//!
//! ```sh
//! cargo bench -p the-bench                    # every suite: time, throughput, heap, compared with the previous run
//! cargo bench -p the-bench --bench store      # one area
//! cargo bench -p the-bench -- blake3          # only benchmarks whose name contains "blake3"
//! cargo bench -p the-bench -- --no-save       # measure and print, record nothing
//! cargo bench -p the-bench -- --json          # the report as JSON on stdout
//! cargo test  -p the-bench --benches          # smoke: every benchmark runs once on tiny inputs
//!
//! cargo bench -p the-bench --bench corpus -- --corpus <id>    # a real dataset, built in a child process
//! ```
//!
//! `cargo bench -p the-bench -- --help` lists every option.
//!
//! # The suites
//!
//! | Suite | What it measures |
//! |---|---|
//! | `store` | the store: hashing, keys, publishing, verifying, the file writers and readers, upkeep |
//! | `formats` | the source-format readers: MAT v5, MAT v7.3, HDF5 datasets, sample conversion |
//! | `ir` | THE-IR: writing, opening and reading a recording, the dataset index, the text table |
//! | `ingest` | the engine on a whole synthetic dataset: a first build, a rerun, a verify |
//! | `data` | each dataset adapter on a synthetic file, a stage at a time: parse, lowering, digest |
//! | `view` | the views: epochs under every policy, the NaN scan, masks, splits; each built, then found again |
//! | `verdict` | scoring and floors at ZuCo scale: blocked cosine against a plain loop, the tie kernel, the bootstrap, a floor from the store |
//! | `corpus` | a real dataset built from its source folder, in a child process; only with `--corpus <id>` |
//!
//! Every input is synthetic and made by the suite itself, except in `corpus`. The page of each suite in [`suites`]
//! lists its benchmarks and what each one's rate counts.
//!
//! # From the `the` binary
//!
//! `the bench` runs the same suites in the store it is given, one after another, and prints the same tables:
//! `the bench --suite store blake3`, `the bench --quick`, `the --json bench --no-save`. It is a full run unless
//! `--quick` is given. Two things differ from the bench targets:
//!
//! - `formats` and `data` read files that test writers make. They sit behind this crate's `fixtures` feature, which
//!   is on by default and which the binary leaves off, so a plain build of `the` holds no test writer
//!   ([`suites::FIXTURES`]). `cargo run -p the-cli --features fixtures -- bench` has them.
//! - `corpus` runs its builds in children of its own bench target, so only `cargo bench` runs it.
//!
//! # What is measured
//!
//! - **Time.** A benchmark's routine is warmed up, then sampled. One sample runs enough iterations to last about
//!   10 ms and records the time per iteration. The table shows the median sample, and the *spread*: the median
//!   absolute deviation of the samples as a share of the median. [`measure`] says exactly how.
//! - **Throughput.** A benchmark that moves bytes or walks items says how many per iteration; the table divides that
//!   by the median time.
//! - **Heap.** Three more runs of the routine are counted by [`Tracking`], a counting global allocator. Counting
//!   costs time, so no timed run is counted. See below.
//! - **A whole process.** For a workload whose total memory matters, [`Suite::bench_process`] runs the routine once
//!   in a child process with counting off, and adds the child's max RSS and CPU time; a second child counts its heap.
//!   See below.
//!
//! A run that `cargo bench` did not start is a *quick* run: every routine runs once, on tiny inputs, and nothing is
//! saved or compared. It proves that the benchmarks run. `--quick` asks for the same.
//!
//! The inputs are synthetic and deterministic. Files a benchmark reads were written a moment earlier, so reads come
//! from the operating system's page cache: these are warm-cache figures.
//!
//! # What heap counts, and what it does not
//!
//! The heap columns come from three runs of the routine with counting switched on (one in a quick run). Each figure
//! is the smallest of the three. A routine on one thread gives the same figures every time. A routine on several
//! threads can peak higher or lower from run to run, by megabytes, depending on how its threads interleave; its cell
//! then shows the span it covered, `a to b`.
//!
//! - `peak heap` is how far the heap grew above where it stood when the run began, at its highest point. Memory the
//!   process held before the run (the benchmark's inputs, say) is not part of it.
//! - `allocations` is how many times the routine asked for memory. A reallocation counts as one more.
//! - Every thread counts, so the work a routine hands to rayon is part of its figure.
//!
//! It does not count:
//!
//! - memory-mapped files. Mapping a 1 GiB array adds nothing, and reading it adds nothing either;
//! - thread stacks, the program's own code, and memory that C code takes from its own allocator;
//! - set-up done outside the routine.
//!
//! A process that has not installed [`Tracking`] shows `n/a`; a bench target installs it through [`main!`].
//!
//! # What max RSS is
//!
//! RSS, the *resident set size*, is how much of a process's memory sits in RAM. *Max RSS* is the most it ever was:
//! heap, stacks, the program itself, and the pages of mapped files that were read. The operating system keeps this
//! number for each process (`getrusage`) and it never goes down, so it says nothing about one routine in a process
//! that ran others before it. That is why a process benchmark runs in a child of its own: the child runs the routine
//! once, and nothing else of the suite. Its max RSS is the child's peak: the routine's memory on top of a base of a
//! few MiB (the program, reading the environment, the suite's set-up between benchmarks). Its CPU time is the time
//! all of its threads spent, in the program and in the kernel. The child does not count the heap, so neither figure
//! carries the cost of counting; a second child runs the routine again to count it. See [`process`].
//!
//! # Reading the table
//!
//! The first line names the suite and the machine. Then comes one row per benchmark:
//!
//! | Column | What it says |
//! |---|---|
//! | `benchmark` | the benchmark's name, `area/thing/variant` |
//! | `time (median)` | the time of one iteration: the median over the samples |
//! | `spread` | how far the samples disagree: their median absolute deviation as a share of the median |
//! | `throughput` | bytes or items per second, when the benchmark says how many one iteration handles |
//! | `peak heap` | how far the heap grew at its peak in one iteration; `a to b` if it moved; `n/a` without the allocator |
//! | `allocations` | how many allocations that iteration made |
//! | `max RSS`, `cpu time` | with a process benchmark only: the child's peak resident memory and its CPU time |
//! | `vs previous` | how the median time moved since the last saved run |
//!
//! Under the rows come the suite's own notes, if it has any (the size of a file its benchmarks read, say), then a
//! short legend, and one line that says where the report was saved and what it was compared with. `-` in a cell
//! means the figure does not apply to that row.
//!
//! A byte rate counts the bytes a benchmark says it moves, and an item rate the items it says it walks. What those
//! are differs from row to row: the page of each suite in [`suites`] says what each of its rates counts.
//!
//! # Reading "vs previous"
//!
//! Each run is compared with the last saved report of the same suite on the same hardware and build profile
//! ([`baseline`]). For every benchmark both reports hold, the last column says how the median time moved:
//!
//! - `same`: the change is within noise. Noise is the larger of 3 % and twice the two runs' own spread.
//! - `12% faster`, `8.5% slower`: the change is beyond noise.
//! - `+12% (too few samples: not judged)`: one side has fewer than three samples (a process benchmark runs once),
//!   so nothing says how much one run differs from the next. The change is shown, without a verdict.
//! - `new`: the previous report does not have this benchmark.
//!
//! A change of the heap figures follows in the same cell when it is larger than the spans the two reports saw over
//! their counted runs. For a routine on one thread that span is zero, so every change shows. The line under the table names the report compared with, and what changed since it was
//! measured (the commit, the dependencies, the compiler). Reports from another machine, or from a debug build, are
//! never compared; the line says so instead.
//!
//! A filtered run is saved like any other, so the run after it finds only the filtered benchmarks to compare and
//! calls the rest `new`. Pass `--no-save` while working on one benchmark, and the saved history stays whole.
//!
//! Nothing here fails a run: a benchmark that got slower is reported, and the exit status stays 0.
//!
//! # Where reports go
//!
//! A report is one store artifact of kind `bench.report` in the default store (`THE_STORE`, else the workspace's
//! `res/store`). The pin `bench-history` names the newest one, and each report links to the one before it, so the
//! history survives garbage collection ([`report`]). The pin `bench-latest` names the newest one too. Scratch files
//! live under the store's `tmp/` and are removed when a benchmark is done ([`scratch`]).
//!
//! # Adding a benchmark
//!
//! A suite is a function over a [`Suite`]. A benchmark is a name and a closure: set-up first, then one call of
//! [`iter`](Bencher::iter) (or [`try_iter`](Bencher::try_iter) for a routine that returns a `Result`) on the routine.
//!
//! ```
//! use the_bench::{BenchError, Options, Suite};
//!
//! fn sorting(suite: &mut Suite) -> Result<(), BenchError> {
//!   let bytes = suite.bytes(1 << 20); // deterministic bytes; fewer in quick mode
//!
//!   suite.bench("sort/unstable", |b| {
//!     b.throughput_bytes(bytes.len() as u64);
//!     // A fresh copy for each iteration, made outside the timed part.
//!     // Returned, so freeing it happens after the clock stops.
//!     b.iter_with_setup(|| bytes.clone(), |mut copy| {
//!       copy.sort_unstable();
//!       copy
//!     });
//!   })
//! }
//!
//! let run = the_bench::run("sorting", sorting, &Options::quick())?;
//! print!("{}", run.table());
//! # assert!(run.table().contains("sort/unstable"));
//! # Ok::<(), BenchError>(())
//! ```
//!
//! Name a benchmark `area/thing/variant`. To add a suite, write its function in [`suites`], list it in
//! [`suites::ALL`], and give it a bench target of one line:
//!
//! ```
//! # use the_bench::{BenchError, Suite};
//! # fn sorting(_: &mut Suite) -> Result<(), BenchError> { Ok(()) }
//! // benches/sorting.rs, with `harness = false` in Cargo.toml
//! the_bench::main!(sorting);
//! ```

#![deny(unsafe_code)]

#[expect(
  unsafe_code,
  reason = "a global allocator must implement `GlobalAlloc`, an unsafe trait; the module says what it buys"
)]
pub mod alloc;
pub mod error;
pub mod machine;
pub mod measure;
pub mod options;
pub mod process;
pub mod report;
pub mod run;
pub mod scratch;
pub mod suite;
pub mod suites;
mod table;
#[cfg(test)]
mod testing;

pub use alloc::{Heap, Tracking};
pub use error::{BenchError, check};
pub use machine::Machine;
pub use measure::{Bencher, Stats, Throughput};
pub use options::{Options, USAGE};
pub use process::ProcessUsage;
pub use report::{Baseline, Delta, HISTORY, PIN, Report, Saved, Verdict, baseline, compare};
pub use run::{Home, Record, Run, SuiteFn, main, run, run_in};
pub use scratch::{SCRATCH_PREFIX, Scratch, ScratchStore};
pub use suite::{BodyResult, Measurement, Suite, random_bytes};

/// Makes a bench target out of a suite: installs the counting allocator and writes `main`.
///
/// The whole of `benches/store.rs` is `the_bench::main!(the_bench::suites::store);`. The target needs
/// `harness = false` in `Cargo.toml`, since it brings its own `main`. The suite is named after the last segment of
/// the path.
///
/// # Examples
///
/// ```
/// use the_bench::{BenchError, Suite};
///
/// fn demo(suite: &mut Suite) -> Result<(), BenchError> {
///   suite.bench("demo/sum", |b| b.iter(|| (0..1000_u64).sum::<u64>()))
/// }
///
/// the_bench::main!(demo);
/// ```
#[macro_export]
macro_rules! main {
  ($suite:path) => {
    /// Counts this target's heap allocations while a benchmark is being measured.
    #[global_allocator]
    static ALLOCATOR: $crate::Tracking = $crate::Tracking;

    /// Runs the suite as the command line asks, and prints its table.
    fn main() -> ::std::process::ExitCode {
      $crate::main(::core::stringify!($suite), $suite)
    }
  };
}
