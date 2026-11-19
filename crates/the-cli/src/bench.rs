//! `the bench`: runs the benchmark suites of `the-bench` and prints their tables.
//!
//! Each suite measures one area of the system: time, throughput and heap for every benchmark, compared with the run
//! before. `the_bench` holds the engine, the suites and the page that says how to read a table. This command is a
//! thin layer over it:
//!
//! - It runs the suites of [`the_bench::suites::ALL`] one after another, in the store the command line names. Each
//!   report is saved there, linked to the one before it, and pinned as `bench-latest`.
//! - `--suite` picks suites, and the words after the options pick benchmarks by name.
//! - `--quick` runs every benchmark once on tiny inputs and saves nothing. `--no-save` measures and saves nothing.
//! - Before the tables it prints where every crate stands ([`the::CRATES`]), so that table never waits for a suite.
//! - A debug build measures a debug build. It says so before it starts, and its reports say `profile: debug`.
//!
//! Two kinds of suite are not run from here:
//!
//! - The suites of [`the_bench::suites::FIXTURES`] need test writers or test helpers. A plain build of `the` leaves
//!   that test code out, and these suites with it. Their bench targets run them
//!   (`cargo bench -p the-bench --bench formats`), and so does a binary built with `--features fixtures`.
//! - The `corpus` suite builds a real dataset in child processes of its own bench target:
//!   `cargo bench -p the-bench --bench corpus -- --corpus <id>`.
//!
//! An interrupt lets the suite that is running finish, and starts no other.
//!
//! ```sh
//! the bench                                   # the crate table, then every suite: measured, saved, compared
//! the bench --suite store blake3 publish      # the store's benchmarks whose name holds "blake3" or "publish"
//! the bench --quick                           # a smoke run: every benchmark once, nothing saved
//! the --json bench --suite view --no-save     # one JSON document, nothing saved
//! ```

use anstyle::{AnsiColor, Style};
use color_eyre::eyre::Result;
use serde::Serialize;
use serde_json::Value;
use the::store::{Cancel, Store};
use the_bench::suites::{ALL, FIXTURES};
use the_bench::{Home, Options, Record, Run, SuiteFn};

/// The suite `the bench` never runs: its builds are child processes of its own bench target.
const CORPUS: &str = "corpus";

/// The options of `the bench`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// Run only this suite; may be repeated [default: every suite of this build].
  #[arg(long = "suite", value_name = "NAME", value_parser = suite)]
  suites: Vec<Named>,
  /// Run every benchmark once on tiny inputs: proof that it runs, not a measurement. Nothing is saved.
  #[arg(long)]
  quick: bool,
  /// Measure and print, but save no report.
  #[arg(long)]
  no_save: bool,
  /// Run only the benchmarks whose name contains one of these.
  #[arg(value_name = "FILTER")]
  filters: Vec<String>,
}

/// A suite `the bench` can run, as `--suite` names it.
#[derive(Clone, Copy)]
struct Named {
  /// The suite's name.
  name: &'static str,
  /// The suite itself.
  run: SuiteFn,
}

impl std::fmt::Debug for Named {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.write_str(self.name)
  }
}

/// The suites `the bench` runs when none is named: every suite of this build but [`CORPUS`], in their own order.
fn suites() -> impl Iterator<Item = Named> {
  ALL
    .iter()
    .filter(|(name, _)| *name != CORPUS)
    .map(|&(name, run)| Named { name, run })
}

/// Reads one `--suite` value.
///
/// # Errors
///
/// A message for the usage error: where to run a suite this command leaves out, or the names it knows.
fn suite(name: &str) -> Result<Named, String> {
  if let Some(named) = suites().find(|named| named.name == name) {
    return Ok(named);
  }

  if name == CORPUS {
    return Err(
      "the corpus suite builds a real dataset in child processes of its own bench target: run `cargo bench -p \
       the-bench --bench corpus -- --corpus <id>`"
        .to_owned(),
    );
  }

  if FIXTURES.contains(&name) {
    return Err(left_out(name));
  }

  let known: Vec<&str> = suites().map(|named| named.name).collect();

  Err(format!("no such suite; this build has: {}", known.join(", ")))
}

/// Why a build without the-bench's `fixtures` feature refuses the fixture suite `name`, and the two ways to run it.
fn left_out(name: &str) -> String {
  format!(
    "the {name} suite needs test writers or test helpers, which this build of `the` leaves out: run `cargo bench -p \
     the-bench --bench {name}`, or build `the` with `--features fixtures` (`cargo run -p the-cli --features fixtures \
     -- bench --suite {name}`)"
  )
}

/// How `the-bench` runs each suite, from the flags: a full run saves unless `--no-save`; a quick one never does.
fn options(args: &Args, json: bool) -> Options {
  Options {
    filters: args.filters.clone(),
    quick: args.quick,
    save: !args.quick && !args.no_save,
    json,
    ..Options::default()
  }
}

/// What `the --json bench` prints: every suite's run, then where every crate stands.
#[derive(Debug, Serialize)]
struct Document {
  /// One object per suite that ran, as `the_bench::Run::json` writes it.
  runs: Vec<Value>,
  /// Where every crate stands, as [`the::CRATES`] says.
  crates: Vec<the::CrateStatus>,
}

// The crate table comes first: it costs nothing, and a full run of every suite takes minutes.
/// Prints the crate table, then runs the suites `args` names in `store` and prints each one's table.
///
/// With `json`, one JSON document is printed at the end instead: every run, then the crate table.
///
/// `store` is the local store alone: reports are saved in it and scratch files live under its `tmp/`. Once `cancel`
/// is set no further suite is started; the tables of the suites that ran are still printed.
///
/// # Errors
///
/// An error if a benchmark fails, an earlier report cannot be read, a report cannot be saved, or the JSON cannot be
/// written. A benchmark that got slower is not an error.
pub fn run(store: Store, args: &Args, json: bool, cancel: &Cancel) -> Result<()> {
  let chosen: Vec<Named> = if args.suites.is_empty() {
    suites().collect()
  } else {
    args.suites.clone()
  };

  let home = Home::in_store(store);
  let options = options(args, json);

  if !json {
    print_crates();
    anstream::println!();
  }

  if let Some(note) = debug_note(cfg!(debug_assertions), options.quick) {
    tracing::warn!(target: "the::bench", "{note}");
  }

  let runs = measure(&chosen, cancel, |named| {
    let _span = tracing::info_span!("bench", suite = named.name).entered();

    // From here on the suite runs to its end: an interrupt is next looked at before the suite after it.
    tracing::debug!(suite = named.name, "{STARTED}");

    let run = the_bench::run_in(&home, named.name, named.run, &options)?;

    if let Record::Saved(saved) = &run.record {
      tracing::debug!(key = %saved.key, suite = named.name, "bench report saved");
    }

    // A table is printed as soon as its suite ends: a full run of every suite takes minutes.
    if !json {
      anstream::print!("{}", run.table());
      anstream::println!();
    }

    Ok(run)
  })?;

  if json {
    let document = Document {
      runs: runs
        .iter()
        .map(|run| Ok(serde_json::from_str(&run.json()?)?))
        .collect::<Result<_>>()?,
      crates: the::CRATES.to_vec(),
    };

    crate::output::emit(&document)?;
  }

  Ok(())
}

// A full run of an unoptimised build takes many times longer than a release build's and measures code nobody
// ships. It is still run as asked (a debug report is compared only with debug reports), but not without a word.
/// What a run says before it starts when its timings are not those of a release build; `None` when there is nothing
/// to say.
///
/// `debug` is whether this build has debug assertions. A quick run measures nothing, so it needs no note.
fn debug_note(debug: bool, quick: bool) -> Option<&'static str> {
  (debug && !quick).then_some(
    "this is a debug build: its timings are far slower than a release build's and are saved as `profile: debug`; \
     use --quick for a smoke run, or `cargo run --release -p the-cli -- bench` to measure",
  )
}

/// What the log says when a suite starts.
const STARTED: &str = "bench suite started";

/// Runs `one` for each suite in order and returns what each gave, stopping before the first suite that `cancel`
/// finds set.
///
/// # Errors
///
/// The first error `one` returns; no later suite is run.
fn measure(suites: &[Named], cancel: &Cancel, mut one: impl FnMut(Named) -> Result<Run>) -> Result<Vec<Run>> {
  let mut runs = Vec::with_capacity(suites.len());

  for named in suites {
    if cancel.is_cancelled() {
      break;
    }

    runs.push(one(*named)?);
  }

  Ok(runs)
}

/// The style of the crate table's header.
const HEADER: Style = Style::new().bold().underline();

/// The style of a built crate's status.
const BUILT: Style = AnsiColor::Green.on_default();

/// The style of a crate not built yet.
const NOT_BUILT: Style = AnsiColor::Yellow.on_default();

// `anstream` strips the styles when stdout is not a terminal, under NO_COLOR, or with `--color never`.
/// Prints where every crate stands: its phase, whether it is built, and what it holds.
fn print_crates() {
  anstream::println!(
    "{HEADER}{:<13}  {:>5}  {:<9}  summary{HEADER:#}",
    "crate",
    "phase",
    "status"
  );

  for status in &the::CRATES {
    let (style, built) = if status.built {
      (BUILT, "built")
    } else {
      (NOT_BUILT, "not built")
    };

    anstream::println!(
      "{:<13}  {:>5}  {style}{built:<9}{style:#}  {}",
      status.name,
      status.phase,
      status.summary
    );
  }
}

#[cfg(test)]
mod tests;
