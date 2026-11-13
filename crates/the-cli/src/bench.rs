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
//! - The suites of [`the_bench::suites::FIXTURES`] read files made by test writers. A plain build of `the` leaves
//!   those writers out, and these suites with them. Their bench targets run them:
//!   `cargo bench -p the-bench --bench formats`.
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
    return Err(format!(
      "the {name} suite reads files made by test writers, which this build of `the` leaves out: run `cargo bench -p \
       the-bench --bench {name}`"
    ));
  }

  let known: Vec<&str> = suites().map(|named| named.name).collect();

  Err(format!("no such suite; this build has: {}", known.join(", ")))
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
mod tests {
  use the_bench::{BenchError, Suite};

  use super::*;

  /// A suite of one benchmark that does nothing.
  fn nothing(suite: &mut Suite) -> Result<(), BenchError> {
    suite.bench("nothing/at-all", |b| b.iter(|| 0_u8))
  }

  /// A quick run of [`nothing`] in a scratch store.
  fn quick_run(named: Named) -> Result<Run> {
    let root = tempfile::tempdir()?;
    let home = Home::in_store(Store::open(root.path())?);

    Ok(the_bench::run_in(&home, named.name, named.run, &Options::quick())?)
  }

  #[test]
  fn every_suite_of_the_build_but_corpus_runs_by_default_and_can_be_named() {
    let names: Vec<&str> = suites().map(|named| named.name).collect();

    assert!(names.contains(&"store") && names.contains(&"view"), "{names:?}");
    assert!(!names.contains(&CORPUS));
    assert_eq!(names.len() + 1, ALL.len());

    for name in names {
      assert_eq!(suite(name).map(|named| named.name), Ok(name));
    }
  }

  #[test]
  fn a_suite_this_command_leaves_out_is_refused_with_the_command_that_runs_it() {
    let corpus = suite(CORPUS).err().unwrap_or_default();

    assert!(
      corpus.contains("cargo bench -p the-bench --bench corpus -- --corpus <id>"),
      "{corpus}"
    );

    for name in FIXTURES {
      // A build with the-bench's `fixtures` feature has the suite; any other says where to run it.
      match suite(name) {
        Ok(named) => assert_eq!(named.name, *name),
        Err(why) => assert!(
          why.contains(&format!("cargo bench -p the-bench --bench {name}")),
          "{why}"
        ),
      }
    }

    let unknown = suite("nope").err().unwrap_or_default();
    assert!(
      unknown.contains("no such suite") && unknown.contains("store"),
      "{unknown}"
    );
  }

  #[test]
  fn a_full_run_saves_unless_told_not_to_and_a_quick_run_never_saves() {
    let args = |quick, no_save| Args {
      suites: Vec::new(),
      quick,
      no_save,
      filters: vec!["blake3".to_owned()],
    };

    assert_eq!(
      options(&args(false, false), false),
      Options {
        filters: vec!["blake3".to_owned()],
        ..Options::full()
      }
    );

    assert!(!options(&args(false, true), false).save);
    assert!(!options(&args(false, true), false).quick, "--no-save still measures");

    let quick = options(&args(true, false), true);
    assert!(quick.quick && !quick.save && quick.json);
  }

  #[test]
  fn only_a_measuring_run_of_a_debug_build_is_told_that_it_measures_a_debug_build() {
    let note = debug_note(true, false).unwrap_or_default();

    assert!(note.contains("debug build") && note.contains("--quick"), "{note}");
    assert_eq!(debug_note(true, true), None, "a quick run measures nothing");
    assert_eq!(
      debug_note(false, false),
      None,
      "a release build is what a measurement wants"
    );
    assert_eq!(debug_note(false, true), None);
  }

  #[test]
  fn suites_run_in_order_and_an_interrupt_starts_no_further_suite() -> Result<()> {
    let three = ["a", "b", "c"].map(|name| Named { name, run: nothing });
    let cancel = Cancel::new();
    let mut started = Vec::new();

    // The second suite is interrupted while it runs: it finishes, and the third never starts.
    let runs = measure(&three, &cancel, |named| {
      started.push(named.name);

      if named.name == "b" {
        cancel.cancel();
      }

      quick_run(named)
    })?;

    assert_eq!(started, ["a", "b"]);

    assert_eq!(
      runs.iter().map(|run| run.report.suite.as_str()).collect::<Vec<_>>(),
      ["a", "b"]
    );

    Ok(())
  }

  #[test]
  fn a_failed_suite_ends_the_run_with_its_error() {
    let two = ["a", "b"].map(|name| Named { name, run: nothing });
    let mut started = 0;

    let failed = measure(&two, &Cancel::new(), |_| {
      started += 1;

      Err(color_eyre::eyre::eyre!("the first suite failed"))
    });

    assert!(failed.is_err());
    assert_eq!(started, 1, "no suite runs after a failure");
  }
}
