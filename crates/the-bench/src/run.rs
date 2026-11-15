//! Running a suite: where its report and its scratch files live, the run itself, and the `main` of a bench target.
//!
//! [`run`] is the whole of it: find the store, find what to compare with, run the suite's function, save the report
//! and compare. [`main`] wraps that for a bench target: it reads the command line and prints the table.

use std::path::Path;
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use the::store::{Store, StoreError};

use crate::error::BenchError;
use crate::machine::Machine;
use crate::options::{Options, USAGE};
use crate::report::{self, Baseline, Delta, FORMAT, Report, Saved};
use crate::scratch::Scratch;
use crate::suite::Suite;
use crate::table;

/// A suite: a function that runs its benchmarks on the [`Suite`] it is given.
pub type SuiteFn = fn(&mut Suite) -> Result<(), BenchError>;

/// Where a run keeps things: the store its report goes to, and the folder its scratch files go under.
#[derive(Clone, Debug)]
pub struct Home {
  /// The store reports are saved to and read from; `None` when there is none to use.
  store: Option<Store>,
  /// Where scratch folders are made.
  scratch: Scratch,
}

impl Home {
  // A run that records nothing must not create a store just to hold its scratch files, so a store that does not
  // exist yet is used only by a run that saves. A quick run and the child of a process benchmark neither save nor
  // compare: they never open the store, and only borrow its `tmp/` for scratch.
  /// The default home: the store at [`default_root`](the::store::default_root) (`THE_STORE`, else the workspace's
  /// `res/store`), with scratch under its `tmp/`. A remote tier is never attached.
  ///
  /// When there is no such store to use, nothing is saved and scratch goes under the workspace's `res/tmp`, never
  /// the system's temporary folder.
  ///
  /// # Errors
  ///
  /// [`BenchError::Store`] if `THE_STORE` is relative, the working directory cannot be read, or the store cannot be
  /// opened.
  pub fn locate(options: &Options) -> Result<Self, BenchError> {
    let root = match the::store::default_root() {
      Ok(root) => Some(root),
      Err(StoreError::NoDefaultRoot) => None,
      Err(error) => return Err(error.into()),
    };

    let root = root.filter(|root| options.save || root.is_dir());

    let store = match &root {
      Some(root) if !options.quick && options.child.is_none() => Some(Store::open(root)?),
      _ => None,
    };

    let scratch = match root {
      Some(root) => Some(root.join("tmp")),
      None => the::store::workspace_res()?.map(|res| res.join("tmp")),
    };

    Ok(Self {
      store,
      scratch: Scratch::under(scratch),
    })
  }

  /// A home in a store the caller opened: reports go to it, and scratch goes under its `tmp/`.
  #[must_use]
  pub fn in_store(store: Store) -> Self {
    let scratch = Scratch::under(Some(store.root().join("tmp")));

    Self {
      store: Some(store),
      scratch,
    }
  }
}

/// Whether a run's report was saved.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Record {
  /// It was saved and pinned as `bench-latest`.
  Saved(Saved),
  /// It was not saved.
  NotSaved {
    /// Why, as the end of the sentence "not saved: ...".
    why: String,
  },
}

/// A finished run: the report, what it was compared with, and what became of it.
#[derive(Clone, Debug)]
pub struct Run {
  /// What was measured.
  pub report: Report,
  /// The earlier report it was compared with, or why there is none.
  pub baseline: Baseline,
  /// One comparison per benchmark that both reports hold.
  pub deltas: Vec<Delta>,
  /// Whether the report was saved.
  pub record: Record,
  /// Lines the suite left for the reader.
  pub notes: Vec<String>,
}

impl Run {
  /// The run as the table a bench target prints.
  #[must_use]
  pub fn table(&self) -> String {
    table::render(self)
  }

  /// The run as JSON: the report's own fields, then `record`, `compared_with`, `comparison` and `notes`.
  ///
  /// # Errors
  ///
  /// [`BenchError::Json`] if a figure cannot be written as JSON.
  pub fn json(&self) -> Result<String, BenchError> {
    table::json(self)
  }
}

/// Runs a suite from the default [`Home`]: measures, compares with the previous report and saves, as `options` say.
///
/// A benchmark that got slower is not an error; the run says so in its [`Delta`]s and nothing more.
///
/// # Errors
///
/// As [`Home::locate`] and [`run_in`].
///
/// # Examples
///
/// ```
/// use the_bench::{BenchError, Options, Suite};
///
/// fn sums(suite: &mut Suite) -> Result<(), BenchError> {
///   let numbers: Vec<u64> = (0..suite.sized(1_000_000, 1000)).collect();
///
///   suite.bench("sum/sequential", |b| {
///     b.throughput_items(numbers.len() as u64);
///     b.iter(|| numbers.iter().sum::<u64>());
///   })
/// }
///
/// // A quick run: every benchmark once, nothing saved. `cargo bench` makes a full one.
/// let run = the_bench::run("sums", sums, &Options::quick())?;
///
/// assert_eq!(run.report.suite, "sums");
/// assert_eq!(run.report.measurements[0].time.samples, 1);
/// assert!(run.table().contains("sum/sequential"));
/// # Ok::<(), BenchError>(())
/// ```
pub fn run(
  name: &str,
  suite: impl FnOnce(&mut Suite) -> Result<(), BenchError>,
  options: &Options,
) -> Result<Run, BenchError> {
  run_in(&Home::locate(options)?, name, suite, options)
}

/// [`run`] from a given [`Home`]: a store the caller chose.
///
/// # Errors
///
/// The suite's own error (a benchmark that failed, see [`Suite::bench`]), and [`BenchError::Store`] if an earlier
/// report cannot be read or this one cannot be saved.
pub fn run_in(
  home: &Home,
  name: &str,
  suite: impl FnOnce(&mut Suite) -> Result<(), BenchError>,
  options: &Options,
) -> Result<Run, BenchError> {
  let machine = Machine::detect();
  let measured_unix_ms = now_unix_ms();

  let baseline = match &home.store {
    _ if options.quick => missing("a quick run is not a measurement"),
    Some(store) => report::baseline(store, &machine, name)?,
    None => missing("there is no store to read an earlier report from"),
  };

  let mut running = Suite::new(name, options.clone(), home.scratch.clone());
  let outcome = suite(&mut running);
  let finished = running.finish();
  outcome?;

  let mut report = Report {
    format: FORMAT,
    machine,
    measured_unix_ms,
    suite: name.to_owned(),
    options: options.clone(),
    measurements: finished.measurements,
    previous: None,
  };

  let record = match &home.store {
    _ if options.quick => not_saved("a quick run is not a measurement"),
    _ if !options.save => not_saved("--no-save was given"),
    _ if report.measurements.is_empty() => not_saved("nothing was measured"),
    Some(store) => Record::Saved(report.save(store)?),
    None => not_saved("there is no store (run inside a workspace or set THE_STORE)"),
  };

  let deltas = match &baseline {
    Baseline::Found { report: previous, .. } => report::compare(previous, &report),
    Baseline::Missing { .. } => Vec::new(),
  };

  Ok(Run {
    report,
    baseline,
    deltas,
    record,
    notes: finished.notes,
  })
}

/// A [`Baseline::Missing`] for the reason `why`.
fn missing(why: &str) -> Baseline {
  Baseline::Missing { why: why.to_owned() }
}

/// A [`Record::NotSaved`] for the reason `why`.
fn not_saved(why: &str) -> Record {
  Record::NotSaved { why: why.to_owned() }
}

/// Milliseconds since the Unix epoch now; 0 if the clock is before it.
fn now_unix_ms() -> u64 {
  let millis = SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .map_or(0, |since| since.as_millis());

  u64::try_from(millis).unwrap_or(u64::MAX)
}

/// The `main` of a bench target, which [`main!`](crate::main!) expands to: reads the command line, runs the suite
/// and prints its table (or its JSON).
///
/// `path` is the suite function's path as written (`the_bench::suites::store`); its last segment names the suite.
/// The exit status is 0 for a run that measured (whatever got slower), 2 for a wrong command line and 1 for a
/// benchmark that failed.
#[must_use]
pub fn main(path: &str, suite: SuiteFn) -> ExitCode {
  let name = suite_name(path);

  match host(name, suite) {
    Ok(()) => ExitCode::SUCCESS,
    Err(error @ BenchError::Usage(_)) => {
      eprintln!("{error}");

      ExitCode::from(2)
    }
    Err(error) => {
      eprintln!("the-bench {name}: {error}");

      ExitCode::FAILURE
    }
  }
}

/// The last segment of a function's path as `stringify!` writes it.
fn suite_name(path: &str) -> &str {
  path.rsplit("::").next().unwrap_or(path).trim()
}

/// Everything [`main`] does, as a `Result`.
fn host(name: &str, suite: SuiteFn) -> Result<(), BenchError> {
  // As the `the` binary does: this crate's own folder is one more place to find the workspace from, and the
  // workspace's `.env` fills the `THE_*` variables the shell left unset.
  the::store::anchor(Path::new(env!("CARGO_MANIFEST_DIR")));
  the::dotenv::load()?;

  let options = Options::from_env()?;

  if options.help {
    println!("{USAGE}");

    return Ok(());
  }

  let home = Home::locate(&options)?;

  if let Some(child) = &options.child {
    return run_child(&home, name, child, suite, &options);
  }

  let run = run_in(&home, name, suite, &options)?;

  if options.json {
    println!("{}", run.json()?);
  } else {
    print!("{}", run.table());
  }

  Ok(())
}

/// Runs the suite as the child of a process benchmark: only the benchmark `child` runs, and it prints its own
/// result line.
///
/// # Errors
///
/// The suite's own error, and [`BenchError::Child`] if the suite has no process benchmark called `child`.
fn run_child(home: &Home, name: &str, child: &str, suite: SuiteFn, options: &Options) -> Result<(), BenchError> {
  let mut running = Suite::new(name, options.clone(), home.scratch.clone());
  suite(&mut running)?;

  if running.finish().child_ran {
    Ok(())
  } else {
    Err(BenchError::Child {
      name: child.to_owned(),
      reason: format!("the {name} suite has no process benchmark of that name"),
    })
  }
}

#[cfg(test)]
mod tests;
