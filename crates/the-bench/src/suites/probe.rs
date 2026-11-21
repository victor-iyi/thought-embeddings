//! What the suites' tests share: run one row of a suite once, in quick mode, and read what it counted.

use crate::error::BenchError;
use crate::measure::Ops;
use crate::options::Options;
use crate::run::Home;
use crate::suite::{Measurement, Suite};

/// The measurement of the row of `suite` named `row`, else of the one row whose name holds it, run once in quick mode
/// in a scratch store. A row named `row` runs alone: the rows whose names hold it do not run beside it.
///
/// # Errors
///
/// The suite's own error, and [`BenchError::Check`] if no row, or more than one, matched.
pub(crate) fn measured(
  suite: impl Fn(&mut Suite) -> Result<(), BenchError>,
  row: &str,
) -> Result<Measurement, BenchError> {
  // The whole name first; only when no row has it are the rows whose names hold it run.
  let mut found = run_once(&suite, row, true)?;

  if let Some(at) = found.iter().position(|measured| measured.name == row) {
    return Ok(found.swap_remove(at));
  }

  found = run_once(&suite, row, false)?;

  let mut found = found.into_iter();

  match (found.next(), found.next()) {
    (Some(only), None) => Ok(only),
    _ => Err(BenchError::Check(format!("exactly one row matches {row:?}"))),
  }
}

/// The measurements of the rows of `suite` that `row` lets run (its whole name when `exact`, else every name that
/// holds it), each run once in quick mode in a scratch store of its own.
///
/// # Errors
///
/// The suite's own error, and the scratch store's.
fn run_once(
  suite: &impl Fn(&mut Suite) -> Result<(), BenchError>,
  row: &str,
  exact: bool,
) -> Result<Vec<Measurement>, BenchError> {
  let root = tempfile::tempdir_in(the::store::scratch_root()?).map_err(crate::error::io("the scratch root"))?;
  let home = Home::in_store(the::store::Store::open(root.path())?);
  let options = Options {
    filters: vec![row.to_owned()],
    exact,
    ..Options::quick()
  };

  Ok(crate::run_in(&home, "probe", suite, &options)?.report.measurements)
}

/// The count of the one row of `suite` whose name holds `row`, run once in quick mode.
///
/// # Errors
///
/// As [`measured`], and [`BenchError::Check`] if the row counted nothing.
pub(crate) fn counted(suite: impl Fn(&mut Suite) -> Result<(), BenchError>, row: &str) -> Result<Ops, BenchError> {
  measured(suite, row)?
    .ops
    .ok_or_else(|| BenchError::Check(format!("{row:?} reports a count")))
}
