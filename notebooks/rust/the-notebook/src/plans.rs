//! A plan as a frame: one row per run, with whether the store already holds its record.

use polars::prelude::{DataFrame, NamedFrom, Series};
use rayon::prelude::*;
use the::store::Store;
use the::train::Plan;

use crate::error::NbResult;
use crate::frames::{self, short};

/// `plan` as a frame: `key` (16 digits), `name`, `arm`, `held_out`, `seed`, `finished` (`store` or its tier holds the
/// run's record).
///
/// # Errors
///
/// The store's errors while looking runs up, and a polars error.
///
/// # Examples
///
/// ```no_run
/// use the_notebook as nb;
///
/// # fn show(store: &nb::the::store::Store, plan: &nb::the::train::Plan) -> nb::NbResult<()> {
/// nb::table(&nb::plans::frame(store, plan)?).rows(plan.runs.len()).evcxr_display();
/// # Ok(())
/// # }
/// ```
pub fn frame(store: &Store, plan: &Plan) -> NbResult<DataFrame> {
  // One record lookup per run, on all cores; collected in plan order.
  let finished = plan
    .runs
    .par_iter()
    .map(|run| Ok(the::train::find_finished(store, &run.key)?.is_some()))
    .collect::<NbResult<Vec<bool>>>()?;
  let runs = &plan.runs;

  frames::frame(vec![
    Series::new(
      "key".into(),
      runs
        .iter()
        .map(|r| short(&r.key.to_hex()).to_owned())
        .collect::<Vec<_>>(),
    )
    .into(),
    Series::new("name".into(), runs.iter().map(|r| r.name.clone()).collect::<Vec<_>>()).into(),
    Series::new(
      "arm".into(),
      runs.iter().map(|r| r.spec.arm.clone()).collect::<Vec<_>>(),
    )
    .into(),
    Series::new(
      "held_out".into(),
      runs.iter().map(|r| r.spec.held_out.clone()).collect::<Vec<_>>(),
    )
    .into(),
    Series::new("seed".into(), runs.iter().map(|r| r.spec.seed).collect::<Vec<_>>()).into(),
    Series::new("finished".into(), finished).into(),
  ])
}
