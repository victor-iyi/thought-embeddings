//! A plan artifact reads back as cells of (arm, seed, held-out subject, run key, report), a plan listing asks the tier
//! only about runs this machine does not know, `PLAN#index` names a plan's run, and a plan is found by its pin name,
//! its key or a unique prefix of it.

mod common;

use std::sync::atomic::Ordering;

use the_runs::list::State;
use the_runs::pins::Pin;
use the_runs::plan::{self, Cell};
use the_runs::testing::{self, Ending, Synthetic, Watched};
use the_store::{DirTier, Store};

use common::Checked;

/// Three runs of a plan: finished with a report, stopped, and pending.
fn three() -> Vec<Synthetic> {
  vec![
    Synthetic {
      held_out: "S01".to_owned(),
      seed: 1,
      ..Synthetic::default()
    },
    Synthetic {
      arm: "wide".to_owned(),
      held_out: "S02".to_owned(),
      seed: 2,
      ending: Ending::Stopped,
      ..Synthetic::default()
    },
    Synthetic {
      held_out: "S03".to_owned(),
      seed: 1,
      ending: Ending::Pending,
      ..Synthetic::default()
    },
  ]
}

#[test]
fn a_plan_reads_back_as_cells_in_plan_order() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let specs = three();
  let key = testing::plan(&store, &specs)?;

  let cells = plan::cells(&store, &key)?;
  let report = store.pinned(&Pin::Report.name(&testing::key(&specs[0])?))?;

  let expected: Vec<Cell> = specs
    .iter()
    .zip([report, None, None])
    .map(|(spec, report)| {
      Ok(Cell {
        arm: spec.arm.clone(),
        seed: spec.seed,
        held_out: spec.held_out.clone(),
        run: testing::key(spec)?,
        report,
      })
    })
    .collect::<Result<_, the_runs::RunsError>>()?;

  assert!(expected[0].report.is_some(), "the finished run has its report");
  assert_eq!(cells, expected);
  assert_eq!(
    store.pinned(&plan::pin_name("demo", "demo", "loso"))?,
    Some(key),
    "the plan is pinned"
  );

  Ok(())
}

#[test]
fn a_plan_listing_asks_the_tier_only_about_runs_this_machine_does_not_know() -> Checked {
  let (drive, planner, worker) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let specs = three();

  // The planner finished the first run and pushed its record; the worker knows the second from its own store.
  let first = Store::open(planner.path())?.with_remote(DirTier::open(drive.path())?);
  let key = testing::plan(&first, &specs)?;
  first.push_one(&testing::key(&specs[0])?)?;
  first.push_one(&key)?;

  let (tier, seen) = Watched::open(drive.path())?;
  let store = Store::open(worker.path())?.with_remote(tier);
  testing::run(&store, &specs[1])?;

  let runs = plan::read(&store, &key)?.runs;
  let before = seen.manifests.load(Ordering::Relaxed);
  let rows = the_runs::list::plan(&store, &runs)?;

  let states: Vec<State> = rows.iter().map(|row| row.state).collect();
  assert_eq!(states, [State::Finished, State::Stopped, State::Pending]);
  assert_eq!(
    seen.manifests.load(Ordering::Relaxed) - before,
    2,
    "one question each for the two runs this machine does not know"
  );
  assert_eq!(rows[0].name, specs[0].name());

  Ok(())
}

#[test]
fn plan_hash_index_names_a_run_of_a_plan() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let specs = three();
  let key = testing::plan(&store, &specs)?;

  let by_pin = the_runs::list::resolve(&store, &format!("{}#1", plan::pin_name("demo", "demo", "loso")))?;
  let by_prefix = the_runs::list::resolve(&store, &format!("{}#0", &key.to_hex()[..10]))?;

  assert_eq!(by_pin, testing::key(&specs[1])?);
  assert_eq!(by_prefix, testing::key(&specs[0])?);
  assert!(
    the_runs::list::resolve(&store, "plan.demo.demo.loso#9").is_err(),
    "no such place"
  );

  Ok(())
}

#[test]
fn a_plan_is_found_by_its_pin_name_its_key_or_a_prefix_and_a_name_nothing_answers_is_refused() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let key = testing::plan(&store, &three())?;

  let by_pin = the_runs::list::plan_key(&store, &plan::pin_name("demo", "demo", "loso"))?;
  let by_key = the_runs::list::plan_key(&store, &key.to_hex())?;
  let by_prefix = the_runs::list::plan_key(&store, &key.to_hex()[..10])?;

  assert_eq!((by_pin, by_key, by_prefix), (key, key, key));

  match the_runs::list::plan_key(&store, "plan.other") {
    Err(the_runs::RunsError::UnknownRun { id }) => assert_eq!(id, "plan.other", "the refusal names the plan asked for"),
    other => return Err(format!("an unknown plan answered {other:?}").into()),
  }

  Ok(())
}
