//! Pins move over a run's life as retention says, a collection afterwards leaves exactly the record, the bill and the
//! report, `rm` forgets without erasing, and `prune` names what its filters and the local areas' rules select, changing
//! nothing unless asked.

mod common;

use std::collections::BTreeSet;
use std::time::{Duration, SystemTime};

use the_runs::RunsError;
use the_runs::list::State;
use the_runs::live::{self, Live, Opened};
use the_runs::pins::{self, Keep, Pin, PruneOptions};
use the_runs::testing::{self, Ending, Synthetic};
use the_store::{GcOptions, Key, Store};

use common::Checked;

/// The names of `run`'s pins.
fn pin_names(store: &Store, run: &Key) -> Result<BTreeSet<String>, RunsError> {
  Ok(pins::of_run(store, run)?.into_iter().map(|(name, _)| name).collect())
}

/// The names `pins` give `run`.
fn named(run: &Key, pins: &[Pin]) -> BTreeSet<String> {
  pins.iter().map(|pin| pin.name(run)).collect()
}

#[test]
fn pins_move_as_retention_says_and_a_collection_leaves_the_record_the_bill_and_the_report() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  // While a run is kept and unfinished: its bill, its head and its newest state.
  let stopped = testing::run(
    &store,
    &Synthetic {
      ending: Ending::Stopped,
      seed: 2,
      ..Synthetic::default()
    },
  )?;
  assert_eq!(
    pin_names(&store, &stopped)?,
    named(&stopped, &[Pin::Inputs, Pin::Head, Pin::Last])
  );

  // Finished: the record, the bill and the report; the head, best and last pins are gone.
  let finished = testing::run(&store, &Synthetic::default())?;
  assert_eq!(
    pin_names(&store, &finished)?,
    named(&finished, &[Pin::Record, Pin::Inputs, Pin::Report])
  );

  // With `keep = "all"` every full state stays pinned by its unit.
  let all = testing::run(
    &store,
    &Synthetic {
      keep: Keep::All,
      seed: 3,
      ..Synthetic::default()
    },
  )?;
  assert_eq!(
    pin_names(&store, &all)?,
    named(
      &all,
      &[Pin::Record, Pin::Inputs, Pin::Report, Pin::State(10), Pin::State(20)]
    )
  );

  // Forget the other two, then collect: only the finished run's record, bill and report stay.
  pins::forget(&store, &stopped)?;
  pins::forget(&store, &all)?;

  let collected = store.gc(GcOptions {
    apply: true,
    min_age: Duration::ZERO,
    ..GcOptions::default()
  })?;
  assert!(collected.applied);

  let bill = store
    .pinned(&Pin::Inputs.name(&finished))?
    .ok_or("the bill is pinned")?;
  let report = store
    .pinned(&Pin::Report.name(&finished))?
    .ok_or("the report is pinned")?;
  let kept: BTreeSet<Key> = store.keys()?.into_iter().collect();

  assert_eq!(kept, BTreeSet::from([finished, bill, report]));

  Ok(())
}

#[test]
fn forget_clears_every_pin_and_the_live_folder_and_refuses_a_live_run() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  let stopped = testing::run(
    &store,
    &Synthetic {
      ending: Ending::Stopped,
      ..Synthetic::default()
    },
  )?;
  let keys_before = store.keys()?;

  let forgot = pins::forget(&store, &stopped)?;
  assert!(forgot.live, "the live folder went");
  assert_eq!(forgot.pins.len(), 3);
  assert!(pin_names(&store, &stopped)?.is_empty());
  assert!(!live::folder(&store, &stopped)?.exists());
  assert_eq!(store.keys()?, keys_before, "no artifact was deleted");

  let running = testing::run(
    &store,
    &Synthetic {
      ending: Ending::Running,
      seed: 9,
      ..Synthetic::default()
    },
  )?;
  assert!(matches!(pins::forget(&store, &running), Err(RunsError::LiveRun { .. })));
  assert!(!pin_names(&store, &running)?.is_empty(), "nothing was changed");

  testing::release(&running);

  Ok(())
}

#[test]
fn prune_names_scratch_and_failed_runs_and_changes_nothing_until_applied() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  let scratch = testing::run(
    &store,
    &Synthetic {
      scratch: true,
      ending: Ending::Stopped,
      seed: 1,
      ..Synthetic::default()
    },
  )?;
  let failed = testing::run(
    &store,
    &Synthetic {
      ending: Ending::Failed,
      seed: 2,
      ..Synthetic::default()
    },
  )?;
  let kept = testing::run(
    &store,
    &Synthetic {
      ending: Ending::Stopped,
      seed: 3,
      ..Synthetic::default()
    },
  )?;
  let running = testing::run(
    &store,
    &Synthetic {
      scratch: true,
      ending: Ending::Running,
      seed: 4,
      ..Synthetic::default()
    },
  )?;

  let options = PruneOptions {
    scratch: true,
    failed: true,
    ..PruneOptions::default()
  };

  let report = pins::prune(&store, &options)?;
  let named: BTreeSet<Key> = report.runs.iter().map(|pruned| pruned.run).collect();

  assert_eq!(
    named,
    BTreeSet::from([scratch, failed]),
    "never a live run, never one no filter names"
  );
  assert!(!report.applied && report.collectable.is_none());
  assert!(!pin_names(&store, &scratch)?.is_empty(), "a report changes nothing");

  let young = pins::prune(
    &store,
    &PruneOptions {
      older_than: Some(Duration::from_hours(24)),
      ..options.clone()
    },
  )?;
  assert!(young.runs.is_empty(), "both are younger than a day");

  let applied = pins::prune(&store, &PruneOptions { apply: true, ..options })?;
  assert!(applied.applied && applied.collectable.is_some());

  for run in [scratch, failed] {
    assert!(pin_names(&store, &run)?.is_empty());
    assert!(!live::folder(&store, &run)?.exists());
  }

  assert!(!pin_names(&store, &kept)?.is_empty());
  assert!(!pin_names(&store, &running)?.is_empty());
  assert_eq!(
    the_runs::list(&store)?
      .iter()
      .find(|summary| summary.key == running)
      .map(|summary| summary.state),
    Some(State::Running)
  );

  testing::release(&running);

  Ok(())
}

#[test]
fn prune_removes_stale_live_folders_old_tuning_folders_and_old_partial_downloads() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  // A live folder no pin names (a run that was forgotten), and a stopped run whose pins keep its folder.
  let orphan = testing::key(&Synthetic {
    seed: 77,
    ..Synthetic::default()
  })?;
  let Opened::Mine(held) = Live::open(&store, &orphan)? else {
    return Err("busy".into());
  };
  drop(held);

  let stopped = testing::run(
    &store,
    &Synthetic {
      ending: Ending::Stopped,
      ..Synthetic::default()
    },
  )?;

  let compute = store.local(the_store::areas::COMPUTE)?;
  let downloads = store.local(the_store::areas::DOWNLOADS)?;
  for folder in ["current", "gone"] {
    std::fs::create_dir_all(compute.join(folder))?;
    std::fs::write(compute.join(folder).join("tuned.json"), "{}")?;
  }
  std::fs::write(downloads.join("weights.part"), "half")?;

  let options = |days: u64| PruneOptions {
    local: Some(vec!["current".to_owned()]),
    now: SystemTime::now() + Duration::from_hours(24 * days),
    ..PruneOptions::default()
  };

  let soon = pins::prune(&store, &options(1))?;
  assert!(
    soon.stale.is_empty() && soon.tuning.is_empty() && soon.downloads.is_empty(),
    "nothing is old yet"
  );

  let week = pins::prune(&store, &options(8))?;
  assert_eq!(
    week.stale,
    [live::folder(&store, &orphan)?],
    "a stopped run's folder is kept by its pins"
  );
  assert!(week.tuning.is_empty(), "a tuning folder is kept 30 days");
  assert_eq!(week.downloads, [downloads.join("weights.part")]);
  assert!(week.areas.contains_key("live"), "each area's size is reported");

  let month = pins::prune(
    &store,
    &PruneOptions {
      apply: true,
      ..options(31)
    },
  )?;
  assert_eq!(
    month.tuning,
    [compute.join("gone")],
    "only the folder no device reports"
  );

  assert!(!live::folder(&store, &orphan)?.exists());
  assert!(live::folder(&store, &stopped)?.exists());
  assert!(!compute.join("gone").exists() && compute.join("current").exists());
  assert!(!downloads.join("weights.part").exists());

  Ok(())
}

#[test]
fn prune_leaves_a_named_run_whose_lock_is_held_and_goes_on() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  let held = testing::run(
    &store,
    &Synthetic {
      ending: Ending::Failed,
      seed: 21,
      ..Synthetic::default()
    },
  )?;
  let failed = testing::run(
    &store,
    &Synthetic {
      ending: Ending::Failed,
      seed: 22,
      ..Synthetic::default()
    },
  )?;

  // A trainer takes the lock after the run failed; its status still says failed, so a listing names it.
  let Opened::Mine(lock) = Live::open(&store, &held)? else {
    return Err("the failed run's lock is free".into());
  };

  let options = PruneOptions {
    failed: true,
    apply: true,
    ..PruneOptions::default()
  };
  let report = pins::prune(&store, &options)?;
  let pruned: BTreeSet<Key> = report.runs.iter().map(|pruned| pruned.run).collect();

  assert_eq!(
    pruned,
    BTreeSet::from([failed]),
    "the held run is left out of the report"
  );
  assert!(
    report.applied && report.collectable.is_some(),
    "the rest of the prune ran"
  );
  assert!(pin_names(&store, &failed)?.is_empty());
  assert!(!pin_names(&store, &held)?.is_empty(), "the held run keeps its pins");
  assert!(live::folder(&store, &held)?.exists(), "and its live folder");

  drop(lock);
  Ok(())
}
