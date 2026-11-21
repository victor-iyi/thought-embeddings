//! The routes that read the scan's list: once the scan thread caught up with the store, `now`, `runs`, `devices` and
//! `library` list no run, read no plan and open no run, and answer as a server that read the store itself.

use std::collections::BTreeSet;
use std::sync::Arc;

use the_runs::testing::{self, Synthetic};
use the_store::Store;

use super::{Checked, ask, counts, live_run, shared_over};
use crate::http::{Limits, Shared};
use crate::stream::Tailer;

/// The routes a home page and its tabs ask, by the scan's list.
const SCANNED: [&str; 5] = ["now", "runs", "runs?state=running&q=s", "devices", "library"];

/// A plan of three finished runs in `store`.
fn three_planned(store: &Store, seed: u64) -> Checked {
  let specs: Vec<Synthetic> = (0..3)
    .map(|at| Synthetic {
      seed: seed + at,
      held_out: format!("S0{}", at + 1),
      ..Synthetic::default()
    })
    .collect();
  let _ = testing::plan(store, &specs)?;

  Ok(())
}

/// The `holders` of a devices reply: the sample beside them is read fresh each time.
fn holders(shared: &Arc<Shared>) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
  let reply: serde_json::Value = serde_json::from_slice(&ask(shared, "devices")?.body)?;

  Ok(reply["holders"].clone())
}

#[test]
fn now_and_runs_list_nothing_and_parse_no_plan_when_the_scan_holds_them() -> Checked {
  let (_root, store, mut attempt) = live_run(2701, 10)?;
  attempt.work(4)?;
  three_planned(&store, 2702)?;
  let shared = shared_over(&store, Limits::default())?;
  let tailer = Tailer::start(Arc::clone(&shared))?;
  let (_, _stream) = shared.hub.subscribe(BTreeSet::new()).ok_or("a stream opens")?;

  // The first round reads what nothing held yet: the plan, and the live run's view.
  for target in SCANNED {
    assert_eq!(ask(&shared, target)?.status, 200, "{target}");
  }

  let before = counts::of(store.root());
  let answers: Vec<Vec<u8>> = SCANNED
    .iter()
    .map(|target| ask(&shared, target).map(|answer| answer.body))
    .collect::<Result<_, _>>()?;
  let scanned_holders = holders(&shared)?;
  let counted = counts::of(store.root());

  tailer.stop()?;

  println!(
    "the second round of {} routes: {} listings, {} plan reads, {} opens",
    SCANNED.len(),
    counted.listings - before.listings,
    counted.plans - before.plans,
    counted.opens - before.opens
  );
  assert_eq!(counted.listings - before.listings, 0, "no route lists the runs");
  assert_eq!(counted.plans - before.plans, 0, "no route reads a plan");
  assert_eq!(counted.opens - before.opens, 0, "no route opens a run");

  // The same answers as a server with no scan, which reads the store for each.
  let fresh = shared_over(&store, Limits::default())?;

  for (target, scanned) in SCANNED.iter().zip(&answers) {
    if *target == "devices" {
      continue;
    }

    let read = ask(&fresh, target)?.body;
    assert_eq!(
      String::from_utf8_lossy(scanned),
      String::from_utf8_lossy(&read),
      "{target}: the scan's answer is the store's"
    );
  }

  assert_eq!(scanned_holders, holders(&fresh)?, "the devices' holders");

  Ok(())
}

#[test]
fn a_scan_answers_after_a_write_with_the_write() -> Checked {
  let (_root, store, mut attempt) = live_run(2711, 10)?;
  let shared = shared_over(&store, Limits::default())?;
  let tailer = Tailer::start(Arc::clone(&shared))?;
  let _ = ask(&shared, "now")?;

  // Written, then asked at once: the scan's pass reads the new summary, and its tail gives the view the new lines
  // before it answers.
  attempt.work(3)?;
  attempt.seal(the_runs::event::Why::Cadence)?;
  let now = ask(&shared, "now")?;
  let runs = ask(&shared, "runs")?;

  tailer.stop()?;

  let fresh = shared_over(&store, Limits::default())?;
  assert_eq!(
    String::from_utf8_lossy(&now.body),
    String::from_utf8_lossy(&ask(&fresh, "now")?.body)
  );
  assert_eq!(
    String::from_utf8_lossy(&runs.body),
    String::from_utf8_lossy(&ask(&fresh, "runs")?.body)
  );

  Ok(())
}

#[test]
fn a_request_lists_for_itself_once_the_scan_thread_left() -> Checked {
  let (_root, store, _attempt) = live_run(2721, 10)?;
  let shared = shared_over(&store, Limits::default())?;
  let tailer = Tailer::start(Arc::clone(&shared))?;
  let _ = ask(&shared, "now")?;
  tailer.stop()?;

  assert!(shared.hub.ask().is_none(), "no scan thread is asked");

  let before = counts::of(store.root()).listings;
  assert_eq!(ask(&shared, "now")?.status, 200);
  assert_eq!(counts::of(store.root()).listings - before, 1, "one listing of its own");

  Ok(())
}
