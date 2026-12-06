//! Workers on stores that share a folder as their tier: a second store that never built the dataset takes a plan by
//! its key and finishes it; a worker killed after it pushed a segment has its run finished by another store; with
//! claims off two workers on one run leave one chain, the loser moves on and later takes the run over; workers walk
//! a plan in orders of their own only without claims; a failed run is not started twice by one call; two slots train
//! as one does; an upload failure fails no run, and its record reaches the tier or the run is listed unpushed; a store
//! holding other text-target bytes under the plan's key refuses the run. In resident mode the runs of one fold share
//! one arena, built once even when two slots start the fold at once, and each ends as it does trained alone; a run
//! that fails gives its arena back.
//!
//! Every plan is the demo catalogue's (`Catalog::read` on the fixture folder), on `cap_readers` built as `demo`, with
//! `HashedText` as the provider. What this machine cannot show: a second machine, and a mount that shows a publish
//! late; the two stores here are two folders of one disk.

#![cfg(unix)]
#![expect(
  clippy::result_large_err,
  reason = "a lifecycle hook returns the crate's `TrainError`, as `Lifecycle::with_hook` takes it"
)]

mod arenas;
mod claims;
mod slots;
mod support;
mod tier;

use std::time::Duration;

use the_store::{Cancel, DirTier, Store};
use the_train::Plan;
use the_train::matrix::{Steer, work_with};
use the_train::testing::{HashedText, test_compute};

use support::{CHILD, NoClaims, Settings, TestResult, set_up, steered, through};

#[test]
fn a_worker_in_a_child_process() -> TestResult {
  // Run as a test of its own, the child does nothing: it works only when a test starts it with its settings.
  let Ok(text) = std::env::var(CHILD) else { return Ok(()) };
  let settings: Settings = serde_json::from_str(&text)?;
  let dir = DirTier::open(&settings.tier)?;

  let store = if settings.claims {
    Store::open(&settings.store)?.with_remote(dir)
  } else {
    Store::open(&settings.store)?.with_remote(NoClaims(dir))
  };
  let options = through(&settings.owner, settings.tier_every);

  let every = settings.every;
  let pause = Duration::from_millis(settings.pause_ms);
  let held = settings.release.clone();
  let configure = set_up(move |life| steered(life, every, pause, held.clone()));
  let steer = Steer {
    lifetime: Duration::from_millis(settings.lifetime_ms),
    configure: &configure,
  };

  let plan = Plan::read(&store, &settings.plan)?;
  let outcome = work_with(
    &store,
    &plan,
    &test_compute()?,
    &options,
    &HashedText,
    &Cancel::new(),
    &steer,
  )?;
  println!("outcome {}", serde_json::to_string(&outcome)?);

  Ok(())
}
