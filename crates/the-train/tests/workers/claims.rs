//! With claims off two workers on one run leave one chain and the loser takes it over later; workers walk a plan in orders of their own only without claims.

use std::collections::BTreeSet;

use the_compute::NUMERICS_EPOCH;
use the_runs::segment::chain::{self, Sides};
use the_store::{Cancel, DirTier, Key, Store};
use the_train::Plan;
use the_train::matrix::{Steer, order, work, work_with};
use the_train::testing::{HashedText, test_compute};
use the_view::testing;

use super::support::{
  NoClaims, TestResult, assert_clean, forks, held_winner, newcomer, planner, starting_with_the_first_run,
  states_on_tier, through, tier_dir, walked,
};

#[test]
fn with_claims_off_two_workers_on_one_run_leave_one_chain_and_the_one_that_lost_moves_on_then_takes_the_run_over()
-> TestResult {
  let root = testing::tempdir()?;
  let dir = tier_dir(root.path())?;
  let tier = NoClaims(DirTier::open(&dir)?);
  let (_planner, plan) = planner(&root.path().join("planner"), tier.clone(), 2, &[1], &HashedText)?;
  let (first, second) = (&plan.runs[0], &plan.runs[1]);

  // Both names walk the plan starting with its first run, so both workers start on it.
  let (winner, loser) = (
    starting_with_the_first_run("winner"),
    starting_with_the_first_run("loser"),
  );

  let probe = Store::open(root.path().join("probe"))?.with_remote(tier.clone());
  let (winning, gate) = held_winner(root.path(), &dir, &plan, &probe, winner)?;

  let store = Store::open(root.path().join("loser"))?.with_remote(tier.clone());
  let read = Plan::read(&store, &plan.key)?;
  let configure = newcomer(probe.clone(), first.key, winning, gate);
  let steer = Steer {
    lifetime: the_runs::claims::LIFETIME,
    configure: &configure,
  };
  let options = through(&loser, 0);
  let outcome = work_with(
    &store,
    &read,
    &test_compute()?,
    &options,
    &HashedText,
    &Cancel::new(),
    &steer,
  )?;

  assert_eq!(
    outcome.superseded,
    [first.key],
    "the newcomer lost the first run at its first push: {outcome:?}"
  );
  assert_eq!(outcome.finished, [second.key], "and moved on to the next");

  // One chain on the tier, every state on it named by that chain, and the loser's copy known as one.
  let shared = chain::read(&probe, &first.key, NUMERICS_EPOCH, Sides::LocalAndTier)?;
  let named: BTreeSet<Key> = shared
    .links
    .iter()
    .flat_map(|link| [link.state().map(|state| state.key), link.best().map(|best| best.key)])
    .flatten()
    .collect();

  assert!(shared.forks.is_empty(), "no fork on the tier");
  assert!(
    shared
      .links
      .iter()
      .all(|link| link.attempt().is_some_and(|attempt| attempt.number == 1)),
    "every segment on the tier is the first worker's"
  );
  assert!(
    states_on_tier(&dir, &first.key)?
      .iter()
      .all(|state| named.contains(state)),
    "no state of the loser reached the tier"
  );
  assert_eq!(forks(&store, &first.key)?, [], "verify finds no fork");
  assert_clean(&store, &first.key, "after the lost race")?;

  let losers = chain::read(&store, &first.key, NUMERICS_EPOCH, Sides::LocalAndTier)?.losers;
  assert_eq!(losers.len(), 1, "the loser holds one losing copy: {losers:?}");

  // The first worker was killed while held: the store that lost takes its run over.
  let head = shared.head().map(|link| link.ordinal).ok_or("a head")?;
  let again = work(&store, &read, &test_compute()?, &options, &HashedText, &Cancel::new())?;

  assert_eq!(again.finished, [first.key], "{again:?}, the tier's head was {head}");
  assert_eq!(again.hits, [second.key]);

  let aside = std::fs::read_dir(store.root().join("quarantine"))?
    .filter_map(Result::ok)
    .map(|entry| entry.file_name().to_string_lossy().into_owned())
    .any(|name| name.starts_with(&*losers[0].key.to_hex()) && name.contains("aside"));
  let after = chain::read(&store, &first.key, NUMERICS_EPOCH, Sides::LocalAndTier)?;
  let next = after
    .links
    .iter()
    .find(|link| link.ordinal == head + 1)
    .ok_or("a segment after the winner's head")?;

  assert!(aside, "the losing segment is set aside in quarantine");
  assert!(
    next.attempt().is_some_and(|attempt| attempt.number > 1),
    "the segment after the winner's head is the takeover's"
  );
  assert_eq!(forks(&store, &first.key)?, [], "verify finds no fork");
  assert_clean(&store, &first.key, "after the takeover")?;

  Ok(())
}

#[test]
fn with_claims_off_two_owner_names_walk_a_plan_in_two_orders_and_one_name_in_one_and_with_claims_the_plans()
-> TestResult {
  let root = testing::tempdir()?;
  let dir = tier_dir(root.path())?;
  let (planner, plan) = planner(
    &root.path().join("planner"),
    NoClaims(DirTier::open(&dir)?),
    2,
    &[1, 2],
    &HashedText,
  )?;
  let keys = |order: Vec<usize>| order.into_iter().map(|index| plan.runs[index].key).collect::<Vec<_>>();

  let alpha = walked(&planner, &plan, &through("alpha", 0))?;
  let beta = walked(&planner, &plan, &through("beta", 0))?;
  let again = walked(&planner, &plan, &through("alpha", 0))?;

  assert_eq!(
    alpha,
    keys(order(4, "alpha")),
    "a failed run is started once, in the owner's order"
  );
  assert_eq!(beta, keys(order(4, "beta")));
  assert_ne!(alpha, beta, "two names, two orders");
  assert_eq!(alpha, again, "one name, one order");

  // With claims the walk is the plan's, whatever the name.
  let claims = Store::open(planner.root())?.with_remote(DirTier::open(&dir)?);
  let ordered = walked(&claims, &plan, &through("beta", 0))?;

  assert_eq!(ordered, keys((0..4).collect()));

  Ok(())
}
