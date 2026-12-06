//! The lanes, the runtime flag, values per process, `apart` after a fork, the lock order of a call that fans out
//! from inside `apart`, and the debug assertions at the store's entry points and waits.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use super::*;
use crate::apart::{Pools, give_back_in, lend_in};
use crate::testing::TestResult;
use crate::{Determinism, Outcome, Producer, Recipe, Store};

/// The jobs a producer fans out to the leaf lane from inside `apart`.
const FANOUT: usize = 16;

/// A process id that stands for a parent in the fork tests.
const PARENT: u32 = 1;

/// A process id that stands for that parent's forked child.
const CHILD: u32 = 2;

/// The message a panic carried.
fn message(payload: &(dyn Any + Send)) -> String {
  payload
    .downcast_ref::<String>()
    .cloned()
    .or_else(|| payload.downcast_ref::<&str>().map(|text| (*text).to_owned()))
    .unwrap_or_default()
}

/// Runs `work` on a fresh thread marked as a runtime thread: its value, or the message it panicked with.
fn on_a_runtime_thread<T: Send>(work: impl FnOnce() -> T + Send) -> Result<T, String> {
  std::thread::scope(|scope| {
    scope
      .spawn(|| {
        mark_runtime_thread();

        catch_unwind(AssertUnwindSafe(work)).map_err(|payload| message(&*payload))
      })
      .join()
      .unwrap_or_else(|payload| Err(message(&*payload)))
  })
}

/// Asserts that `outcome` is a panic whose message names `what` in backticks.
fn assert_caught<T>(outcome: Result<T, String>, what: &str) {
  match outcome {
    Ok(_) => panic!("`{what}` ran on a runtime thread without a panic"),
    Err(text) => assert!(text.contains(&format!("`{what}`")), "the panic names `{what}`: {text}"),
  }
}

#[test]
fn lanes_have_their_sizes_and_threads_know_their_lane() {
  for lane in [Lane::Leaf, Lane::Call] {
    let pool = pool(lane);

    assert_eq!(pool.current_num_threads(), lane_threads(lane), "{lane:?}");

    let seen = pool.broadcast(|_| (super::lane(), std::thread::current().name().map(str::to_owned)));

    for (known, name) in seen {
      assert_eq!(known, Some(lane));
      assert!(name.is_some_and(|name| name.starts_with(&format!("the-store {}", lane.name()))));
    }
  }

  assert_eq!(super::lane(), None, "the test's own thread is on no lane");
}

#[test]
fn a_knob_out_of_range_is_clamped_and_garbage_is_the_default() {
  assert_eq!(lane_threads_from(Lane::Leaf, None), 16);
  assert_eq!(lane_threads_from(Lane::Call, None), 8);

  assert_eq!(lane_threads_from(Lane::Leaf, Some("".into())), 16, "empty");
  assert_eq!(lane_threads_from(Lane::Leaf, Some("many".into())), 16, "garbage");
  assert_eq!(lane_threads_from(Lane::Leaf, Some("-3".into())), 16, "negative");
  assert_eq!(lane_threads_from(Lane::Leaf, Some("0".into())), 1, "below the range");
  assert_eq!(lane_threads_from(Lane::Leaf, Some("65".into())), 64, "above the range");
  assert_eq!(lane_threads_from(Lane::Leaf, Some(" 9 ".into())), 9, "spaces around");
  assert_eq!(lane_threads_from(Lane::Call, Some("33".into())), 32);
  assert_eq!(lane_threads_from(Lane::Call, Some("5".into())), 5);
}

#[test]
fn on_runtime_is_false_until_a_thread_is_marked() {
  let (before, after) = std::thread::scope(|scope| {
    scope
      .spawn(|| {
        let before = on_runtime();
        mark_runtime_thread();

        (before, on_runtime())
      })
      .join()
  })
  .expect("the thread runs");

  assert!(!before);
  assert!(after);
  assert!(!on_runtime(), "marking one thread leaves the others alone");
}

#[test]
fn a_value_per_process_is_built_again_after_a_pid_change() -> Result<(), ()> {
  let cell = PerProcess::<usize>::new();
  let builds = AtomicUsize::new(0);
  let build = || Ok::<_, ()>(builds.fetch_add(1, Ordering::SeqCst));

  let first = cell.get_at(PARENT, build)?;
  let again = cell.get_at(PARENT, build)?;

  assert!(std::ptr::eq(first, again), "built once in one process");

  let child = cell.get_at(CHILD, build)?;

  assert!(!std::ptr::eq(first, child), "a child builds its own");
  assert_eq!((*first, *child), (0, 1));
  assert!(std::ptr::eq(child, cell.get_at(CHILD, build)?));
  assert_eq!(builds.load(Ordering::SeqCst), 2);

  Ok(())
}

#[test]
fn apart_pools_are_built_again_in_a_forked_child() -> std::io::Result<()> {
  let all = Mutex::new(Pools::new());
  let returned = Condvar::new();
  let counts = || all.lock().expect("no holder panicked").counts();

  let idle = lend_in(&all, &returned, PARENT, 2)?;
  let held = lend_in(&all, &returned, PARENT, 2)?;
  give_back_in(&all, &returned, PARENT, idle);

  assert_eq!(counts(), (2, 2, 1), "two built, one lent, one idle");

  let fresh = lend_in(&all, &returned, CHILD, 2)?;

  assert_eq!(
    counts(),
    (1, 2, 0),
    "the child forgot the parent's pools and built its own"
  );

  give_back_in(&all, &returned, CHILD, held);

  assert_eq!(
    counts(),
    (1, 2, 0),
    "a pool lent before the fork is forgotten when given back after it"
  );

  give_back_in(&all, &returned, CHILD, fresh);

  assert_eq!(counts(), (1, 0, 1));

  Ok(())
}

#[test]
fn two_call_lane_tasks_on_one_key_fan_out_to_the_leaf_lane_from_inside_apart() -> TestResult {
  for (calls, leaves) in [(1, 1), (1, FANOUT), (2, 1), (2, FANOUT)] {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let recipe = Recipe::new("io.fanout", Producer::built_in("io-test", "1"));
    let call = build_lane(Lane::Call, calls)?;
    let leaf = build_lane(Lane::Leaf, leaves)?;
    let produced = AtomicUsize::new(0);
    let outcomes = Mutex::new(Vec::new());

    let task = || {
      let outcome = store.get_or_create(&recipe, Determinism::Exact, |dir: &Path| {
        produced.fetch_add(1, Ordering::SeqCst);

        let written = Mutex::new(Ok(()));

        leaf.scope(|scope| {
          for job in 0..FANOUT {
            let written = &written;

            scope.spawn(move |_| {
              if let Err(error) = std::fs::write(dir.join(format!("{job}.txt")), job.to_string()) {
                *written.lock().expect("no writer panicked") = Err(error);
              }
            });
          }
        });

        Ok(written.into_inner().expect("no writer panicked")?)
      });

      outcomes
        .lock()
        .expect("no task panicked")
        .push(outcome.map(|(_, outcome)| outcome));
    };

    call.scope(|scope| {
      scope.spawn(|_| task());
      scope.spawn(|_| task());
    });

    let mut outcomes = outcomes
      .into_inner()
      .expect("no task panicked")
      .into_iter()
      .collect::<Result<Vec<_>, _>>()?;
    outcomes.sort_by_key(|outcome| matches!(outcome, Outcome::Hit));

    assert_eq!(
      outcomes,
      [Outcome::Created, Outcome::Hit],
      "{calls} call threads, {leaves} leaf threads"
    );
    assert_eq!(produced.load(Ordering::SeqCst), 1, "the producer ran once");
  }

  Ok(())
}

#[cfg(debug_assertions)]
mod caught {
  //! Each debug assertion of the rules: a blocking call on a runtime thread, and `apart` on a leaf thread.

  use std::time::Duration;

  use super::*;
  use crate::{Cancel, Claim, DirTier, Key, Tier};

  #[test]
  fn a_runtime_thread_that_acquires_blocking_is_caught() {
    let permits = Permits::new(1);

    assert_caught(
      on_a_runtime_thread(|| drop(permits.acquire_blocking())),
      "Permits::acquire_blocking",
    );
  }

  #[test]
  fn a_leaf_thread_that_enters_apart_is_caught() -> std::io::Result<()> {
    let leaf = build_lane(Lane::Leaf, 1)?;
    let caught = leaf.install(|| catch_unwind(|| crate::apart(|| 1)).map_err(|payload| message(&*payload)));

    match caught {
      Ok(_) => panic!("`apart` ran on a leaf thread without a panic"),
      Err(text) => assert!(text.contains("`apart`"), "the panic names `apart`: {text}"),
    }

    let call = build_lane(Lane::Call, 1)?;

    assert_eq!(
      call.install(|| crate::apart(|| 1))?,
      1,
      "the call lane enters `apart` like any thread"
    );

    Ok(())
  }

  #[test]
  fn a_runtime_thread_that_calls_store_get_is_caught() -> TestResult {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let key = Key::from(blake3::hash(b"missing"));

    assert_caught(on_a_runtime_thread(|| drop(store.get(&key))), "Store::get");

    Ok(())
  }

  #[test]
  fn a_runtime_thread_that_calls_get_or_create_is_caught() -> TestResult {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let recipe = Recipe::new("io.caught", Producer::built_in("io-test", "1"));
    let call = || drop(store.get_or_create(&recipe, Determinism::Exact, |_| Ok(())));

    assert_caught(on_a_runtime_thread(call), "Store::get_or_create");

    Ok(())
  }

  #[test]
  fn a_runtime_thread_that_calls_get_or_create_prehashed_is_caught() -> TestResult {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let recipe = Recipe::new("io.caught", Producer::built_in("io-test", "1"));
    let call = || drop(store.get_or_create_prehashed(&recipe, Determinism::Exact, |_| Ok(Vec::new())));

    assert_caught(on_a_runtime_thread(call), "Store::get_or_create_prehashed");

    Ok(())
  }

  #[test]
  fn a_runtime_thread_that_calls_create_keyed_after_is_caught() -> TestResult {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let recipe = Recipe::new("io.caught", Producer::built_in("io-test", "1"));
    let call = || drop(store.create_keyed_after("hint", Determinism::Exact, |_| Ok((recipe.clone(), Vec::new()))));

    assert_caught(on_a_runtime_thread(call), "Store::create_keyed_after");

    Ok(())
  }

  #[test]
  fn every_dir_tier_call_on_a_runtime_thread_is_caught() -> TestResult {
    let root = tempfile::tempdir()?;
    let drive = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let tier = DirTier::open(drive.path())?;
    let recipe = Recipe::new("io.tier", Producer::built_in("io-test", "1"));
    let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
      std::fs::write(dir.join("a.txt"), "a")?;
      Ok(())
    })?;
    let key = artifact.key();
    let manifest = store.manifest(&key)?.ok_or("the artifact has a manifest")?;
    let dir = root.path().join("unused");
    let dest = root.path().join("fetched");
    let claim = Claim {
      owner: "io-test".into(),
      host: "here".into(),
      pid: 1,
      expires_unix_ms: u64::MAX,
      note: Vec::new(),
    };

    let calls: [(&str, &(dyn Fn() + Sync)); 10] = [
      ("DirTier::has", &|| drop(tier.has(&key))),
      ("DirTier::manifest", &|| drop(tier.manifest(&key))),
      ("DirTier::fetch", &|| drop(tier.fetch(&key, &dest))),
      ("DirTier::publish", &|| drop(tier.publish(&manifest, &dir))),
      ("DirTier::replace", &|| drop(tier.replace(&manifest, &dir))),
      ("DirTier::claim", &|| drop(tier.claim("job", &claim))),
      ("DirTier::renew", &|| drop(tier.renew("job", &claim))),
      ("DirTier::release", &|| drop(tier.release("job", "io-test"))),
      ("DirTier::claims", &|| drop(tier.claims())),
      ("DirTier::request", &|| drop(tier.request("job", b"stop"))),
    ];

    for (what, call) in calls {
      assert_caught(on_a_runtime_thread(call), what);
    }

    Ok(())
  }

  #[test]
  fn a_runtime_thread_that_waits_on_a_cancel_is_caught() {
    let cancel = Cancel::new();
    cancel.cancel();

    assert_caught(on_a_runtime_thread(|| cancel.wait()), "Cancel::wait");
  }

  #[test]
  fn a_runtime_thread_that_waits_on_a_cancel_with_a_timeout_is_caught() {
    let cancel = Cancel::new();
    cancel.cancel();

    assert_caught(
      on_a_runtime_thread(|| cancel.wait_timeout(Duration::ZERO)),
      "Cancel::wait_timeout",
    );
  }

  #[test]
  fn a_runtime_thread_that_parks_is_caught() {
    assert_caught(on_a_runtime_thread(|| crate::wait::park_on(async {})), "wait::park_on");
  }

  #[test]
  fn a_runtime_thread_that_enters_apart_is_caught() {
    assert_caught(on_a_runtime_thread(|| crate::apart(|| 1)), "apart");
  }

  #[test]
  fn a_leaf_thread_that_waits_on_anything_but_hash_is_caught() -> std::io::Result<()> {
    let leaf = build_lane(Lane::Leaf, 1)?;
    let permits = Permits::new(1);
    let cancel = Cancel::new();
    cancel.cancel();

    // Each call, and what its panic must name.
    let calls: [(&str, &(dyn Fn() + Sync)); 4] = [
      ("nothing but a HASH permit", &|| drop(permits.acquire_blocking())),
      ("`Cancel::wait`", &|| cancel.wait()),
      ("`Cancel::wait_timeout`", &|| {
        let _ = cancel.wait_timeout(Duration::ZERO);
      }),
      ("`wait::park_on`", &|| crate::wait::park_on(async {})),
    ];

    for (named, call) in calls {
      let caught = leaf.install(|| catch_unwind(AssertUnwindSafe(call)).map_err(|payload| message(&*payload)));

      match caught {
        Ok(()) => panic!("{named}: ran on a leaf thread without a panic"),
        Err(text) => assert!(text.contains(named), "the panic names {named}: {text}"),
      }
    }

    let hashing = leaf.install(|| catch_unwind(|| drop(HASH.acquire_blocking())));

    assert!(hashing.is_ok(), "a leaf thread may take a HASH permit");

    Ok(())
  }
}
