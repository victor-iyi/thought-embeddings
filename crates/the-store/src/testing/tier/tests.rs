//! Tests of the counting slow tier: it answers as the tier it wraps, counts each call once and overlaps calls.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Barrier;
use std::time::{Duration, Instant};

use super::{Probe, SlowTier, kind};
use crate::testing::TestResult;
use crate::{Artifact, Claim, Determinism, DirTier, Key, Producer, Recipe, Store, Tier};

/// One artifact in a store of its own, and the directory the store keeps it in.
fn artifact(label: &str) -> Result<(tempfile::TempDir, Artifact), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let recipe = Recipe::new(label, Producer::built_in("slow-tier-test", "1"));

  let (artifact, _) = Store::open(root.path())?.get_or_create(&recipe, Determinism::Exact, |dir| {
    std::fs::write(dir.join("a.txt"), "alpha")?;
    Ok(())
  })?;

  Ok((root, artifact))
}

/// The key of a recipe nothing was ever produced for.
fn absent_key(label: &str) -> Key {
  Recipe::new(label, Producer::built_in("slow-tier-test", "1")).key()
}

/// A moment no test outlives (the year 2100), so a claim is live and the same on every call.
const FAR_FUTURE_MS: u64 = 4_102_444_800_000;

/// A live claim of `owner`.
fn claim(owner: &str) -> Claim {
  Claim {
    owner: owner.to_owned(),
    host: "host".to_owned(),
    pid: 1,
    expires_unix_ms: FAR_FUTURE_MS,
    note: b"note".to_vec(),
  }
}

/// Everything a tier answers to a fixed script of calls, as text, so two tiers compare as equal or not.
fn script(tier: &dyn Tier, artifact: &Artifact, absent: &Key) -> Result<Vec<String>, Box<dyn std::error::Error>> {
  let key = artifact.key();
  let mut answers = Vec::new();

  answers.push(format!("{:?}", tier.has(&key)?));
  answers.push(format!("{:?}", tier.manifest(&key)?));

  tier.publish(&artifact.manifest, &artifact.dir)?;
  tier.publish(&artifact.manifest, &artifact.dir)?;
  tier.replace(&artifact.manifest, &artifact.dir)?;

  answers.push(format!("{:?}", tier.has(&key)?));
  answers.push(format!("{:?}", tier.manifest(&key)?));
  answers.push(format!("{:?}", tier.manifest(absent)?));

  let dest = tempfile::tempdir()?;
  answers.push(format!("{:?}", tier.fetch(&key, dest.path())?));
  answers.push(std::fs::read_to_string(dest.path().join("a.txt"))?);
  answers.push(format!("{:?}", tier.fetch(absent, tempfile::tempdir()?.path())?));

  answers.push(format!("{:?}", tier.claim("job", &claim("one"))?));
  answers.push(format!("{:?}", tier.claim("job", &claim("two"))?));
  answers.push(format!("{:?}", tier.request("job", b"please")?));
  answers.push(format!("{:?}", tier.renew("job", &claim("one"))?));
  answers.push(format!(
    "{:?}",
    tier
      .claims()?
      .iter()
      .map(|(name, claim)| (name.clone(), claim.owner.clone()))
      .collect::<Vec<_>>()
  ));

  tier.release("job", "one")?;
  answers.push(format!("{:?}", tier.claims()?.len()));

  Ok(answers)
}

#[test]
fn a_slow_tier_answers_every_method_as_the_tier_it_wraps() -> TestResult {
  let (_root, artifact) = artifact("slow.answers")?;
  let other = absent_key("slow.absent");
  let (bare_drive, slow_drive) = (tempfile::tempdir()?, tempfile::tempdir()?);

  let bare = DirTier::open(bare_drive.path())?;
  let slow = SlowTier::new(DirTier::open(slow_drive.path())?, Probe::new(Duration::ZERO));

  let from_bare = script(&bare, &artifact, &other)?;
  let from_slow = script(&slow, &artifact, &other)?;

  assert_eq!(from_slow, from_bare);
  assert!(
    from_bare.iter().any(|answer| answer.contains("Mine")),
    "the script reached the claims: {from_bare:?}"
  );
  assert!(slow.describe().starts_with("slow dir:"), "{}", slow.describe());

  Ok(())
}

#[test]
fn every_call_is_counted_once_under_its_kind() -> TestResult {
  let (_root, artifact) = artifact("slow.counts")?;
  let other = absent_key("slow.counts.absent");
  let drive = tempfile::tempdir()?;
  let slow = SlowTier::new(DirTier::open(drive.path())?, Probe::default());

  script(&slow, &artifact, &other)?;
  let _ = slow.describe();
  let _ = slow.describe();

  let counts = slow.probe().counts();

  assert_eq!(counts.get(kind::HAS), Some(&2));
  assert_eq!(counts.get(kind::MANIFEST), Some(&3));
  assert_eq!(counts.get(kind::FETCH), Some(&2));
  assert_eq!(counts.get(kind::PUBLISH), Some(&3), "publish twice and replace once");
  assert_eq!(counts.get(kind::CLAIM), Some(&2));
  assert_eq!(counts.get(kind::RENEW), Some(&1));
  assert_eq!(counts.get(kind::RELEASE), Some(&1));
  assert_eq!(counts.get(kind::CLAIMS), Some(&2));
  assert_eq!(counts.get(kind::REQUEST), Some(&1));
  assert_eq!(counts.len(), 9, "{counts:?}");
  assert_eq!(slow.probe().total(), 17, "describe is not a call");

  Ok(())
}

#[test]
fn a_call_takes_at_least_the_latency_and_none_without_it() {
  let latency = Duration::from_millis(20);
  let slow = Probe::new(latency);

  assert_eq!(slow.latency(), latency);

  let started = Instant::now();
  slow.call(kind::HAS, || ());

  assert!(
    started.elapsed() >= latency,
    "a call returned before its latency: {:?}",
    started.elapsed()
  );

  let quick = Probe::default();

  assert_eq!(quick.latency(), Duration::ZERO);
  assert_eq!(quick.call(kind::HAS, || 5), 5);
}

#[test]
fn calls_on_many_threads_overlap_and_a_nested_call_does_not_deadlock() -> TestResult {
  use rayon::prelude::*;

  let mut counts = Vec::new();

  for threads in [1, 8] {
    let probe = Probe::new(Duration::from_millis(1));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;

    pool.install(|| {
      (0..64).into_par_iter().for_each(|index| {
        probe.call(if index % 2 == 0 { kind::HAS } else { kind::FETCH }, || ());
      });
    });

    counts.push((probe.counts(), probe.total()));
  }

  assert_eq!(
    counts[0], counts[1],
    "counts are sums by kind, whatever the thread count"
  );
  assert_eq!(counts[0].1, 64);
  assert_eq!(counts[0].0.get(kind::HAS), Some(&32));

  // Four calls that wait for one another can only finish if they are in flight together.
  let probe = Probe::default();
  let barrier = Barrier::new(4);

  std::thread::scope(|scope| {
    for _ in 0..4 {
      scope.spawn(|| probe.call(kind::HAS, || barrier.wait()));
    }
  });

  assert_eq!(probe.most_in_flight(), 4);
  assert_eq!(probe.most_in_flight_of(kind::HAS), 4);
  assert_eq!(probe.most_in_flight_of(kind::FETCH), 0);

  // A call made inside the work of another takes the counter lock again.
  let nested = probe.call(kind::MANIFEST, || probe.call(kind::FETCH, || 9));

  assert_eq!(nested, 9);
  assert_eq!(probe.total(), 6);

  Ok(())
}

#[test]
fn a_panicking_call_leaves_nothing_in_flight() {
  let probe = Probe::default();

  let outcome = catch_unwind(AssertUnwindSafe(|| {
    probe.call(kind::HAS, || -> () { panic!("the work failed") });
  }));

  assert!(outcome.is_err());
  assert_eq!(probe.count(kind::HAS), 1, "the call was counted before it failed");

  // Were the first call still counted as running, this one would make two.
  probe.call(kind::HAS, || ());

  assert_eq!(probe.most_in_flight_of(kind::HAS), 1);
  assert_eq!(probe.most_in_flight(), 1);
}
