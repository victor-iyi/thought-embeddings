//! The worker's overlaps change nothing it reports: the tail, the run prepared ahead, the slot's one feed pool, the
//! allocator's cleanup on a fold change and the slots `auto` adds. Each overlap on and off, and every slot count, gives
//! the same outcome, reports and scorecards; a run's record and every segment reach the tier before its claim is given
//! back; no key is pushed twice.

use std::error::Error;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use the_compute::{Compute, NUMERICS_EPOCH};
use the_runs::artifacts::{SEGMENT_KIND, report_recipe};
use the_runs::claims::LIFETIME;
use the_store::{Cancel, Key, Store};
use the_view::testing;

use super::early::{BUILT_AHEAD, room};
use super::options::Steering;
use super::prepare::Ahead;
use super::run::{CLEANUPS, above};
use super::slots::Sizing;
use super::tail::Tail;
use super::{Overlap, SlotState, Steer, WorkOptions, WorkOutcome, Worker, work_overlapped, work_with};
use crate::catalog::Catalog;
use crate::error::TrainError;
use crate::evaluate::{HeldOutLeg, embed_leg, score_leg};
use crate::lifecycle::{Lifecycle, Point, find_finished};
use crate::matrix::inputs::{Checked, check};
use crate::matrix::logged::{Event, Logged, pools_seen};
use crate::plan::{Plan, plan};
use crate::recipe::Slots;
use crate::testing::{HashedText, demo_catalogue, demo_plan_options, test_compute};

type TestResult = Result<(), Box<dyn Error>>;

/// The seeds of every plan here.
const SEEDS: [u64; 2] = [1, 2];

/// The delay of the slow tail.
const SLOW_TAIL: Duration = Duration::from_millis(400);

/// The demo readers in a store under `root`, planned through a logged tier with every input pushed: `folds` folds of
/// [`SEEDS`] (one seed when `one_seed`). The tier's log starts empty.
fn planned(root: &Path, folds: usize, one_seed: bool) -> Result<(Store, Plan, Logged), Box<dyn Error>> {
  let tier = Logged::open(&root.join("tier"))?;
  let local = Store::open(root.join("store"))?;
  testing::cap_readers(&local, "demo")?;

  let catalog = Catalog::read(&demo_catalogue())?;
  let seeds = if one_seed { &SEEDS[..1] } else { &SEEDS[..] };
  let options = demo_plan_options(&local, &catalog, folds, seeds, true, true)?;
  let store = local.with_remote(tier.clone());
  let plan = plan(&store, &catalog, "demo", "demo", &options, &HashedText, &Cancel::new())?;

  tier.clear();

  Ok((store, plan, tier))
}

/// `set_up` as a worker's lifecycle set-up: the closure is checked against every lifecycle, whatever it borrows.
fn set_up<F: for<'x> Fn(Lifecycle<'x>) -> Lifecycle<'x> + Sync>(set_up: F) -> F {
  set_up
}

/// A worker's options through the tier, evaluating each run.
fn through_tier() -> WorkOptions {
  WorkOptions {
    remote: true,
    evaluate: true,
    ..WorkOptions::new("tail-test")
  }
}

/// A finished run's report as the store holds it: its key, its selected weights, and each card's scorecard key and
/// JSON, by label. (A record's own bytes name its attempt, so two trainings of one run never share them.)
#[derive(Debug, PartialEq, Eq)]
struct Reported {
  /// The run.
  run: Key,
  /// The selected weights, hashed.
  selected: Key,
  /// The report's key.
  report: Key,
  /// Each card: label, scorecard key, JSON.
  cards: Vec<(String, Key, String)>,
}

/// A plan worked through a logged tier, in a folder its maker keeps.
///
/// # Examples
///
/// [`worked`] makes one; `serial`, `overlapped` and `slow` each hold one for the tests that read it.
struct Worked {
  /// The store.
  store: Store,
  /// The plan.
  plan: Plan,
  /// The tier, with what it answered during the work.
  tier: Logged,
  /// What the worker said.
  outcome: WorkOutcome,
  /// Every run's report.
  reports: Vec<Reported>,
  /// The feed pools the slot handed its runs, by address.
  pools: Vec<usize>,
  /// The claims the tier held when the worker returned.
  claims_left: usize,
  /// Whether the last run's report was in the store when the worker returned.
  last_reported: bool,
  /// Every run's journal as [`journal`] writes it.
  journals: Vec<Vec<String>>,
}

/// The journal of the finished run `run` in `store`: each state line with its weights digest and the bytes of its
/// files, hashed (the JSON ones name the attempt, so by their names only), each selection, and every scalar value but
/// the timings, as bits. System lines, line times and attempt ids are left out: they differ between two trainings.
fn journal(store: &Store, run: &Key) -> Result<Vec<String>, Box<dyn Error>> {
  let reader = the_runs::RunReader::open(store, run, NUMERICS_EPOCH)?;
  let mut lines = Vec::new();

  for read in reader.lines().iter().filter(|read| !read.lost) {
    match &read.line.event {
      the_runs::event::Event::State {
        state,
        weights,
        unit,
        part,
        why,
        ..
      } => {
        let artifact = store.get(state)?.ok_or("a state line names a state the store holds")?;
        let mut files = std::collections::BTreeMap::new();

        for file in &artifact.manifest.files {
          let digest = if Path::new(&file.path)
            .extension()
            .is_some_and(|extension| extension == "json")
          {
            String::new()
          } else {
            blake3::hash(&std::fs::read(artifact.path(&file.path)?)?).to_string()
          };

          files.insert(file.path.clone(), digest);
        }

        lines.push(format!("state {unit} {part:?} {why:?} {weights} {files:?}"));
      }
      the_runs::event::Event::Selection { value, best, .. } => {
        lines.push(format!("selection {} {} {best}", read.line.u, value.to_bits()));
      }
      the_runs::event::Event::Scalars { v, .. } => {
        for (name, value) in v.iter().filter(|(name, _)| !name.as_str().starts_with("time/")) {
          lines.push(format!(
            "scalar {} {} {:016x}",
            read.line.u,
            name.as_str(),
            value.to_bits()
          ));
        }
      }
      _ => {}
    }
  }

  Ok(lines)
}

/// The plan of `folds` folds worked with `overlap` through the tier under `root`, each run evaluated.
///
/// # Examples
///
/// `serial` is `worked(root, Overlap::none(), 2)`; `overlapped`, `slow` and `uploaded` are other calls of it.
fn worked(root: &Path, overlap: Overlap, folds: usize) -> Result<Worked, Box<dyn Error>> {
  worked_with(root, overlap, folds, &through_tier())
}

/// [`worked`] under the worker options `options`.
fn worked_with(root: &Path, overlap: Overlap, folds: usize, options: &WorkOptions) -> Result<Worked, Box<dyn Error>> {
  worked_by(root, folds, |store, plan, compute, cancel| {
    work_overlapped(store, plan, compute, options, &HashedText, cancel, overlap)
  })
}

/// The plan of `folds` folds through the tier under `root`, worked by `work`.
///
/// # Examples
///
/// [`worked_with`] is one call of it; `raised` hands it a worker whose device is faked.
fn worked_by(
  root: &Path,
  folds: usize,
  work: impl FnOnce(&Store, &Plan, &Compute, &Cancel) -> Result<WorkOutcome, TrainError>,
) -> Result<Worked, Box<dyn Error>> {
  let (store, plan, tier) = planned(root, folds, false)?;
  let compute = test_compute()?;
  let cancel = Cancel::new();

  let _earlier = pools_seen();
  let outcome = work(&store, &plan, &compute, &cancel)?;
  let pools = pools_seen();

  let claims_left = tier.claims_now()?.len();
  let last = plan.runs.last().ok_or("the plan has runs")?;
  let last_reported = store
    .without_tier()
    .manifest(&report_recipe(&last.key, NUMERICS_EPOCH)?.key())?
    .is_some();

  let mut reports = Vec::new();
  let mut journals = Vec::new();

  for run in &plan.runs {
    journals.push(journal(&store, &run.key)?);

    let done = find_finished(&store, &run.key)?.ok_or("every run finished")?;
    let report = crate::evaluate(&store, &done, &compute, &cancel)?;
    let cards = report
      .report()
      .cards
      .iter()
      .map(|(label, (key, _))| {
        let json = report.card(label).map_or_default(|raw| raw.get().to_owned());

        (label.clone(), *key, json)
      })
      .collect();

    reports.push(Reported {
      run: run.key,
      selected: Key::from(blake3::hash(&std::fs::read(
        done.artifact().path("selected/model.bpk")?,
      )?)),
      report: report.key(),
      cards,
    });
  }

  Ok(Worked {
    store,
    plan,
    tier,
    outcome,
    reports,
    pools,
    claims_left,
    last_reported,
    journals,
  })
}

// A fixture is built once per process and kept to its end, so its folder cannot go with it: it is a fixed folder per
// fixture, emptied when the process first asks for it, so each run of this binary replaces the last one's and none
// accumulate. A lock beside it, held until the process ends, keeps two runs of the binary from emptying each other's.
/// The folder of the fixture `name`, emptied and made again; its lock is held until the process ends.
///
/// # Examples
///
/// [`fixture`] hands each fixture its folder; `serial`, `overlapped`, `slow`, `inline` and `uploaded` are built in
/// theirs.
fn fixture_root(name: &str) -> Result<PathBuf, Box<dyn Error>> {
  let root = the_store::scratch_root()?.join(format!("the-train-lib-{name}"));
  let lock = File::create(root.with_extension("lock"))?;
  lock.lock()?;

  // Held, not closed, until the process ends: the lock goes with it.
  std::mem::forget(lock);

  match std::fs::remove_dir_all(&root) {
    Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(error.into()),
    _ => {}
  }

  std::fs::create_dir_all(&root)?;

  Ok(root)
}

/// The fixture in `cell`, made by `make` in the folder of `name` the first time this process asks for it.
///
/// # Examples
///
/// `serial`, `overlapped`, `slow`, `inline` and `uploaded` are each one call of it.
fn fixture<T>(
  cell: &'static OnceLock<Result<T, String>>,
  name: &str,
  make: impl FnOnce(&Path) -> Result<T, Box<dyn Error>>,
) -> Result<&'static T, Box<dyn Error>> {
  cell
    .get_or_init(|| {
      fixture_root(name)
        .and_then(|root| make(&root))
        .map_err(|error| error.to_string())
    })
    .as_ref()
    .map_err(|error| error.clone().into())
}

/// Two folds of two seeds, every overlap off.
fn serial() -> Result<&'static Worked, Box<dyn Error>> {
  /// The fixture.
  static CELL: OnceLock<Result<Worked, String>> = OnceLock::new();

  fixture(&CELL, "serial", |root| worked(root, Overlap::none(), 2))
}

/// The peak the device faked by [`raised`] reports after a run.
const FAKE_PEAK: u64 = 1 << 30;

/// The memory of the device faked by [`raised`]: the run measured, the reserve, and twice its peak free, which holds
/// one more run at its peak and headroom but not two.
const FAKE_MEMORY: u64 = FAKE_PEAK + crate::recipe::SLOT_RESERVE_BYTES + 2 * FAKE_PEAK;

/// Two folds of two seeds, the default overlap, with the recipe's `auto` slots on a device faked to have
/// [`FAKE_MEMORY`]: one slot until the first run finishes, then the two its reading leaves room for.
fn raised() -> Result<&'static Worked, Box<dyn Error>> {
  /// The fixture.
  static CELL: OnceLock<Result<Worked, String>> = OnceLock::new();

  fixture(&CELL, "raised", |root| {
    let options = through_tier();

    worked_by(root, 2, |store, plan, compute, cancel| {
      let steering = Steering {
        lifetime: LIFETIME,
        configure: None,
        overlap: Overlap::default(),
      };
      let mut worker = Worker::new(store, plan, compute, &options, &HashedText, cancel, steering)?;
      worker.sizing = Sizing::faked(Slots::Auto, Some(FAKE_MEMORY), 0, |_| Some(FAKE_PEAK));
      let arenas = Arc::clone(&worker.arenas);
      let outcome = worker.work();
      let _ = RAISED_HOST.set(arenas.host_peak());

      outcome
    })
  })
}

/// The most host bytes a run's feed noted in the worker [`raised`] ran.
static RAISED_HOST: OnceLock<u64> = OnceLock::new();

/// Two folds of two seeds, the default overlap.
fn overlapped() -> Result<&'static Worked, Box<dyn Error>> {
  /// The fixture.
  static CELL: OnceLock<Result<Worked, String>> = OnceLock::new();

  fixture(&CELL, "overlapped", |root| worked(root, Overlap::default(), 2))
}

/// One fold of two seeds, the default overlap with a slow tail.
fn slow() -> Result<&'static Worked, Box<dyn Error>> {
  /// The fixture.
  static CELL: OnceLock<Result<Worked, String>> = OnceLock::new();

  fixture(&CELL, "slow", |root| {
    worked(root, Overlap::default().with_tail_delay(SLOW_TAIL), 1)
  })
}

/// Where in `events` the claim of `run` was last given back.
fn released(events: &[Event], run: &Key) -> Result<usize, Box<dyn Error>> {
  let name = the_runs::claims::name(run);

  Ok(
    events
      .iter()
      .rposition(|event| *event == Event::Release(name.clone()))
      .ok_or_else(|| format!("run {run}'s claim was never given back"))?,
  )
}

/// Where in `events` each segment of `run` was published.
fn segments(events: &[Event], run: &Key) -> Vec<usize> {
  let hex = run.to_hex();

  events
    .iter()
    .enumerate()
    .filter(
      |(_, event)| matches!(event, Event::Publish { kind, run: Some(of), .. } if kind == SEGMENT_KIND && *of == hex),
    )
    .map(|(at, _)| at)
    .collect()
}

#[test]
fn the_tail_gives_the_same_reports_scorecards_and_outcome() -> TestResult {
  let (serial, overlapped) = (serial()?, overlapped()?);

  println!("outcome: {:?}", overlapped.outcome);
  assert_eq!(serial.plan.key, overlapped.plan.key, "one plan");
  assert_eq!(overlapped.outcome.finished.len(), 4, "every run trained");
  assert_eq!(serial.outcome, overlapped.outcome, "the whole outcome");
  assert_eq!(
    serial.reports, overlapped.reports,
    "reports, scorecards and selected weights"
  );
  assert!(overlapped.reports.iter().all(|report| !report.cards.is_empty()));
  assert_eq!(
    serial.journals, overlapped.journals,
    "the same states and scalar values"
  );

  // The tail on with the feed packing one and four steps ahead, against the tail off at the default depth.
  for prefetch in [1, 4] {
    let mut options = through_tier();
    options.exec.prefetch = prefetch;

    let root = tempfile::tempdir()?;
    let deep = worked_with(root.path(), Overlap::default(), 2, &options)?;

    assert_eq!(serial.outcome, deep.outcome, "prefetch {prefetch}: the whole outcome");
    assert_eq!(
      serial.reports, deep.reports,
      "prefetch {prefetch}: reports and scorecards"
    );
    assert_eq!(
      serial.journals, deep.journals,
      "prefetch {prefetch}: the same states and scalar values"
    );
  }

  Ok(())
}

#[test]
fn a_record_reaches_the_tier_before_its_claim_is_released() -> TestResult {
  let worked = overlapped()?;
  let events = worked.tier.events();

  for run in &worked.plan.runs {
    let release = released(&events, &run.key)?;
    let record = events
      .iter()
      .position(|event| matches!(event, Event::Publish { key, .. } if *key == run.key))
      .ok_or("the record was published")?;

    assert!(
      record < release,
      "run {}: the record at {record}, the release at {release}",
      run.name
    );

    for at in segments(&events, &run.key) {
      assert!(
        at < release,
        "run {}: a segment at {at}, the release at {release}",
        run.name
      );
    }
  }

  Ok(())
}

#[test]
fn the_tail_drains_the_runs_uploader_before_the_release() -> TestResult {
  // A finished run's segments all reach the tier before its release.
  let worked = overlapped()?;
  let events = worked.tier.events();

  for run in &worked.plan.runs {
    let release = released(&events, &run.key)?;
    let pushed = segments(&events, &run.key);

    assert!(!pushed.is_empty(), "run {} pushed its segments", run.name);
    assert!(pushed.iter().all(|&at| at < release));
  }

  // So do a stopped run's: the stop comes once its first segment is sealed.
  let root = tempfile::tempdir()?;
  let (store, plan, tier) = planned(root.path(), 1, true)?;
  let compute = test_compute()?;
  let cancel = Cancel::new();
  let stop = cancel.clone();
  let configure = set_up(move |life| {
    let stop = stop.clone();

    life.with_unit_cadence(1).with_hook(Box::new(move |point| {
      if matches!(point, Point::Sealed { .. }) {
        stop.cancel();
      }

      Ok(())
    }))
  });
  let steer = Steer {
    lifetime: LIFETIME,
    configure: &configure,
  };

  let outcome = work_with(&store, &plan, &compute, &through_tier(), &HashedText, &cancel, &steer)?;
  let run = plan.runs.first().ok_or("the plan has a run")?;
  let events = tier.events();
  let release = released(&events, &run.key)?;
  let pushed = segments(&events, &run.key);

  println!("stopped: {outcome:?}; segments at {pushed:?}, release at {release}");
  assert_eq!(outcome.stopped, Some(run.key), "the run stopped");
  assert!(!pushed.is_empty(), "the stopped run pushed a segment");
  assert!(
    pushed.iter().all(|&at| at < release),
    "every segment before the release"
  );
  assert!(tier.claims_now()?.is_empty(), "the claim was given back");

  Ok(())
}

#[test]
fn no_key_is_pushed_twice_with_the_publisher_on() -> TestResult {
  let worked = overlapped()?;
  let mut publishes = std::collections::BTreeMap::<Key, usize>::new();

  for event in worked.tier.events() {
    if let Event::Publish { key, .. } = event {
      *publishes.entry(key).or_default() += 1;
    }
  }

  let twice: Vec<_> = publishes.iter().filter(|(_, count)| **count > 1).collect();

  assert!(!publishes.is_empty(), "the worker pushed what it made");
  assert!(twice.is_empty(), "pushed more than once: {twice:?}");

  Ok(())
}

#[test]
fn outcome_order_holds_with_a_slow_tail() -> TestResult {
  let worked = slow()?;
  let keys: Vec<Key> = worked.plan.runs.iter().map(|run| run.key).collect();

  assert_eq!(worked.outcome.finished, keys, "finished in pick order");

  // Worked again, every run is a hit, in pick order, recorded after the runs before it.
  let compute = test_compute()?;
  let again = work_overlapped(
    &worked.store,
    &worked.plan,
    &compute,
    &through_tier(),
    &HashedText,
    &Cancel::new(),
    Overlap::default().with_tail_delay(SLOW_TAIL),
  )?;

  assert_eq!(again.hits, keys);
  assert!(again.finished.is_empty() && again.failed.is_empty());

  Ok(())
}

#[test]
fn the_worker_waits_for_its_tail() -> TestResult {
  let worked = slow()?;

  assert_eq!(worked.claims_left, 0, "no claim outlives the worker");
  assert!(
    worked.last_reported,
    "the last run's report exists when the worker returns"
  );

  Ok(())
}

#[test]
fn a_slot_builds_one_feed_pool() -> TestResult {
  let worked = overlapped()?;

  println!("pools: {:?}", worked.pools);
  assert_eq!(
    worked.pools.len(),
    worked.plan.runs.len(),
    "every trained run's feed was given the pool"
  );
  assert!(
    worked.pools.windows(2).all(|pair| pair[0] == pair[1]),
    "one pool for the slot"
  );

  Ok(())
}

/// One run trained without a tier and without its evaluation, by a worker started on a one-thread rayon pool.
struct Inline {
  /// The store.
  store: Store,
  /// The plan.
  plan: Plan,
  /// What the worker said.
  outcome: WorkOutcome,
}

/// The fixture of [`Inline`].
fn inline() -> Result<&'static Inline, Box<dyn Error>> {
  /// The fixture.
  static CELL: OnceLock<Result<Inline, String>> = OnceLock::new();

  fixture(&CELL, "inline", |root| {
    let (store, plan, _) = planned(root, 1, true)?;
    let store = store.without_tier();
    let compute = test_compute()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let options = WorkOptions::new("inline-test");

    let outcome = pool.install(|| super::work(&store, &plan, &compute, &options, &HashedText, &Cancel::new()))?;

    Ok(Inline { store, plan, outcome })
  })
}

#[test]
fn work_on_a_rayon_worker_runs_the_tail_inline() -> TestResult {
  let inline = inline()?;
  let keys: Vec<Key> = inline.plan.runs.iter().map(|run| run.key).collect();

  assert_eq!(inline.outcome.finished, keys, "it returned, its run trained");

  Ok(())
}

#[test]
fn evaluate_equals_its_two_legs() -> TestResult {
  let inline = inline()?;
  let run = inline.plan.runs.first().ok_or("the plan has a run")?;
  let done = find_finished(&inline.store, &run.key)?.ok_or("the run finished")?;
  let compute = test_compute()?;
  let cancel = Cancel::new();

  let HeldOutLeg::Embedded(held) = embed_leg(&inline.store, &done, &compute, &cancel, None)? else {
    return Err("no report was stored yet".into());
  };
  let legs = score_leg(&inline.store, &done, *held, &cancel)?;
  let whole = crate::evaluate(&inline.store, &done, &compute, &cancel)?;

  assert_eq!(legs.outcome(), the_store::Outcome::Created);
  assert_eq!(
    whole.outcome(),
    the_store::Outcome::Hit,
    "evaluate finds what the legs made"
  );
  assert_eq!(legs.key(), whole.key());
  assert_eq!(legs.headline(), whole.headline());

  for label in legs.report().cards.keys() {
    assert_eq!(
      legs.card(label).map(serde_json::value::RawValue::get),
      whole.card(label).map(serde_json::value::RawValue::get)
    );
  }

  // A stored report answers the device leg at once.
  assert!(matches!(
    embed_leg(&inline.store, &done, &compute, &cancel, None)?,
    HeldOutLeg::Reported(_)
  ));

  Ok(())
}

/// A worker over a plan of `folds` folds planned under `root`, with `slots` slots, never started.
fn idle_worker<'w>(
  store: &'w Store,
  plan: &'w Plan,
  options: &'w WorkOptions,
  cancel: &'w Cancel,
) -> Result<Worker<'w>, Box<dyn Error>> {
  /// The device of every idle worker.
  static COMPUTE: OnceLock<the_compute::Compute> = OnceLock::new();

  let compute = match COMPUTE.get() {
    Some(compute) => compute,
    None => COMPUTE.get_or_init(|| test_compute().unwrap_or_else(|error| panic!("the test device: {error}"))),
  };
  let steering = Steering {
    lifetime: LIFETIME,
    configure: None,
    overlap: Overlap::default(),
  };

  Ok(Worker::new(
    store,
    plan,
    compute,
    options,
    &HashedText,
    cancel,
    steering,
  )?)
}

/// What a check found, as comparable values: the run key, the bill's lines, the fit and the readings' keys.
type CheckedValues = (Key, String, Option<Key>, Key);

/// The comparable values of what a check found.
fn checked_values(
  worker: &Worker<'_>,
  checked: Result<Checked, crate::error::TrainError>,
) -> Result<CheckedValues, Box<dyn Error>> {
  let Checked::Ready(inputs) = checked? else {
    return Err("the run was refused".into());
  };
  let readings = the_verdict::artifacts::unit_readings(&worker.reading, &inputs.view, &inputs.frame, &Cancel::new())?;

  Ok((
    inputs.key,
    format!("{:?}", inputs.bill.lines()),
    inputs.fitted.as_ref().map(the_view::Fitted::key),
    readings.key,
  ))
}

#[test]
fn prepared_inputs_equal_inputs_made_at_pick() -> TestResult {
  let root = tempfile::tempdir()?;
  let (store, plan, _) = planned(root.path(), 2, true)?;
  let options = through_tier();
  let cancel = Cancel::new();
  let worker = idle_worker(&store, &plan, &options, &cancel)?;

  let prepared = worker.prepared(1, &Cancel::new());
  let scorer = prepared.scorer.ok_or("a ready run has its scorer")??;
  let ahead = checked_values(&worker, prepared.checked)?;
  let run = &plan.runs[1];
  let fresh = check(
    &worker.reading,
    run,
    || worker.view(&run.spec.tasks),
    &HashedText,
    &cancel,
  );
  let fresh = checked_values(&worker, fresh)?;

  assert_eq!(ahead, fresh);
  assert_eq!(ahead.0, run.key, "the plan's key");
  assert_eq!(scorer.readings_key, fresh.3, "the scorer reads the run's readings");

  Ok(())
}

/// A slot of `worker` in `scope`, with nothing prepared.
fn slot_of<'s, 'w>(worker: &'s Worker<'w>, scope: &'s std::thread::Scope<'s, '_>) -> SlotState<'s, 'w> {
  SlotState {
    tail: Tail::start(worker, scope, 0),
    ahead: None,
    pool: None,
    early: None,
    ready: None,
    pending: Vec::new(),
  }
}

/// Whether `slot` has a run prepared ahead, and which.
fn ahead_index(slot: &SlotState<'_, '_>) -> Option<usize> {
  slot.ahead.as_ref().map(Ahead::index)
}

#[test]
fn a_prepared_run_another_worker_took_is_dropped() -> TestResult {
  let root = tempfile::tempdir()?;
  let (store, plan, _) = planned(root.path(), 2, true)?;
  let options = through_tier();
  let cancel = Cancel::new();
  let worker = idle_worker(&store, &plan, &options, &cancel)?;

  std::thread::scope(|scope| -> TestResult {
    let mut slot = slot_of(&worker, scope);

    // Run 0 starts: run 1 is prepared. Another worker takes run 1, so the next pick is another run (0 again here).
    worker.shared().walk.next();
    worker.prepare_next(&mut slot, scope);
    assert_eq!(ahead_index(&slot), Some(1));

    let (checked, scorer, program) = worker.checked(0, &mut slot);

    assert!(slot.ahead.is_none(), "the prepared run was dropped");
    assert!(scorer.is_none() && program.is_none(), "nothing prepared is used");
    assert_eq!(
      checked_values(&worker, checked)?.0,
      plan.runs[0].key,
      "the pick's run, checked now"
    );

    slot.tail.close(Vec::new());

    Ok(())
  })?;

  assert_eq!(worker.shared().outcome, WorkOutcome::default(), "nothing recorded");

  Ok(())
}

#[test]
fn prepare_fetches_the_next_runs_recordings_before_it_starts() -> TestResult {
  let root = tempfile::tempdir()?;
  let (planner, plan, tier) = planned(root.path(), 1, true)?;
  drop(planner);

  // Another machine: an empty store on the same tier.
  let store = Store::open(root.path().join("elsewhere"))?.with_remote(tier.clone());
  let options = through_tier();
  let cancel = Cancel::new();
  let worker = idle_worker(&store, &plan, &options, &cancel)?;

  tier.clear();
  let prepared = worker.prepared(0, &Cancel::new());
  let fetched = tier
    .events()
    .iter()
    .filter(|event| matches!(event, Event::Fetch(_)))
    .count();
  checked_values(&worker, prepared.checked)?;

  tier.clear();
  let run = &plan.runs[0];
  checked_values(
    &worker,
    check(
      &worker.reading,
      run,
      || worker.view(&run.spec.tasks),
      &HashedText,
      &cancel,
    ),
  )?;
  let after: Vec<Event> = tier
    .events()
    .into_iter()
    .filter(|event| matches!(event, Event::Fetch(_)))
    .collect();

  println!("prepared: {fetched} fetches; at the start: {after:?}");
  assert!(fetched > 0, "the preparation fetched the run's inputs and recordings");
  assert!(after.is_empty(), "the run's start fetches nothing");

  Ok(())
}

#[test]
fn a_stop_during_prepare_ends_the_walk_as_today() -> TestResult {
  let root = tempfile::tempdir()?;
  let (store, plan, _) = planned(root.path(), 2, true)?;
  let options = through_tier();
  let cancel = Cancel::new();
  let worker = idle_worker(&store, &plan, &options, &cancel)?;

  std::thread::scope(|scope| -> TestResult {
    let mut slot = slot_of(&worker, scope);

    worker.prepare_next(&mut slot, scope);
    assert_eq!(ahead_index(&slot), Some(0));

    // The stop: the next pick ends the walk, and the preparation is stopped and joined.
    cancel.cancel();
    assert!(worker.pick(&mut slot.pending)?.is_none());

    if let Some(ahead) = slot.ahead.take() {
      ahead.drop_unused();
    }

    slot.tail.close(std::mem::take(&mut slot.pending));

    Ok(())
  })?;

  assert_eq!(
    worker.shared().outcome,
    WorkOutcome::default(),
    "a stop before any run records nothing"
  );

  Ok(())
}

#[test]
fn prepare_runs_only_with_one_slot() -> TestResult {
  let root = tempfile::tempdir()?;
  let (store, plan, _) = planned(root.path(), 2, true)?;
  let options = WorkOptions {
    slots: 2,
    ..through_tier()
  };
  let cancel = Cancel::new();
  let worker = idle_worker(&store, &plan, &options, &cancel)?;

  std::thread::scope(|scope| {
    let mut slot = slot_of(&worker, scope);

    worker.prepare_next(&mut slot, scope);
    assert!(slot.ahead.is_none(), "no `the-prepare` thread with two slots");

    slot.tail.close(Vec::new());
  });

  Ok(())
}

#[test]
fn cleanup_runs_on_a_fold_change_and_at_the_end() -> TestResult {
  let root = tempfile::tempdir()?;
  let (store, plan, _) = planned(root.path(), 2, false)?;
  let options = through_tier();
  let cancel = Cancel::new();
  let worker = idle_worker(&store, &plan, &options, &cancel)?;
  let mut cleaned = Vec::new();

  // The walk as one slot takes it: each run picked, trained, then idle.
  for _ in 0..plan.runs.len() {
    let index = worker.shared().walk.next().ok_or("a run is left")?;
    worker.shared().busy += 1;

    let before = CLEANUPS.with(std::cell::Cell::get);
    worker.idle(&plan.runs[index]);
    cleaned.push(CLEANUPS.with(std::cell::Cell::get) > before);
  }

  let folds: Vec<&str> = plan.runs.iter().map(|run| run.spec.held_out.as_str()).collect();

  println!("folds {folds:?}, cleaned {cleaned:?}");
  assert_eq!(folds[0], folds[1], "the plan walks one fold's seeds together");
  assert_eq!(
    cleaned,
    [false, true, false, true],
    "after runs 2 and 4, not after every run"
  );

  Ok(())
}

#[test]
fn the_bound_cleans_without_a_fold_change() {
  assert!(above(Some(51), Some(100)), "above half");
  assert!(!above(Some(50), Some(100)), "half is not above it");
  assert!(!above(None, Some(100)), "a pool not reported (Flex) sets no bound");
  assert!(!above(Some(u64::MAX), None), "a device of unknown size sets no bound");
}

/// Two folds of two seeds, the default overlap with the next run built from the slot thread, and how many programs
/// were built ahead.
fn uploaded() -> Result<&'static (Worked, usize), Box<dyn Error>> {
  /// The fixture.
  static CELL: OnceLock<Result<(Worked, usize), String>> = OnceLock::new();

  fixture(&CELL, "uploaded", |root| {
    let before = BUILT_AHEAD.with(std::cell::Cell::get);
    let mut overlap = Overlap::default();
    overlap.uploads = true;

    worked(root, overlap, 2).map(|worked| (worked, BUILT_AHEAD.with(std::cell::Cell::get) - before))
  })
}

/// Every run's held-out embedding in `worked`'s store, as bits.
fn embeddings(worked: &Worked) -> Result<Vec<Vec<u32>>, Box<dyn Error>> {
  let compute = test_compute()?;

  worked
    .plan
    .runs
    .iter()
    .map(|run| {
      let done = find_finished(&worked.store, &run.key)?.ok_or("the run finished")?;
      let stored = crate::evaluate::embed(&worked.store, &done, &the_view::Role::ALL, &compute, &Cancel::new())?;

      Ok(stored.vectors.iter().map(|value| value.to_bits()).collect())
    })
    .collect()
}

#[test]
fn overlapped_uploads_give_bit_identical_runs() -> TestResult {
  let (serial, held) = (serial()?, uploaded()?);
  let (uploaded, built) = held;

  println!("programs built ahead: {built}");
  assert!(*built > 0, "the next run was built from the slot thread");
  assert_eq!(serial.outcome, uploaded.outcome, "the whole outcome");
  assert_eq!(
    serial.reports, uploaded.reports,
    "selected weights, reports and scorecards"
  );
  assert_eq!(
    embeddings(serial)?,
    embeddings(uploaded)?,
    "the held-out embeddings, bit for bit"
  );

  for (run, (one, other)) in serial.journals.iter().zip(&uploaded.journals).enumerate() {
    assert!(
      one.iter().any(|line| line.starts_with("state ")),
      "run {run} published states"
    );
    assert!(
      one.iter().any(|line| line.starts_with("scalar ")),
      "run {run} wrote scalars"
    );

    let differs = one.iter().zip(other).find(|(a, b)| a != b);
    assert!(
      one == other,
      "run {run}: the same states (weights and file bytes), selections and scalar values; first difference {differs:?}"
    );
  }

  Ok(())
}

#[test]
fn room_refuses_a_model_that_does_not_fit() {
  let held = |reserved| the_compute::measure::DeviceMemory {
    in_use: reserved,
    reserved,
    allocations: 1,
  };

  assert!(
    room(None, None, u64::MAX),
    "a backend that reports no pool (Flex) always has room"
  );
  assert!(room(Some(held(60)), Some(100), 40), "exactly full fits");
  assert!(!room(Some(held(60)), Some(100), 41), "one byte over does not");
  assert!(
    !room(Some(held(0)), None, 1),
    "a pool on a device of unknown size has none"
  );
}

#[test]
fn uploads_run_only_with_one_slot() -> TestResult {
  let root = tempfile::tempdir()?;
  let (store, plan, _) = planned(root.path(), 2, true)?;
  let cancel = Cancel::new();

  for (slots, builds) in [(1, true), (2, false)] {
    let options = WorkOptions {
      slots,
      ..through_tier()
    };
    let mut worker = idle_worker(&store, &plan, &options, &cancel)?;
    worker.steering.overlap.uploads = true;

    std::thread::scope(|scope| {
      let mut slot = slot_of(&worker, scope);

      // A run prepared ahead, as the one slot would have it.
      slot.ahead = Ahead::start(&worker, 1, scope);
      assert_eq!(worker.builds_ahead(&slot), builds, "{slots} slot(s)");

      if let Some(ahead) = slot.ahead.take() {
        ahead.drop_unused();
      }

      slot.tail.close(Vec::new());
    });
  }

  Ok(())
}

#[test]
fn a_trained_runs_host_bytes_reach_the_workers_pool() -> TestResult {
  raised()?;

  let host = RAISED_HOST.get().copied().ok_or("the raised worker ran")?;

  assert!(
    host > 0,
    "each run's feed notes its ring and one-off buffers as its program ends"
  );

  Ok(())
}

#[test]
fn auto_slots_raised_after_the_first_run_give_the_same_runs_reports_and_journals_as_one_slot() -> TestResult {
  let one = serial()?;
  let raised = raised()?;

  assert_eq!(one.outcome.slots, 1, "{:?}", one.outcome);
  assert_eq!(
    raised.outcome.slots, 2,
    "the first run's reading leaves room for two: {:?}",
    raised.outcome
  );

  let sorted = |keys: &[Key]| {
    let mut keys = keys.to_vec();
    keys.sort();

    keys
  };

  assert_eq!(
    sorted(&raised.outcome.finished),
    sorted(&one.outcome.finished),
    "every run, trained once"
  );
  assert_eq!(raised.reports, one.reports, "the same weights, reports and scorecards");
  assert_eq!(
    raised.journals, one.journals,
    "the same states, selections and scalars, bit for bit"
  );
  assert_eq!(raised.claims_left, 0, "every claim was given back");

  Ok(())
}
