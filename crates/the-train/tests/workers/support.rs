//! The plans, tiers, child workers and readers every module of this binary shares.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use the_compute::NUMERICS_EPOCH;
use the_runs::artifacts::segment_recipe;
use the_runs::list::{Break, Broken};
use the_runs::reader::RunReader;
use the_runs::segment::chain::{self, Sides};
use the_store::{BoxError, Cancel, Determinism, DirTier, Key, Manifest, Producer, Recipe, Store, StoreError, Tier};
use the_train::catalog::Catalog;
use the_train::error::TrainError;
use the_train::lifecycle::{Lifecycle, Point};
use the_train::matrix::{ArenaTally, MatrixError, Steer, WorkOptions, order, work_with};
use the_train::recipe::FeedMode;
use the_train::testing::{HASHED_DIM, HashedText, demo_catalogue, demo_plan_options, test_compute};
use the_train::{Plan, plan};
use the_verdict::artifacts::text::{TextHandle, TextLevel, TextProvider, write_text_vectors};
use the_view::{View, testing};

pub(crate) type TestResult = Result<(), Box<dyn Error>>;

/// The child's settings, as JSON: set only in a child process this binary started.
pub(crate) const CHILD: &str = "WORKERS_TEST_CHILD";

/// How long a test waits for something another process does.
pub(crate) const PATIENCE: Duration = Duration::from_secs(120);

/// A tier folder under `root`, made empty.
pub(crate) fn tier_dir(root: &Path) -> Result<PathBuf, Box<dyn Error>> {
  let dir = root.join("tier");
  std::fs::create_dir_all(&dir)?;

  Ok(dir)
}

/// Builds `cap_readers` as `demo` in the store at `root` with no tier, plans it there with `provider`, then plans it
/// again through `tier` with every input pushed: the planning machine of a shared matrix.
pub(crate) fn planner(
  root: &Path,
  tier: impl Tier + Clone + 'static,
  folds: usize,
  seeds: &[u64],
  provider: &dyn TextProvider,
) -> Result<(Store, Plan), Box<dyn Error>> {
  let local = Store::open(root)?;
  testing::cap_readers(&local, "demo")?;

  let catalog = Catalog::read(&demo_catalogue())?;
  plan(
    &local,
    &catalog,
    "demo",
    "demo",
    &demo_plan_options(&local, &catalog, folds, seeds, false, false)?,
    provider,
    &Cancel::new(),
  )?;

  let remote = Store::open(root)?.with_remote(tier);
  let pushed = plan(
    &remote,
    &catalog,
    "demo",
    "demo",
    &demo_plan_options(&local, &catalog, folds, seeds, true, true)?,
    provider,
    &Cancel::new(),
  )?;

  Ok((remote, pushed))
}

/// A tier that keeps no claims: the five artifact calls of a `DirTier`, and the trait's answers for the rest.
#[derive(Clone, Debug)]
pub(crate) struct NoClaims(pub(crate) DirTier);

impl Tier for NoClaims {
  fn describe(&self) -> String {
    format!("no claims on {}", self.0.describe())
  }

  fn has(&self, key: &Key) -> Result<bool, StoreError> {
    self.0.has(key)
  }

  fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
    self.0.manifest(key)
  }

  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError> {
    self.0.fetch(key, dest)
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.0.publish(manifest, dir)
  }
}

/// A worker's options through its store's tier as `owner`, with `tier_every`.
pub(crate) fn through(owner: &str, tier_every: u32) -> WorkOptions {
  let mut options = WorkOptions {
    remote: true,
    ..WorkOptions::new(owner)
  };
  options.exec.tier_every = tier_every;

  options
}

/// What a child worker is told.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Settings {
  /// Its store.
  pub(crate) store: PathBuf,
  /// The tier folder.
  pub(crate) tier: PathBuf,
  /// Whether the tier keeps claims.
  pub(crate) claims: bool,
  /// The plan.
  pub(crate) plan: Key,
  /// Its name.
  pub(crate) owner: String,
  /// Every `tier_every`-th cadence state is pushed.
  pub(crate) tier_every: u32,
  /// A state and a segment every this many updates.
  pub(crate) every: u64,
  /// How long it waits after each segment, so the test can catch it mid-run.
  pub(crate) pause_ms: u64,
  /// How long its claims live.
  pub(crate) lifetime_ms: u64,
  /// A file naming how many segments it may seal: after each one it waits until the file names more. `None`: it
  /// never waits.
  pub(crate) release: Option<PathBuf>,
}

/// Starts this binary again as a worker with `settings`; the receiver gets the ordinal of each segment it seals.
pub(crate) fn child(settings: &Settings) -> Result<(Child, Receiver<u64>), Box<dyn Error>> {
  let mut child = Command::new(std::env::current_exe()?)
    .args([
      "a_worker_in_a_child_process",
      "--exact",
      "--nocapture",
      "--test-threads=1",
    ])
    .env(CHILD, serde_json::to_string(settings)?)
    .env("THE_NO_DOTENV", "1")
    .stdout(Stdio::piped())
    .stderr(Stdio::null())
    .spawn()?;

  let stdout = child.stdout.take().ok_or("the child's output")?;
  let (send, receive) = channel();

  // Reads every line, so the child never blocks on a full pipe.
  std::thread::spawn(move || {
    for line in BufReader::new(stdout).lines().map_while(Result::ok) {
      // The harness's "test NAME ... " has no line end, so the first seal shares its line.
      if let Some(ordinal) = line
        .rsplit_once("sealed ")
        .and_then(|(_, rest)| rest.trim().parse().ok())
      {
        let _ = send.send(ordinal);
      }
    }
  });

  Ok((child, receive))
}

/// Waits for the child's seal of ordinal `ordinal` or a later one.
pub(crate) fn sealed(seals: &Receiver<u64>, ordinal: u64) -> Result<(), Box<dyn Error>> {
  loop {
    if seals.recv_timeout(PATIENCE)? >= ordinal {
      return Ok(());
    }
  }
}

/// Waits until `ready` holds, checking every 50 ms.
pub(crate) fn wait_for(what: &str, mut ready: impl FnMut() -> Result<bool, Box<dyn Error>>) -> TestResult {
  let started = Instant::now();

  while !ready()? {
    assert!(started.elapsed() < PATIENCE, "waited too long for {what}");
    std::thread::sleep(Duration::from_millis(50));
  }

  Ok(())
}

/// The lifecycle of a steered worker: a state every `every` updates, and after each segment its ordinal printed, a
/// pause of `pause`, and with `release` a wait until that file lets it seal the next one.
pub(crate) fn steered(life: Lifecycle<'_>, every: u64, pause: Duration, release: Option<PathBuf>) -> Lifecycle<'_> {
  life.with_unit_cadence(every).with_hook(Box::new(move |point| {
    if let Point::Sealed { ordinal } = point {
      println!("sealed {ordinal}");
      let _ = std::io::stdout().flush();
      std::thread::sleep(pause);

      // Held here until the test allows another segment or kills this process; a test that failed meanwhile
      // releases nothing, so the worker gives up rather than outlive it.
      if let Some(release) = &release {
        let held = Instant::now();

        while released(release) <= ordinal + 1 {
          if held.elapsed() > PATIENCE {
            return Err(TrainError::Cancelled);
          }

          std::thread::sleep(Duration::from_millis(20));
        }
      }
    }

    Ok(())
  }))
}

/// How many segments the file at `path` lets a held worker seal; none while it cannot be read.
pub(crate) fn released(path: &Path) -> u64 {
  std::fs::read_to_string(path)
    .ok()
    .and_then(|text| text.trim().parse().ok())
    .unwrap_or(0)
}

/// Lets a held worker seal `count` segments in all, writing the file whole so it never reads a partial number.
pub(crate) fn release(path: &Path, count: u64) -> TestResult {
  let staged = path.with_extension("staged");
  std::fs::write(&staged, count.to_string())?;
  std::fs::rename(&staged, path)?;

  Ok(())
}

/// `set_up` as a worker's lifecycle set-up: the closure is checked against every lifecycle, whatever it borrows.
pub(crate) fn set_up<F: for<'x> Fn(Lifecycle<'x>) -> Lifecycle<'x> + Sync>(set_up: F) -> F {
  set_up
}

/// The bytes of the selected model `store`'s record of `run` holds, hashed.
pub(crate) fn selected(store: &Store, run: &Key) -> Result<Key, Box<dyn Error>> {
  let record = store.get(run)?.ok_or("the record")?;

  Ok(Key::from(blake3::hash(&std::fs::read(
    record.path("selected/model.bpk")?,
  )?)))
}

/// Asserts that every line of `run`'s first attempt, a worker killed and never restored from, reads back lost.
pub(crate) fn assert_dead_attempt_lost(store: &Store, run: &Key) -> TestResult {
  let dead: Vec<bool> = RunReader::open(store, run, NUMERICS_EPOCH)?
    .lines()
    .iter()
    .filter(|line| line.attempt == 1)
    .map(|line| line.lost)
    .collect();

  assert!(!dead.is_empty(), "the dead worker's lines are read");
  assert!(
    dead.iter().all(|lost| *lost),
    "every line of the dead worker's attempt reads back as lost"
  );

  Ok(())
}

/// The forks `verify` finds in `run`'s lineage as `store` reads it: links that name another segment before them than
/// the chain holds.
pub(crate) fn forks(store: &Store, run: &Key) -> Result<Vec<Break>, Box<dyn Error>> {
  Ok(
    the_runs::verify(store, &run.to_hex())?
      .breaks
      .into_iter()
      .filter(|found| matches!(found.broken, Broken::Link { .. }))
      .collect(),
  )
}

/// Asserts that `verify` finds nothing broken in `run` as `store` reads it, `when`.
pub(crate) fn assert_clean(store: &Store, run: &Key, when: &str) -> TestResult {
  let report = the_runs::verify(store, &run.to_hex())?;

  assert!(
    report.is_clean(),
    "{when}: verify finds nothing broken: {:?}",
    report.breaks
  );

  Ok(())
}

/// The first name `prefix-<n>` whose walk of a two-run plan starts with run 0.
pub(crate) fn starting_with_the_first_run(prefix: &str) -> String {
  (0..1024)
    .map(|n| format!("{prefix}-{n}"))
    .find(|name| order(2, name)[0] == 0)
    .unwrap_or_default()
}

/// Every `train.state` artifact of `run` on the tier at `dir`.
pub(crate) fn states_on_tier(dir: &Path, run: &Key) -> Result<Vec<Key>, Box<dyn Error>> {
  let mut states = Vec::new();

  for shard in std::fs::read_dir(dir.join("objects"))? {
    for object in std::fs::read_dir(shard?.path())? {
      let path = object?.path().join("manifest.json");

      if !path.is_file() {
        continue;
      }

      let manifest: Manifest = serde_json::from_slice(&std::fs::read(&path)?)?;

      if manifest.recipe.kind == "train.state" && manifest.recipe.params["run"] == json!(run) {
        states.push(manifest.key);
      }
    }
  }

  Ok(states)
}

/// The set-up of a worker that joins a run another worker is on, held after its first segment: at its first run it
/// joins after that head, lets the held worker seal one more segment, waits until that segment is on the tier, kills
/// the worker, then seals the same ordinal itself. The run cannot finish between the two pushes, however slow either
/// side is.
pub(crate) fn newcomer(
  probe: Store,
  run: Key,
  winning: Winning,
  gate: PathBuf,
) -> impl for<'x> Fn(Lifecycle<'x>) -> Lifecycle<'x> + Sync {
  let started = Arc::new(AtomicUsize::new(0));

  set_up(move |life| {
    let (probe, started, winning, gate) = (probe.clone(), Arc::clone(&started), Arc::clone(&winning), gate.clone());

    life.with_unit_cadence(2).with_hook(Box::new(move |point| {
      if point != Point::Started || started.fetch_add(1, Ordering::SeqCst) != 0 {
        return Ok(());
      }

      let head = chain::read(&probe, &run, NUMERICS_EPOCH, Sides::LocalAndTier)?;
      let link = head.head().ok_or(TrainError::Cancelled)?;
      let next = segment_recipe(&run, link.ordinal + 1, Some(link.key), NUMERICS_EPOCH)?.key();
      release(&gate, link.ordinal + 2).map_err(|_| TrainError::Cancelled)?;

      let waiting = Instant::now();

      while probe.tier_manifest(&next)?.is_none() {
        assert!(waiting.elapsed() < PATIENCE, "the first worker seals its next segment");
        std::thread::sleep(Duration::from_millis(20));
      }

      // Held after that segment, the first worker dies before it can seal another.
      if let Ok(mut child) = winning.lock() {
        let _ = child.kill();
        let _ = child.wait();
      }

      Ok(())
    }))
  })
}

/// The first worker of the claims-off race, shared with the newcomer's hook that kills it.
pub(crate) type Winning = Arc<Mutex<Child>>;

/// Starts the first worker of the claims-off race, held after its first segment, and waits until that segment is on
/// the tier; returns the worker and the file that releases it.
pub(crate) fn held_winner(
  root: &Path,
  dir: &Path,
  plan: &Plan,
  probe: &Store,
  owner: String,
) -> Result<(Winning, PathBuf), Box<dyn Error>> {
  let gate = root.join("release");
  release(&gate, 1)?;

  let settings = Settings {
    store: root.join("winner"),
    tier: dir.to_path_buf(),
    claims: false,
    plan: plan.key,
    owner,
    tier_every: 0,
    every: 2,
    pause_ms: 0,
    lifetime_ms: 120_000,
    release: Some(gate.clone()),
  };
  let (winning, seals) = child(&settings)?;
  let winning = Arc::new(Mutex::new(winning));
  sealed(&seals, 0)?;

  // Its uploader pushes the segment after the seal: the newcomer must join after it.
  let run = plan.runs[0].key;
  wait_for("the first segment on the tier", || {
    Ok(
      chain::read(probe, &run, NUMERICS_EPOCH, Sides::LocalAndTier)?
        .head()
        .is_some(),
    )
  })?;

  Ok((winning, gate))
}

/// The order a worker named `owner` starts the runs of `plan` in, read from the runs it failed: each run fails at
/// its first segment, so the call starts every run once.
pub(crate) fn walked(store: &Store, plan: &Plan, options: &WorkOptions) -> Result<Vec<Key>, Box<dyn Error>> {
  let configure = set_up(|life| {
    life.with_unit_cadence(1).with_hook(Box::new(|point| match point {
      Point::Sealed { .. } => Err(TrainError::Matrix(MatrixError::Worker {
        device: "test".to_owned(),
        reason: "a failure the test asked for".to_owned(),
      })),
      _ => Ok(()),
    }))
  });
  let steer = Steer {
    lifetime: the_runs::claims::LIFETIME,
    configure: &configure,
  };
  let outcome = work_with(
    store,
    plan,
    &test_compute()?,
    options,
    &HashedText,
    &Cancel::new(),
    &steer,
  )?;

  assert!(outcome.finished.is_empty(), "every run failed: {outcome:?}");

  Ok(outcome.failed.into_iter().map(|(key, _)| key).collect())
}

/// Text targets like [`HashedText`]'s, published as inexact (`Determinism::Recipe`): `flip` changes one bit of the
/// first vector, so two stores hold different bytes under one key.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Inexact {
  /// Whether this copy's bytes differ.
  pub(crate) flip: bool,
}

impl TextProvider for Inexact {
  fn spec(&self, model: &str) -> Result<Value, BoxError> {
    HashedText.spec(model)
  }

  fn resolve(
    &self,
    store: &Store,
    view: &View,
    model: &str,
    level: TextLevel,
    _cancel: &Cancel,
  ) -> Result<TextHandle, BoxError> {
    let spec = self.spec(model)?;
    let mut ids: Vec<u64> = view
      .dataset()
      .texts()
      .iter()
      .filter(|(_, unit, _)| unit.name() == "sentence")
      .map(|(id, _, _)| id.0)
      .filter(|id| *id != 0)
      .collect();
    ids.sort_unstable();
    ids.dedup();

    let recipe = Recipe::new("text.targets", Producer::built_in("the-train/tests/inexact", "1"))
      .params(&json!({ "spec": spec, "level": level }))?
      .input(view.key());
    let flip = self.flip;

    let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Recipe, move |dir| {
      let mut vectors: Vec<f32> = ids.iter().flat_map(|id| HashedText::vector(*id)).collect();

      if flip && let Some(first) = vectors.first_mut() {
        *first = f32::from_bits(first.to_bits() ^ 1);
      }

      Ok(write_text_vectors(dir, &ids, &vectors, HASHED_DIM)?)
    })?;

    Ok(TextHandle {
      targets: artifact.key(),
      vectors: artifact.manifest.group_hash("vectors/"),
      dim: HASHED_DIM,
      pieces: None,
      card: json!({ "name": model, "revision": "inexact", "license": "mit", "parity": null }),
      spec,
    })
  }
}

/// A store under `root` holding `cap_readers` as `demo`, and the demo plan over its first `folds` folds and `seeds`.
pub(crate) fn local(root: &Path, folds: usize, seeds: &[u64]) -> Result<(Store, Plan), Box<dyn Error>> {
  let store = Store::open(root)?;
  testing::cap_readers(&store, "demo")?;

  let catalog = Catalog::read(&demo_catalogue())?;
  let plan = plan(
    &store,
    &catalog,
    "demo",
    "demo",
    &demo_plan_options(&store, &catalog, folds, seeds, false, false)?,
    &HashedText,
    &Cancel::new(),
  )?;

  Ok((store, plan))
}

/// A worker's options as `owner` with `slots` slots, each run reading a resident arena.
pub(crate) fn resident(owner: &str, slots: usize) -> WorkOptions {
  let mut options = WorkOptions {
    slots,
    ..WorkOptions::new(owner)
  };
  options.exec.feed = FeedMode::Resident;

  options
}

/// The files of a record that carry the clock, the host and the attempt: its log and its card.
pub(crate) const CLOCKED: [&str; 2] = ["events.jsonl.zst", "card.json"];

/// What `run`'s record in `store` holds that two trainings of one run must agree on: every file by path, its bytes
/// hashed, except the log and the card, and of the card what the training decided (the run, its inputs, its units,
/// its selection and the unit it selected, whether it stopped early).
pub(crate) fn record_files(store: &Store, run: &Key) -> Result<BTreeMap<String, Key>, Box<dyn Error>> {
  let record = store.get(run)?.ok_or("the record")?;

  let mut files = record
    .manifest
    .files
    .iter()
    .filter(|file| !CLOCKED.contains(&file.path.as_str()))
    .map(|file| {
      let bytes = std::fs::read(record.path(&file.path)?)?;

      Ok((file.path.clone(), Key::from(blake3::hash(&bytes))))
    })
    .collect::<Result<BTreeMap<_, _>, Box<dyn Error>>>()?;

  let card: Value = serde_json::from_slice(&std::fs::read(record.path("card.json")?)?)?;
  let decided = json!({
    "run": card["run"],
    "inputs": card["inputs"],
    "units": card["units"],
    "selection": card["selection"],
    "selected_unit": card["selected"]["unit"],
    "stopped_early": card["stopped_early"],
  });
  files.insert(
    "card.json: what training decided".to_owned(),
    Key::from(blake3::hash(&serde_json::to_vec(&decided)?)),
  );

  Ok(files)
}

/// The paths at which two records' files differ, or that one of them lacks.
pub(crate) fn differing(a: &BTreeMap<String, Key>, b: &BTreeMap<String, Key>) -> Vec<String> {
  a.keys()
    .chain(b.keys())
    .filter(|path| a.get(*path) != b.get(*path))
    .cloned()
    .collect::<BTreeSet<_>>()
    .into_iter()
    .collect()
}

/// A worker with one slot over two folds, one seed each, whose first run ends with `ended` once it has trained a unit
/// (its arena leased).
pub(crate) fn first_run_ending_with(
  owner: &str,
  ended: impl Fn() -> TrainError + Send + Sync + Clone + 'static,
) -> Result<the_train::matrix::WorkOutcome, Box<dyn Error>> {
  let root = testing::tempdir()?;
  let (store, plan) = local(root.path(), 2, &[1])?;
  let started = Arc::new(AtomicUsize::new(0));

  let configure = set_up(move |life| {
    let first = started.fetch_add(1, Ordering::SeqCst) == 0;
    let ended = ended.clone();

    life.with_unit_cadence(1).with_hook(Box::new(move |point| match point {
      Point::Sealed { .. } if first => Err(ended()),
      _ => Ok(()),
    }))
  });
  let steer = Steer {
    lifetime: the_runs::claims::LIFETIME,
    configure: &configure,
  };

  Ok(work_with(
    &store,
    &plan,
    &test_compute()?,
    &resident(owner, 1),
    &HashedText,
    &Cancel::new(),
    &steer,
  )?)
}

/// What a pool of one tallies when the first fold's run gave its arena back and the second fold's took its place.
pub(crate) const GIVEN_BACK: ArenaTally = ArenaTally {
  built: 2,
  shared: 0,
  unshared: 0,
  most_held: 1,
};
