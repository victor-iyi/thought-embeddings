//! The background publisher: returns before the upload, waits for room and drops nothing, flushes what was queued
//! before it and reports the lowest failure, keeps the tier calls of the write-through, and orders uploads before a
//! claim's release.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use super::*;
use crate::DirTier;
use crate::key::Recipe;
use crate::manifest::Determinism;
use crate::producer::Producer;
use crate::store::Outcome;
use crate::testing::TestResult;
use crate::tier::{Claim, Claimed};

/// What a create returns.
type Created = Result<(Artifact, Outcome), StoreError>;

/// Tier calls per key and method.
type Calls = BTreeMap<(Key, &'static str), u64>;

/// What [`run_creates`] saw: the outcomes, the tier calls, and the output hash of each key's tier copy.
type Run = (Vec<Outcome>, Calls, Vec<Option<Key>>);

/// Artifacts most tests create.
const KEYS: usize = 16;

/// The longest a test waits for something that must happen; reaching it fails the test.
const PATIENCE: Duration = Duration::from_secs(60);

/// How long a test lets a caller that must be blocked run, before it checks the caller is still blocked.
const SETTLE: Duration = Duration::from_millis(50);

/// Rounds of the claim-order test at each in-flight bound.
const ORDER_ROUNDS: usize = 50;

/// What the watched tier saw, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
  /// An upload of the key returned, with or without an error.
  Uploaded(Key),
  /// A claim was released.
  Released,
}

/// What the tests steer and read on a [`Watched`] tier.
#[derive(Default)]
struct Rules {
  /// The steering and the record.
  state: Mutex<Seen>,
  /// Notified on every change.
  changed: Condvar,
}

/// The steering of a [`Watched`] tier and what it recorded.
#[derive(Default)]
struct Seen {
  /// Every upload waits while set.
  shut: bool,
  /// Uploads of these keys wait.
  held: BTreeSet<Key>,
  /// Uploads of these keys fail.
  failing: BTreeSet<Key>,
  /// Calls per key and method.
  calls: Calls,
  /// Uploads that returned, and releases, in order.
  events: Vec<Event>,
  /// The names of the threads that ran uploads.
  threads: BTreeSet<String>,
}

impl Rules {
  /// Changes the steering and wakes every waiting upload.
  fn set(&self, change: impl FnOnce(&mut Seen)) {
    change(&mut lock(&self.state));
    self.changed.notify_all();
  }

  /// Waits until `done` holds of what was seen, for at most [`PATIENCE`].
  fn wait_for(&self, done: impl Fn(&Seen) -> bool) -> Result<(), String> {
    let deadline = Instant::now() + PATIENCE;
    let mut seen = lock(&self.state);

    while !done(&seen) {
      let left = deadline.saturating_duration_since(Instant::now());

      if left.is_zero() {
        return Err("waited too long".into());
      }

      seen = self
        .changed
        .wait_timeout(seen, left)
        .unwrap_or_else(PoisonError::into_inner)
        .0;
    }

    Ok(())
  }

  /// Keys whose upload returned without an error, as a count.
  fn uploads(&self) -> usize {
    lock(&self.state)
      .events
      .iter()
      .filter(|event| matches!(event, Event::Uploaded(_)))
      .count()
  }

  /// Calls per key and method.
  fn calls(&self) -> Calls {
    lock(&self.state).calls.clone()
  }
}

/// Lets every held upload through when dropped, so a test that fails inside a thread scope ends instead of waiting
/// for a thread the tier blocks.
struct Reopen<'r>(&'r Rules);

impl Drop for Reopen<'_> {
  fn drop(&mut self) {
    self.0.set(|seen| {
      seen.shut = false;
      seen.held.clear();
    });
  }
}

/// A [`DirTier`] that counts calls per key and method, can hold or fail uploads, and logs uploads and releases.
struct Watched {
  /// The tier that answers.
  inner: DirTier,
  /// The steering and the record, shared with the test.
  rules: Arc<Rules>,
}

impl Watched {
  /// Counts a call of `method` on `key`.
  fn count(&self, key: &Key, method: &'static str) {
    *lock(&self.rules.state).calls.entry((*key, method)).or_default() += 1;
  }

  /// Counts an upload, waits while it is held, fails it or runs it, and logs that it returned.
  fn upload(
    &self,
    manifest: &Manifest,
    method: &'static str,
    run: impl FnOnce() -> Result<(), StoreError>,
  ) -> Result<(), StoreError> {
    let key = manifest.key;
    let mut seen = lock(&self.rules.state);

    *seen.calls.entry((key, method)).or_default() += 1;
    seen
      .threads
      .insert(std::thread::current().name().unwrap_or_default().to_owned());

    while seen.shut || seen.held.contains(&key) {
      seen = self.rules.changed.wait(seen).unwrap_or_else(PoisonError::into_inner);
    }

    let failing = seen.failing.contains(&key);
    drop(seen);

    let result = if failing {
      Err(StoreError::Io {
        path: PathBuf::from("watched"),
        source: std::io::Error::other("the test fails this upload"),
      })
    } else {
      run()
    };

    self.rules.set(|seen| seen.events.push(Event::Uploaded(key)));

    result
  }
}

impl Tier for Watched {
  fn describe(&self) -> String {
    format!("watched {}", self.inner.describe())
  }

  fn has(&self, key: &Key) -> Result<bool, StoreError> {
    self.count(key, "has");
    self.inner.has(key)
  }

  fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
    self.count(key, "manifest");
    self.inner.manifest(key)
  }

  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError> {
    self.count(key, "fetch");
    self.inner.fetch(key, dest)
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.upload(manifest, "publish", || self.inner.publish(manifest, dir))
  }

  fn replace(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.upload(manifest, "replace", || self.inner.replace(manifest, dir))
  }

  fn manifest_bytes(&self, key: &Key) -> Result<Option<Vec<u8>>, StoreError> {
    self.count(key, "manifest_bytes");
    self.inner.manifest_bytes(key)
  }

  fn manifests(&self, keys: &[Key]) -> Vec<Result<Option<Manifest>, StoreError>> {
    for key in keys {
      self.count(key, "manifests");
    }

    self.inner.manifests(keys)
  }

  fn fetch_hashed(&self, key: &Key, manifest: &Manifest, dest: &Path, cancel: &Cancel) -> Result<bool, StoreError> {
    self.count(key, "fetch_hashed");
    self.inner.fetch_hashed(key, manifest, dest, cancel)
  }

  fn publish_absent(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.upload(manifest, "publish_absent", || self.inner.publish_absent(manifest, dir))
  }

  fn claim(&self, name: &str, claim: &Claim) -> Result<Claimed, StoreError> {
    self.inner.claim(name, claim)
  }

  fn release(&self, name: &str, owner: &str) -> Result<(), StoreError> {
    let released = self.inner.release(name, owner);

    self.rules.set(|seen| seen.events.push(Event::Released));

    released
  }
}

/// A local store, a tier folder and the watched tier's rules; the folders live as long as the value.
struct Rig {
  /// The local store, with the watched tier and no publisher.
  store: Store,
  /// The tier's steering and record.
  rules: Arc<Rules>,
  /// The tier's folder.
  drive: tempfile::TempDir,
  /// The store's folder.
  _root: tempfile::TempDir,
}

impl Rig {
  /// A fresh store over a fresh watched tier.
  fn new() -> Result<Self, Box<dyn std::error::Error>> {
    let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
    let rules = Arc::new(Rules::default());

    let tier = Watched {
      inner: DirTier::open(drive.path())?,
      rules: Arc::clone(&rules),
    };

    Ok(Self {
      store: Store::open(root.path())?.with_remote(tier),
      rules,
      drive,
      _root: root,
    })
  }

  /// The rig's store with a publisher of `queued` and `in_flight`.
  fn publishing(&self, queued: usize, in_flight: usize) -> Store {
    self.store.clone().with_publisher(Publisher { queued, in_flight })
  }

  /// Whether the tier holds `key`, read through a tier that counts nothing.
  fn on_tier(&self, key: &Key) -> Result<bool, StoreError> {
    DirTier::open(self.drive.path())?.has(key)
  }
}

/// The recipe of test artifact `n`.
fn recipe(n: usize) -> Recipe {
  Recipe::new("test.published", Producer::built_in("publisher-test", "1"))
    .params(&n)
    .expect("a number serialises")
}

/// Creates artifact `n` in `store`.
fn create(store: &Store, n: usize, determinism: Determinism) -> Created {
  store.get_or_create(&recipe(n), determinism, |dir| {
    Ok(std::fs::write(dir.join("n.txt"), n.to_string())?)
  })
}

/// The publisher's shared state of `store`.
fn shared(store: &Store) -> Result<&Shared, String> {
  store
    .publisher
    .as_deref()
    .map(|uploads| &*uploads.shared)
    .ok_or_else(|| "no publisher".into())
}

/// Waits until `ready` holds of the publisher's state of `store`, for at most [`PATIENCE`].
fn wait_state(store: &Store, ready: impl Fn(&State) -> bool) -> TestResult {
  let deadline = Instant::now() + PATIENCE;
  let shared = shared(store)?;

  while !ready(&lock(&shared.state)) {
    if Instant::now() > deadline {
      return Err("waited too long for the publisher".into());
    }

    std::thread::sleep(Duration::from_millis(1));
  }

  Ok(())
}

#[test]
fn get_or_create_returns_before_the_upload_with_the_publisher_on() -> TestResult {
  let rig = Rig::new()?;
  let store = rig.publishing(Publisher::QUEUED, Publisher::IN_FLIGHT);
  rig.rules.set(|seen| seen.shut = true);

  let (artifact, outcome) = create(&store, 0, Determinism::Recipe)?;

  assert_eq!(outcome, Outcome::Created);
  assert!(!rig.on_tier(&artifact.key())?, "returned while the upload is held");

  rig.rules.set(|seen| seen.shut = false);

  assert_eq!(store.flush_uploads(&Cancel::new())?, Flushed { uploads: 1 });
  assert!(rig.on_tier(&artifact.key())?);

  Ok(())
}

/// Fills a publisher of one waiting and one running upload while uploads are held, then starts a third create on a
/// thread of its own and returns once that create has installed its copy and is still blocked.
fn fill_and_block<'scope>(
  scope: &'scope std::thread::Scope<'scope, '_>,
  rig: &Rig,
  store: &'scope Store,
) -> Result<std::thread::ScopedJoinHandle<'scope, Created>, Box<dyn std::error::Error>> {
  rig.rules.set(|seen| seen.shut = true);

  create(store, 0, Determinism::Recipe)?;
  wait_state(store, |state| state.jobs.is_empty())?;
  create(store, 1, Determinism::Recipe)?;

  let third = scope.spawn(|| create(store, 2, Determinism::Recipe));

  let deadline = Instant::now() + PATIENCE;

  while !store.contains(&recipe(2).key()) {
    if Instant::now() > deadline {
      return Err("the third create never installed its copy".into());
    }

    std::thread::sleep(Duration::from_millis(1));
  }

  std::thread::sleep(SETTLE);
  assert!(!third.is_finished(), "a full queue makes the caller wait");

  Ok(third)
}

#[test]
fn a_full_queue_makes_the_caller_wait_and_drops_nothing() -> TestResult {
  let rig = Rig::new()?;
  let store = rig.publishing(1, 1);

  std::thread::scope(|scope| -> TestResult {
    let _reopen = Reopen(&rig.rules);
    let third = fill_and_block(scope, &rig, &store)?;

    rig.rules.set(|seen| seen.shut = false);
    third.join().map_err(|_| "the third create panicked")??;

    Ok(())
  })?;

  for n in 3..KEYS {
    create(&store, n, Determinism::Recipe)?;
  }

  assert_eq!(store.flush_uploads(&Cancel::new())?.uploads, KEYS);

  for n in 0..KEYS {
    assert!(rig.on_tier(&recipe(n).key())?, "artifact {n} reached the tier");
  }

  Ok(())
}

#[test]
fn a_full_queue_wait_holds_no_key_lock() -> TestResult {
  let rig = Rig::new()?;
  let store = rig.publishing(1, 1);

  std::thread::scope(|scope| -> TestResult {
    let _reopen = Reopen(&rig.rules);
    let third = fill_and_block(scope, &rig, &store)?;

    // The waiting caller's key is free, and another key's producer runs to the end. The caller drops the lock just
    // after its copy is installed, so a loaded machine may need a moment.
    let deadline = Instant::now() + PATIENCE;

    while store.try_lock_unfanned(&recipe(2).key())?.is_none() {
      if Instant::now() > deadline {
        return Err("the waiting caller kept its key locked".into());
      }

      std::thread::sleep(Duration::from_millis(1));
    }

    let (_, outcome) = create(&store.without_tier(), 3, Determinism::Recipe)?;
    assert_eq!(outcome, Outcome::Created);
    assert!(!third.is_finished());

    rig.rules.set(|seen| seen.shut = false);
    third.join().map_err(|_| "the third create panicked")??;

    Ok(())
  })?;

  assert_eq!(store.flush_uploads(&Cancel::new())?.uploads, 3);

  Ok(())
}

#[test]
fn the_publisher_is_off_by_default_and_uploads_before_return() -> TestResult {
  let rig = Rig::new()?;

  assert!(format!("{:?}", rig.store).contains("publisher: false"));
  assert!(format!("{:?}", rig.publishing(1, 1)).contains("publisher: true"));

  for n in 0..KEYS {
    let (artifact, _) = create(&rig.store, n, Determinism::Recipe)?;
    assert!(rig.on_tier(&artifact.key())?, "uploaded before return");
  }

  assert_eq!(rig.store.flush_uploads(&Cancel::new())?, Flushed::default());

  Ok(())
}

#[test]
fn the_workers_start_on_the_first_upload_only() -> TestResult {
  let rig = Rig::new()?;
  let store = rig.publishing(Publisher::QUEUED, 2);

  // Neither a miss without a tier copy nor a store that makes nothing starts a thread.
  assert!(store.get(&recipe(0).key())?.is_none());
  assert_eq!(lock(&shared(&store)?.state).workers, 0);

  create(&store, 0, Determinism::Recipe)?;
  assert_eq!(lock(&shared(&store)?.state).workers, 1);

  // A hit queues nothing.
  let (_, outcome) = create(&store, 0, Determinism::Recipe)?;
  assert_eq!(outcome, Outcome::Hit);
  assert_eq!(lock(&shared(&store)?.state).next, 1);

  for n in 1..KEYS {
    create(&store, n, Determinism::Recipe)?;
  }

  store.flush_uploads(&Cancel::new())?;
  assert_eq!(lock(&shared(&store)?.state).workers, 2, "at most the in-flight bound");

  let threads = lock(&rig.rules.state).threads.clone();
  assert!(
    threads.iter().all(|name| name.starts_with("the-store publish ")),
    "{threads:?}"
  );

  Ok(())
}

#[test]
fn dropping_every_handle_lets_queued_uploads_finish() -> TestResult {
  let rig = Rig::new()?;
  let store = rig.publishing(Publisher::QUEUED, 2);
  rig.rules.set(|seen| seen.shut = true);

  for n in 0..KEYS {
    create(&store.clone(), n, Determinism::Recipe)?;
  }

  drop(store);
  rig.rules.set(|seen| seen.shut = false);
  rig.rules.wait_for(|seen| seen.events.len() == KEYS)?;

  for n in 0..KEYS {
    assert!(rig.on_tier(&recipe(n).key())?, "artifact {n} reached the tier");
  }

  Ok(())
}

#[test]
fn store_stays_clone_send_sync() {
  /// Compiles only for a type that is all four.
  const fn assert<T: Clone + Send + Sync + std::fmt::Debug>() {}

  assert::<Store>();
}

#[test]
fn without_tier_drops_the_publisher() -> TestResult {
  let rig = Rig::new()?;
  let store = rig.publishing(Publisher::QUEUED, Publisher::IN_FLIGHT);
  let quiet = store.without_tier();

  assert!(format!("{quiet:?}").contains("publisher: false"));

  for n in 0..KEYS {
    create(&quiet, n, Determinism::Recipe)?;
  }

  assert!(rig.rules.calls().is_empty(), "no tier call");
  assert_eq!(lock(&shared(&store)?.state).next, 0, "no ticket");
  assert_eq!(store.flush_uploads(&Cancel::new())?.uploads, 0);

  Ok(())
}

#[test]
fn flush_uploads_waits_for_every_queued_upload() -> TestResult {
  let rig = Rig::new()?;
  let store = rig.publishing(Publisher::QUEUED, Publisher::IN_FLIGHT);
  rig.rules.set(|seen| seen.shut = true);

  for n in 0..KEYS {
    create(&store, n, Determinism::Recipe)?;
  }

  std::thread::scope(|scope| -> TestResult {
    let _reopen = Reopen(&rig.rules);
    let flush = scope.spawn(|| store.flush_uploads(&Cancel::new()));

    wait_state(&store, |state| state.flushing == 1)?;
    assert!(!flush.is_finished());

    rig.rules.set(|seen| seen.shut = false);

    assert_eq!(flush.join().map_err(|_| "the flush panicked")??.uploads, KEYS);
    assert_eq!(rig.rules.uploads(), KEYS, "every upload returned before the flush did");

    Ok(())
  })?;

  for n in 0..KEYS {
    assert!(rig.on_tier(&recipe(n).key())?);
  }

  Ok(())
}

#[test]
fn flush_uploads_without_a_publisher_is_ok_and_empty() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  assert_eq!(store.flush_uploads(&Cancel::new())?, Flushed::default());

  Ok(())
}

#[test]
fn a_failed_upload_surfaces_at_the_flush() -> TestResult {
  let rig = Rig::new()?;
  let store = rig.publishing(Publisher::QUEUED, Publisher::IN_FLIGHT);
  let bad = recipe(5).key();
  rig.rules.set(|seen| _ = seen.failing.insert(bad));

  for n in 0..KEYS {
    create(&store, n, Determinism::Recipe)?;
  }

  match store.flush_uploads(&Cancel::new()) {
    Err(StoreError::Publisher { key, failed, .. }) => assert_eq!((key, failed), (bad, 1)),
    other => return Err(format!("expected a publisher error, got {other:?}").into()),
  }

  for n in (0..KEYS).filter(|&n| n != 5) {
    assert!(rig.on_tier(&recipe(n).key())?, "artifact {n} reached the tier");
  }

  assert!(!rig.on_tier(&bad)?);
  assert!(store.get(&bad)?.is_some(), "the local copy still serves");
  assert_eq!(store.flush_uploads(&Cancel::new())?.uploads, 0, "reported once");

  Ok(())
}

#[test]
fn two_failures_report_the_lowest_ticket() -> TestResult {
  let rig = Rig::new()?;
  let store = rig.publishing(Publisher::QUEUED, 4);
  let (first, second) = (recipe(0).key(), recipe(1).key());

  // The earlier ticket's upload is held until the later one has failed.
  rig.rules.set(|seen| {
    seen.failing.extend([first, second]);
    seen.held.insert(first);
  });

  create(&store, 0, Determinism::Recipe)?;
  create(&store, 1, Determinism::Recipe)?;

  rig
    .rules
    .wait_for(|seen| seen.events.contains(&Event::Uploaded(second)))?;
  rig.rules.set(|seen| _ = seen.held.remove(&first));

  match store.flush_uploads(&Cancel::new()) {
    Err(StoreError::Publisher { key, failed, .. }) => assert_eq!((key, failed), (first, 2)),
    other => return Err(format!("expected a publisher error, got {other:?}").into()),
  }

  Ok(())
}

#[test]
fn a_flush_reports_only_failures_queued_before_it() -> TestResult {
  let rig = Rig::new()?;
  let store = rig.publishing(Publisher::QUEUED, Publisher::IN_FLIGHT);
  let (early, late) = (recipe(0).key(), recipe(1).key());

  rig.rules.set(|seen| {
    seen.held.insert(early);
    seen.failing.insert(late);
  });

  create(&store, 0, Determinism::Recipe)?;

  std::thread::scope(|scope| -> TestResult {
    let _reopen = Reopen(&rig.rules);
    let flush = scope.spawn(|| store.flush_uploads(&Cancel::new()));

    wait_state(&store, |state| state.flushing == 1)?;
    create(&store, 1, Determinism::Recipe)?;
    rig
      .rules
      .wait_for(|seen| seen.events.contains(&Event::Uploaded(late)))?;
    rig.rules.set(|seen| _ = seen.held.remove(&early));

    assert_eq!(flush.join().map_err(|_| "the flush panicked")??.uploads, 1);

    Ok(())
  })?;

  match store.flush_uploads(&Cancel::new()) {
    Err(StoreError::Publisher { key, failed, .. }) => assert_eq!((key, failed), (late, 1)),
    other => return Err(format!("expected a publisher error, got {other:?}").into()),
  }

  Ok(())
}

#[test]
fn a_cancelled_flush_returns_cancelled_and_the_uploads_still_finish() -> TestResult {
  let rig = Rig::new()?;
  let store = rig.publishing(Publisher::QUEUED, Publisher::IN_FLIGHT);
  rig.rules.set(|seen| seen.shut = true);

  for n in 0..4 {
    create(&store, n, Determinism::Recipe)?;
  }

  let cancel = Cancel::new();

  std::thread::scope(|scope| -> TestResult {
    let _reopen = Reopen(&rig.rules);
    let flush = scope.spawn(|| store.flush_uploads(&cancel));

    wait_state(&store, |state| state.flushing == 1)?;
    cancel.cancel();

    let flushed = flush.join().map_err(|_| "the flush panicked")?;
    assert!(matches!(flushed, Err(StoreError::Cancelled)), "{flushed:?}");

    Ok(())
  })?;

  rig.rules.set(|seen| seen.shut = false);

  assert_eq!(
    store.flush_uploads(&Cancel::new())?.uploads,
    4,
    "a cancelled flush counts nothing"
  );

  for n in 0..4 {
    assert!(rig.on_tier(&recipe(n).key())?);
  }

  Ok(())
}

#[test]
fn a_flush_with_a_fired_cancel_returns_cancelled_at_once() -> TestResult {
  let rig = Rig::new()?;
  let store = rig.publishing(Publisher::QUEUED, Publisher::IN_FLIGHT);
  rig.rules.set(|seen| seen.shut = true);

  for n in 0..4 {
    create(&store, n, Determinism::Recipe)?;
  }

  let fired = Cancel::new();
  fired.cancel();

  let (send, receive) = mpsc::channel();

  std::thread::scope(|scope| -> TestResult {
    let _reopen = Reopen(&rig.rules);
    scope.spawn(|| send.send(store.flush_uploads(&fired)));

    // With the gate shut, a flush that waited would never answer.
    let flushed = receive.recv_timeout(PATIENCE)?;
    assert!(matches!(flushed, Err(StoreError::Cancelled)), "{flushed:?}");

    Ok(())
  })?;

  rig.rules.set(|seen| seen.shut = false);
  assert_eq!(store.flush_uploads(&Cancel::new())?.uploads, 4);

  for n in 0..4 {
    assert!(rig.on_tier(&recipe(n).key())?);
  }

  Ok(())
}

#[test]
fn a_flush_never_waits_for_uploads_queued_after_it() -> TestResult {
  let rig = Rig::new()?;
  let store = rig.publishing(Publisher::QUEUED, Publisher::IN_FLIGHT);
  let (early, late) = (recipe(0).key(), recipe(1).key());

  rig.rules.set(|seen| seen.held.extend([early, late]));
  create(&store, 0, Determinism::Recipe)?;

  std::thread::scope(|scope| -> TestResult {
    let _reopen = Reopen(&rig.rules);
    let flush = scope.spawn(|| store.flush_uploads(&Cancel::new()));

    wait_state(&store, |state| state.flushing == 1)?;
    create(&store, 1, Determinism::Recipe)?;
    rig.rules.set(|seen| _ = seen.held.remove(&early));

    // The later upload is still held, and the flush returns all the same.
    assert_eq!(flush.join().map_err(|_| "the flush panicked")??.uploads, 1);
    assert!(!rig.on_tier(&late)?);

    Ok(())
  })?;

  rig.rules.set(|seen| _ = seen.held.remove(&late));
  assert_eq!(store.flush_uploads(&Cancel::new())?.uploads, 1);
  assert!(rig.on_tier(&late)?);

  Ok(())
}

#[cfg(debug_assertions)]
#[test]
fn flush_uploads_refuses_on_a_runtime_thread() -> TestResult {
  let rig = Rig::new()?;
  let store = rig.publishing(1, 1);

  let joined = std::thread::spawn(move || {
    crate::io::mark_runtime_thread();
    store.flush_uploads(&Cancel::new())
  })
  .join();

  let panic = joined.err().ok_or("the flush ran on a runtime thread")?;
  let message = panic.downcast_ref::<String>().cloned().unwrap_or_default();

  assert!(message.contains("Store::flush_uploads"), "{message}");

  Ok(())
}

#[test]
fn a_claim_released_after_flush_never_precedes_its_artifacts() -> TestResult {
  for in_flight in [1, 4] {
    for round in 0..ORDER_ROUNDS {
      let rig = Rig::new()?;
      let store = rig.publishing(Publisher::QUEUED, in_flight);
      let tier = Arc::clone(store.remote().ok_or("a tier")?);

      let claim = Claim {
        owner: "worker".into(),
        host: "here".into(),
        pid: 1,
        expires_unix_ms: u64::MAX,
        note: Vec::new(),
      };

      assert_eq!(tier.claim("run", &claim)?, Claimed::Mine);

      for n in 0..KEYS {
        create(&store, n, Determinism::Recipe)?;
      }

      store.flush_uploads(&Cancel::new())?;
      tier.release("run", "worker")?;

      let events = lock(&rig.rules.state).events.clone();
      let released = events.iter().position(|event| *event == Event::Released);

      assert_eq!(released, Some(KEYS), "in flight {in_flight}, round {round}: {events:?}");
    }
  }

  Ok(())
}

#[test]
fn no_key_is_pushed_twice_with_the_publisher_on() -> TestResult {
  let rig = Rig::new()?;
  let store = rig.publishing(Publisher::QUEUED, Publisher::IN_FLIGHT);

  std::thread::scope(|scope| -> TestResult {
    let askers: Vec<_> = (0..8)
      .map(|_| {
        scope.spawn(|| -> Result<(), StoreError> {
          for n in 0..KEYS {
            create(&store, n, Determinism::Recipe)?;
          }

          Ok(())
        })
      })
      .collect();

    for asker in askers {
      asker.join().map_err(|_| "an asker panicked")??;
    }

    Ok(())
  })?;

  store.flush_uploads(&Cancel::new())?;

  let calls = rig.rules.calls();

  for n in 0..KEYS {
    let key = recipe(n).key();
    let uploads: u64 = ["publish", "publish_absent", "replace"]
      .iter()
      .map(|method| calls.get(&(key, *method)).copied().unwrap_or(0))
      .sum();

    assert_eq!(uploads, 1, "artifact {n}");
  }

  Ok(())
}

/// Creates [`KEYS`] artifacts on a fresh rig, with a publisher of `in_flight` uploads at once or none, flushes, and
/// returns the outcomes, the tier calls per key and method, and the manifests the tier holds.
fn run_creates(in_flight: Option<usize>, determinism: Determinism) -> Result<Run, Box<dyn std::error::Error>> {
  let rig = Rig::new()?;
  let store = match in_flight {
    Some(in_flight) => rig.publishing(Publisher::QUEUED, in_flight),
    None => rig.store.clone(),
  };

  let mut outcomes = Vec::with_capacity(KEYS);

  for n in 0..KEYS {
    outcomes.push(create(&store, n, determinism)?.1);
  }

  store.flush_uploads(&Cancel::new())?;

  let tier = DirTier::open(rig.drive.path())?;
  let outputs = (0..KEYS)
    .map(|n| {
      tier
        .manifest(&recipe(n).key())
        .map(|found| found.map(|manifest| manifest.output))
    })
    .collect::<Result<Vec<_>, _>>()?;

  Ok((outcomes, rig.rules.calls(), outputs))
}

#[test]
fn tier_calls_per_key_are_equal_with_the_publisher_on_and_off() -> TestResult {
  for determinism in [Determinism::Exact, Determinism::Recipe] {
    let (_, off, _) = run_creates(None, determinism)?;
    let (_, on, _) = run_creates(Some(Publisher::IN_FLIGHT), determinism)?;

    // The lookup before staging, the Exact check beside the flush, and one upload that knows the tier lacks the key.
    let per_key: &[(&'static str, u64)] = match determinism {
      Determinism::Exact => &[("manifest", 1), ("manifest_bytes", 1), ("publish_absent", 1)],
      Determinism::Recipe => &[("manifest_bytes", 1), ("publish", 1)],
    };

    let expected: Calls = (0..KEYS)
      .flat_map(|n| {
        per_key
          .iter()
          .map(move |&(method, count)| ((recipe(n).key(), method), count))
      })
      .collect();

    assert_eq!(off, expected, "{determinism:?}");
    assert_eq!(on, off, "{determinism:?}");
  }

  Ok(())
}

#[test]
fn results_do_not_depend_on_thread_counts() -> TestResult {
  let one = run_creates(Some(1), Determinism::Exact)?;
  let four = run_creates(Some(4), Determinism::Exact)?;

  assert_eq!(one.0, vec![Outcome::Created; KEYS]);
  assert_eq!(one, four);
  assert!(one.2.iter().all(Option::is_some), "every key on the tier");

  Ok(())
}
