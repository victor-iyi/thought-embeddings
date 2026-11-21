//! The exit order: flush, then shutdown, each once, whatever the flush does.

use std::cell::RefCell;
use std::error::Error;
use std::process::Command;
use std::time::Duration;

use the_io::Shutdown;
use the_store::{Cancel, Determinism, DirTier, Flushed, Key, Producer, Publisher, Recipe, Store, StoreError};

use super::{Closed, close, close_with};

type TestResult = Result<(), Box<dyn Error>>;

/// Uploads queued before the interrupted close: enough to fill the queue more than once over.
const QUEUED_UPLOADS: usize = 16;

/// Uploads the child process queues before it closes.
const CHILD_UPLOADS: usize = 4;

/// The variable that makes the child test do its work; not a `THE_*` name, so no `.env` reaches it.
const CLOSE_CHILD_ENV: &str = "CLOSE_CHILD";

/// A limit no stand-in comes near.
const PLENTY: Duration = Duration::from_secs(60);

/// A shutdown report that finished with nothing in flight.
const QUIET: Shutdown = Shutdown {
  finished: true,
  jobs_left: 0,
};

/// A publisher failure, as a flush reports one.
fn publisher_error() -> StoreError {
  StoreError::Publisher {
    key: Key::from_bytes([7; 32]),
    failed: 1,
    source: Box::new(StoreError::Cancelled),
  }
}

#[test]
fn close_flushes_before_it_shuts_down() -> TestResult {
  let log = RefCell::new(Vec::new());

  let closed = close_with(
    false,
    PLENTY,
    |_| {
      log.borrow_mut().push("flush");
      Ok(Flushed::default())
    },
    |_| {
      log.borrow_mut().push("shutdown");
      QUIET
    },
  )?;

  assert_eq!(*log.borrow(), ["flush", "shutdown"]);
  assert_eq!(closed.flushed, Some(Flushed::default()));
  assert!(!closed.interrupted);

  Ok(())
}

#[test]
fn a_failed_flush_still_shuts_down_then_returns_the_error() {
  let log = RefCell::new(Vec::new());
  let failure = publisher_error();

  let error = close_with(
    false,
    PLENTY,
    |_| {
      log.borrow_mut().push("flush");
      Err(failure)
    },
    |_| {
      log.borrow_mut().push("shutdown");
      QUIET
    },
  )
  .unwrap_err();

  assert_eq!(*log.borrow(), ["flush", "shutdown"]);
  assert!(matches!(error, StoreError::Publisher { failed: 1, .. }), "{error:?}");
}

#[test]
fn a_flush_past_the_limit_is_cancelled_and_shutdown_still_runs() -> TestResult {
  let limit = Duration::from_millis(50);
  let given = RefCell::new(None);

  let closed = close_with(
    false,
    limit,
    |cancel| {
      // Waits on the cancel it was given, as the real flush does; it ends only because the deadline fired.
      let _ = cancel.wait_timeout(PLENTY);

      Err(StoreError::Cancelled)
    },
    |left| {
      *given.borrow_mut() = Some(left);
      QUIET
    },
  )?;

  assert_eq!(closed.flushed, None);
  assert!(given.borrow().is_some_and(|left| left <= limit), "{given:?}");

  Ok(())
}

#[test]
fn an_interrupted_close_still_waits_for_queued_uploads() -> TestResult {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?
    .with_remote(DirTier::open(drive.path())?)
    .with_publisher(Publisher::default());

  let keys = create_artifacts(&store, QUEUED_UPLOADS)?;

  // The host was interrupted: the root has fired, yet the flush runs on a cancel of its own.
  let root_cancel = Cancel::new();
  root_cancel.cancel();

  let closed = close_with(
    root_cancel.is_cancelled(),
    PLENTY,
    |flush| store.flush_uploads(flush),
    |_| QUIET,
  )?;

  let tier = DirTier::open(drive.path())?;
  for key in &keys {
    assert!(the_store::Tier::has(&tier, key)?, "{key} reached the remote");
  }

  assert_eq!(closed.flushed.map(|flushed| flushed.uploads), Some(QUEUED_UPLOADS));
  assert!(closed.interrupted);

  Ok(())
}

#[test]
fn close_without_a_store_only_shuts_down() -> TestResult {
  let log = RefCell::new(Vec::new());

  let closed = close_with(
    false,
    PLENTY,
    |_| Ok(Flushed::default()),
    |_| {
      log.borrow_mut().push("shutdown");
      QUIET
    },
  )?;

  assert_eq!(*log.borrow(), ["shutdown"]);
  assert_eq!(closed.flushed, Some(Flushed::default()));

  // The public form with no store flushes nothing and reports the same.
  let closed = close(None, &Cancel::new(), PLENTY)?;
  assert_eq!(closed.flushed, Some(Flushed::default()));

  Ok(())
}

#[test]
fn close_in_a_fresh_process_flushes_then_shuts_down() -> TestResult {
  let name = "close::tests::the_child_of_a_fresh_process_close";

  let output = Command::new(std::env::current_exe()?)
    .args(["--exact", name, "--nocapture"])
    .env(CLOSE_CHILD_ENV, "1")
    .env("THE_NO_DOTENV", "1")
    .output()?;

  assert!(
    output.status.success(),
    "{}\n{}",
    String::from_utf8_lossy(&output.stdout),
    String::from_utf8_lossy(&output.stderr)
  );

  Ok(())
}

/// The child of the test above: closes a store with queued uploads in a process of its own, where no other test's job
/// can slow the shutdown. It does nothing unless the parent set [`CLOSE_CHILD_ENV`].
#[test]
fn the_child_of_a_fresh_process_close() -> TestResult {
  if std::env::var_os(CLOSE_CHILD_ENV).is_none() {
    return Ok(());
  }

  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?
    .with_remote(DirTier::open(drive.path())?)
    .with_publisher(Publisher::default());
  let keys = create_artifacts(&store, CHILD_UPLOADS)?;

  let closed: Closed = close(Some(&store), &Cancel::new(), PLENTY)?;

  assert_eq!(
    closed.shutdown,
    Shutdown {
      finished: true,
      jobs_left: 0
    }
  );
  assert_eq!(closed.flushed.map(|flushed| flushed.uploads), Some(CHILD_UPLOADS));

  let tier = DirTier::open(drive.path())?;
  for key in &keys {
    assert!(the_store::Tier::has(&tier, key)?, "{key} reached the remote");
  }

  Ok(())
}

/// Creates `count` small artifacts in `store`, each queued to its publisher, and returns their keys.
fn create_artifacts(store: &Store, count: usize) -> Result<Vec<Key>, Box<dyn Error>> {
  (0..count)
    .map(|n| {
      let recipe = Recipe::new("test.closed", Producer::built_in("close-test", "1")).params(&n)?;
      let (artifact, _) = store.get_or_create(&recipe, Determinism::Recipe, |dir| {
        Ok(std::fs::write(dir.join("n.txt"), n.to_string())?)
      })?;

      Ok(artifact.key())
    })
    .collect()
}
