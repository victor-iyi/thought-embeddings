//! A stream's buffers and checkpoints: four buffers and one writer per file, a state saved only for synced bytes, a
//! dropped or cancelled download that still ends with its closing checkpoint, and `done` after the fingerprint.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use the_adapter::RemoteFile;
use the_store::Cancel;

use super::{Bench, FAST, Reply, TestResult, direct, honest, serve, stream};
use crate::fetch::disk::{CHECKPOINT_BYTES, Writing};
use crate::fetch::files::fetch_files_with;
use crate::fetch::gauge::{self, Kind};
use crate::fetch::hashes::Hashes;
use crate::fetch::lock::{PartLock, Taken};
use crate::fetch::partial::partial_path;
use crate::fetch::run::fetch_listed;
use crate::fetch::state::{hash_partial, state_path};
use crate::fetch::{FetchOptions, Settings, fetch_files_async, wait_for};
use crate::jobs::Options;
use crate::testing::{Wait, sha256};

/// A mebibyte, the size of a buffer and of a hashed block.
const MIB: usize = 1 << 20;

/// The checkpoint interval these tests give the writer: a few hashed blocks, so the promises cost little memory.
const CHECKPOINT: usize = 4 * MIB;

/// The writer's own checkpoint interval as a length (64 MiB fits every target's `usize`).
const DEFAULT_CHECKPOINT: usize = 1 << 26;

/// `file.bin` at `address`, holding `body`.
fn published(address: &str, body: &[u8]) -> RemoteFile {
  RemoteFile {
    path: "file.bin".to_owned(),
    url: format!("{address}/file.bin"),
    bytes: Some(body.len() as u64),
    sha256: Some(sha256(body)),
  }
}

/// A reply of `body[..sent]`, then a piece sent only once `release` is set (or a minute passed), then the rest.
fn held(body: &[u8], sent: usize, release: &Arc<AtomicBool>, then: impl FnOnce() + Send + 'static) -> Reply {
  let release = Arc::clone(release);

  let wait: Wait = Box::new(move || {
    then();

    let deadline = Instant::now() + Duration::from_secs(60);

    while !release.load(Ordering::SeqCst) && Instant::now() < deadline {
      std::thread::sleep(Duration::from_millis(5));
    }
  });

  Reply {
    rest: vec![(wait, body[sent..].to_vec())],
    ..Reply::ok(&body[..sent])
  }
}

/// Waits until the lock beside `target`'s partial file is free, and takes it.
fn lock_when_free(target: &Path) -> Result<PartLock, Box<dyn std::error::Error>> {
  let deadline = Instant::now() + Duration::from_secs(30);

  loop {
    if let Taken::Locked(lock) = PartLock::try_take(target)? {
      return Ok(lock);
    }

    if Instant::now() > deadline {
      return Err("the lock was never let go".into());
    }

    std::thread::sleep(Duration::from_millis(5));
  }
}

/// Checks that the state beside `partial` is used as it is, covers the closed blocks of the file's bytes, and holds
/// the hashes of exactly those bytes of `body`.
fn state_fits(partial: &Path, body: &[u8]) -> TestResult {
  let length = usize::try_from(fs::metadata(partial)?.len())?;
  let saved: serde_json::Value = serde_json::from_slice(&fs::read(state_path(partial))?)?;

  // The blocks a byte followed: what `Hashes::saved` gives for this many bytes.
  let mut expected = Hashes::new();
  expected.update(&body[..length]);

  let expected = serde_json::to_value(expected.saved().ok_or("a block a byte followed")?)?;

  assert_eq!(
    saved["hashes"], expected,
    "the state covers the closed blocks of the bytes on disk"
  );
  assert_eq!(saved["file"]["bytes"], length, "its stamp is the file's as it is");

  // The stamp is the file's: the state is used, so it stays, and the hashes go on from it.
  let resumed = hash_partial(partial, None)?;

  assert!(state_path(partial).exists(), "the state was used");
  assert_eq!(resumed.finish(), Some(direct(&body[..length])));

  Ok(())
}

#[test]
fn the_checkpoint_interval_is_the_writers() -> TestResult {
  assert_eq!(DEFAULT_CHECKPOINT as u64, CHECKPOINT_BYTES);

  // A file no test shortened gets the default.
  let dir = tempfile::tempdir()?;
  let path = dir.path().join("file.bin.part");
  let writing = Writing::new(fs::File::create(&path)?, Hashes::new(), path);

  assert_eq!(writing.checkpoint, CHECKPOINT_BYTES);

  Ok(())
}

#[test]
fn a_stream_holds_at_most_four_buffers() -> TestResult {
  let body = Arc::new(stream(2 * CHECKPOINT));
  let (address, _server) = serve({
    let body = Arc::clone(&body);

    move |request, _| Reply::file(&body, request.range)
  });

  let bench = Bench::new()?;
  let partial = partial_path(&bench.root().join("file.bin"));
  gauge::checkpoint_every(&partial, CHECKPOINT as u64);

  // A writer slower than the socket: the buffers fill up.
  gauge::slow_writes(&partial, Duration::from_millis(5));

  bench.fetch_file(&published(&address, &body), &FAST)?;

  assert_eq!(
    gauge::most(&partial, Kind::Buffers),
    4,
    "four buffers at most, all of them in use"
  );
  assert_eq!(gauge::most(&partial, Kind::Writers), 1, "one write at a time");

  Ok(())
}

#[test]
fn a_dropped_future_leaves_a_state_equal_to_the_synced_bytes() -> TestResult {
  let body = Arc::new(stream(CHECKPOINT + 3 * MIB));
  let cancel = Cancel::new();
  let release = Arc::new(AtomicBool::new(false));

  // Past one checkpoint and two more blocks, the host holds the rest, and the fetch is dropped.
  let (address, _server) = {
    let (body, flag, release) = (Arc::clone(&body), cancel.clone(), Arc::clone(&release));

    serve(move |_, _| {
      let flag = flag.clone();

      held(&body, CHECKPOINT + 2 * MIB + 100, &release, move || {
        std::thread::sleep(Duration::from_millis(300));
        flag.cancel();
      })
    })
  };

  let dest = tempfile::tempdir()?;
  let target = dest.path().join("file.bin");
  gauge::checkpoint_every(&partial_path(&target), CHECKPOINT as u64);

  let work = fetch_files_async(
    vec![published(&address, &body)],
    dest.path().to_path_buf(),
    FetchOptions::default(),
    cancel.clone(),
    |_, _| {},
  );

  assert!(the_io::block_on(work, &cancel).is_err(), "the fetch was dropped");
  release.store(true, Ordering::SeqCst);

  // Once the writer let go of the lock, its closing checkpoint is on disk.
  let lock = lock_when_free(&target)?;
  state_fits(&partial_path(&target), &body)?;
  drop(lock);

  Ok(())
}

#[test]
fn a_state_read_at_any_point_never_claims_more_than_the_file_holds() -> TestResult {
  let body = Arc::new(stream(2 * CHECKPOINT + 5 * MIB));

  let (address, _server) = serve({
    let body = Arc::clone(&body);

    move |request, _| Reply::file(&body, request.range)
  });

  let bench = Bench::new()?;
  let partial = partial_path(&bench.root().join("file.bin"));
  gauge::checkpoint_every(&partial, CHECKPOINT as u64);
  let (finished, readings) = (Arc::new(AtomicBool::new(false)), Arc::new(Mutex::new(Vec::new())));

  // A reader that keeps looking: the state first, then the file, so the file can only have grown in between.
  let reader = {
    let (partial, finished, readings) = (partial.clone(), Arc::clone(&finished), Arc::clone(&readings));

    std::thread::spawn(move || {
      while !finished.load(Ordering::SeqCst) {
        let claimed = fs::read(state_path(&partial))
          .ok()
          .and_then(|text| serde_json::from_slice::<serde_json::Value>(&text).ok())
          .and_then(|state| state["hashes"]["bytes"].as_u64());

        if let (Some(claimed), Ok(meta)) = (claimed, fs::metadata(&partial)) {
          readings
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((claimed, meta.len()));
        }

        std::thread::sleep(Duration::from_millis(1));
      }
    })
  };

  let fetched = bench.fetch_file(&published(&address, &body), &FAST);
  finished.store(true, Ordering::SeqCst);
  reader.join().map_err(|_| "the reader panicked")?;

  fetched?;

  let readings = readings.lock().unwrap_or_else(PoisonError::into_inner).clone();

  assert!(!readings.is_empty(), "a state was there to be read");
  assert!(
    readings.iter().all(|(claimed, length)| claimed <= length),
    "{readings:?}"
  );

  Ok(())
}

#[test]
fn a_cancelled_sync_fetch_returns_only_after_its_writes_end() -> TestResult {
  let body = Arc::new(stream(6 * MIB));
  let cancel = Cancel::new();
  let release = Arc::new(AtomicBool::new(false));

  let (address, _server) = {
    let (body, flag, release) = (Arc::clone(&body), cancel.clone(), Arc::clone(&release));

    serve(move |_, _| {
      let flag = flag.clone();

      held(&body, 4 * MIB + 100, &release, move || {
        std::thread::sleep(Duration::from_millis(100));
        flag.cancel();
      })
    })
  };

  let dest = tempfile::tempdir()?;
  let target = dest.path().join("file.bin");
  let partial = partial_path(&target);

  // Slow writes: when the cancel comes, buffers still wait to be written.
  gauge::slow_writes(&partial, Duration::from_millis(50));

  let error = fetch_files_with(
    &[published(&address, &body)],
    dest.path(),
    &FetchOptions::default(),
    &cancel,
    &FAST,
  )
  .unwrap_err();
  release.store(true, Ordering::SeqCst);

  assert!(error.is_cancelled(), "{error}");

  // Its writes are over: the lock is free at once, and the closing checkpoint is there.
  let lock = match PartLock::try_take(&target)? {
    Taken::Locked(lock) => lock,
    other => return Err(format!("the lock was still held: {other:?}").into()),
  };

  state_fits(&partial, &body)?;
  drop(lock);

  Ok(())
}

#[test]
fn done_never_precedes_the_fingerprint_record() -> TestResult {
  let (address, _server) = serve(honest);
  let bench = Bench::new()?;
  let root = bench.root();
  fs::write(root.join("present.csv"), super::BODY)?;

  let files: Vec<RemoteFile> = ["a.csv", "b.csv", "c.csv", "present.csv"]
    .into_iter()
    .map(|name| RemoteFile {
      path: name.to_owned(),
      url: format!("{address}/{name}"),
      bytes: Some(super::BODY.len() as u64),
      sha256: None,
    })
    .collect();

  let seen: Arc<Mutex<Vec<(usize, bool)>>> = Arc::default();

  let done = {
    let (seen, root) = (Arc::clone(&seen), root.clone());

    move |index: usize, fetched: &crate::fetch::FetchedFile| {
      let recorded =
        fetched.outcome == crate::fetch::Fetched::Present || gauge::was_recorded(&root.join(&fetched.path));

      seen
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push((index, recorded));
    }
  };

  let settings = Settings {
    retry: FAST,
    ..Settings::default()
  };

  let writes = settings.writes.clone();
  let options = Options::default();
  let work = fetch_listed(
    bench.store.clone(),
    "toy".to_owned(),
    files,
    root.clone(),
    options.clone(),
    settings,
    done,
  );
  let summary = wait_for(work, &options.cancel, &root, "the test", &writes)?;

  assert_eq!(summary.files.len(), 4);

  let mut seen = seen.lock().unwrap_or_else(PoisonError::into_inner).clone();
  seen.sort_unstable();

  assert_eq!(
    seen,
    [(0, true), (1, true), (2, true), (3, true)],
    "every file reported once, after its record"
  );

  Ok(())
}
