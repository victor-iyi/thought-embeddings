//! The `.part.state` a download left before the HTTP client changed: written once by an ignored generator, and read
//! back by the tests that prove a state of that client still resumes and is written byte for byte the same.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use the_adapter::RemoteFile;
use the_store::Cancel;

use super::{Bench, FAST, Reply, TestResult, serve, stream};
use crate::fetch::Fetched;
use crate::fetch::hashes::Hashes;
use crate::fetch::partial::partial_path;
use crate::fetch::retry::Retry;
use crate::fetch::state::{save, state_path};
use crate::testing::sha256;

/// The length of the body the fixture was made from: three blocks.
const BODY_BYTES: usize = 3 << 20;

/// Bytes the interrupted download received: a little past its second block.
const ARRIVED: usize = (2 << 20) + 1000;

/// Where the fixture lives in the tree.
fn fixture() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/fetch/tests/fixtures/previous-client.part.state")
}

// Run once, with the client the downloads used before this one, to write the fixture; never in a normal run, since
// it would then write the fixture with the client of the day.
#[test]
#[ignore = "it wrote the fixture with the previous HTTP client; run it again only to write a new one"]
fn write_the_fixture_with_the_client_of_the_day() -> TestResult {
  let body = Arc::new(stream(BODY_BYTES));
  let bench = Bench::new()?;
  let cancel = Cancel::new();

  let (address, _server) = {
    let (body, flag) = (Arc::clone(&body), cancel.clone());

    serve(move |_, _| {
      let flag = flag.clone();

      // The first two blocks and a little more at once; then the fetch is cancelled, and the rest comes too late.
      let then_cancel = move || {
        std::thread::sleep(Duration::from_millis(200));
        flag.cancel();
        std::thread::sleep(Duration::from_secs(3));
      };

      Reply {
        headers: vec![("content-length", body.len().to_string())],
        rest: vec![(Box::new(then_cancel), body[ARRIVED..].to_vec())],
        ..Reply::cut(&body[..ARRIVED])
      }
    })
  };

  let file = RemoteFile {
    path: "file.csv".to_owned(),
    url: format!("{address}/file.csv"),
    bytes: Some(BODY_BYTES as u64),
    sha256: Some(sha256(&body)),
  };

  // A short patience with silence, so the cancelled fetch stops at its next read.
  let impatient = Retry {
    stall: Duration::from_secs(1),
    ..FAST
  };

  let error = bench.fetch_file_until(&file, &impatient, &cancel).unwrap_err();
  assert!(error.is_cancelled(), "{error}");

  let partial = partial_path(&bench.root().join("file.csv"));
  assert_eq!(fs::metadata(&partial)?.len(), ARRIVED as u64);

  fs::create_dir_all(fixture().parent().ok_or("a parent")?)?;
  fs::copy(state_path(&partial), fixture())?;

  Ok(())
}

/// The stamp a state records for the file whose metadata is `meta`, as JSON: size, times, inode and device.
#[cfg(unix)]
fn stamp(meta: &fs::Metadata) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
  use std::os::unix::fs::MetadataExt as _;

  let modified = meta.modified()?.duration_since(std::time::UNIX_EPOCH)?.as_nanos();
  let changed = meta.ctime() * 1_000_000_000 + meta.ctime_nsec();

  Ok(serde_json::json!({
    "bytes": meta.len(),
    "modified_ns": i64::try_from(modified)?,
    "changed_ns": changed,
    "inode": meta.ino(),
    "device": meta.dev(),
  }))
}

/// The fixture copied beside a partial file rebuilt from the body, its stamp rewritten to that file's.
#[cfg(unix)]
fn rebuilt(partial: &Path, body: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
  let mut state: serde_json::Value = serde_json::from_slice(&fs::read(fixture())?)?;
  let length = usize::try_from(
    state["file"]["bytes"]
      .as_u64()
      .ok_or("the fixture's stamp has a size")?,
  )?;

  fs::write(partial, &body[..length])?;
  state["file"] = stamp(&fs::metadata(partial)?)?;
  fs::write(state_path(partial), serde_json::to_vec(&state)?)?;

  Ok(())
}

#[test]
#[cfg(unix)]
fn a_state_written_by_the_previous_client_resumes() -> TestResult {
  let body = Arc::new(stream(BODY_BYTES));

  let (address, server) = {
    let body = Arc::clone(&body);

    serve(move |request, _| Reply::file(&body, request.range))
  };

  let bench = Bench::new()?;
  let partial = partial_path(&bench.root().join("file.csv"));
  rebuilt(&partial, &body)?;

  let file = RemoteFile {
    path: "file.csv".to_owned(),
    url: format!("{address}/file.csv"),
    bytes: Some(BODY_BYTES as u64),
    sha256: Some(sha256(&body)),
  };

  let fetched = bench.fetch_file(&file, &FAST)?;

  assert_eq!(fetched.outcome, Fetched::Resumed);
  assert_eq!(
    server.seen().into_iter().map(|seen| seen.range).collect::<Vec<_>>(),
    [Some(ARRIVED as u64)]
  );
  assert_eq!(bench.read()?, *body);
  assert_eq!(
    bench.transferred(),
    (BODY_BYTES - ARRIVED) as u64,
    "the kept bytes were not asked for again"
  );

  Ok(())
}

#[test]
fn the_state_is_written_byte_identical() -> TestResult {
  let body = stream(BODY_BYTES);
  let dir = tempfile::tempdir()?;
  let partial = dir.path().join("file.csv.part");
  fs::write(&partial, &body[..ARRIVED])?;

  let mut hashes = Hashes::new();
  hashes.update(&body[..ARRIVED]);
  save(&partial, &hashes, &fs::metadata(&partial)?)?;

  let (ours, theirs) = (
    fs::read_to_string(state_path(&partial))?,
    fs::read_to_string(fixture())?,
  );

  // Everything before the stamp, byte for byte; the stamp names this file, so only its fields are compared.
  let split = |text: &str| {
    text
      .split_once(",\"file\":")
      .map(|(head, stamp)| (head.to_owned(), stamp.to_owned()))
  };
  let ((our_head, our_stamp), (their_head, their_stamp)) =
    (split(&ours).ok_or("ours")?, split(&theirs).ok_or("theirs")?);

  assert_eq!(our_head, their_head);

  let keys = |stamp: &str| -> Result<Vec<String>, serde_json::Error> {
    let fields: serde_json::Map<String, serde_json::Value> =
      serde_json::from_str(stamp.strip_suffix('}').unwrap_or(stamp))?;

    Ok(fields.keys().cloned().collect())
  };

  assert_eq!(keys(&our_stamp)?, keys(&their_stamp)?);

  Ok(())
}
