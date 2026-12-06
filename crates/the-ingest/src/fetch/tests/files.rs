//! `fetch_files`: a plain list of files is downloaded, resumed and checked without an adapter or a store, and a header
//! (a token) is sent only when set and never logged.

use std::fmt::{self, Write as _};
use std::fs;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use the_adapter::{IngestError, RemoteFile};
use the_store::Cancel;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

use super::{BODY, FAST, Reply, TestResult, honest, serve};
use crate::fetch::files::{fetch_files_with, in_place};
use crate::fetch::lock::{PartLock, Taken};
use crate::fetch::partial::partial_path;
use crate::fetch::state::state_path;
use crate::fetch::{FetchOptions, Obtained};
use crate::testing::sha256;

/// A token no log line may hold.
const TOKEN: &str = "hf_secret_token_value";

/// `BODY` at `<address>/<name>`, with the size and checksum it is published with.
fn listed(address: &str, name: &str, bytes: Option<u64>, sha: Option<String>) -> RemoteFile {
  RemoteFile {
    path: name.to_owned(),
    url: format!("{address}/{name}"),
    bytes,
    sha256: sha,
  }
}

/// `file` fetched into `dest` with the fast retry policy.
fn get(files: &[RemoteFile], dest: &std::path::Path, options: &FetchOptions) -> Result<Vec<Obtained>, IngestError> {
  fetch_files_with(files, dest, options, &Cancel::new(), &FAST)
}

/// Writes the first `length` bytes of `BODY` where a cut download of `name` would have left them.
fn leave_partial(dest: &std::path::Path, name: &str, length: usize) -> std::io::Result<()> {
  fs::write(partial_path(&dest.join(name)), &BODY[..length])
}

#[test]
fn a_cut_download_resumes_from_its_partial_file_with_a_range_request() -> TestResult {
  let (address, server) = serve(honest);
  let dest = tempfile::tempdir()?;
  leave_partial(dest.path(), "file.csv", 8)?;

  let file = listed(&address, "file.csv", Some(20), Some(sha256(BODY)));
  let got = get(&[file], dest.path(), &FetchOptions::default())?;

  assert_eq!(got.len(), 1);
  assert!(got[0].resumed);
  assert_eq!((got[0].bytes, got[0].sha256.as_str()), (20, sha256(BODY).as_str()));
  assert_eq!(fs::read(&got[0].path)?, BODY);
  assert_eq!(got[0].path, dest.path().join("file.csv"));

  let ranges: Vec<_> = server.seen().into_iter().map(|s| s.range).collect();
  assert_eq!(ranges, [Some(8)], "only the rest was asked for");

  assert!(!partial_path(&got[0].path).exists());
  assert!(!state_path(&partial_path(&got[0].path)).exists());

  Ok(())
}

#[test]
fn a_host_that_ignores_the_range_falls_back_to_a_full_download() -> TestResult {
  // Every request is answered with the whole file, the range or not.
  let (address, server) = serve(|_, _| Reply::ok(BODY));
  let dest = tempfile::tempdir()?;
  leave_partial(dest.path(), "file.csv", 8)?;

  let file = listed(&address, "file.csv", Some(20), Some(sha256(BODY)));
  let got = get(&[file], dest.path(), &FetchOptions::default())?;

  assert!(!got[0].resumed, "the partial bytes were dropped, not kept");
  assert_eq!(fs::read(&got[0].path)?, BODY);

  let ranges: Vec<_> = server.seen().into_iter().map(|s| s.range).collect();
  assert_eq!(ranges, [Some(8)]);

  Ok(())
}

#[test]
fn a_wrong_checksum_leaves_nothing_behind() -> TestResult {
  let (address, _server) = serve(honest);
  let dest = tempfile::tempdir()?;

  let file = listed(&address, "file.csv", Some(20), Some(sha256(b"something else")));
  let error = get(&[file], dest.path(), &FetchOptions::default()).unwrap_err();

  assert!(matches!(error, IngestError::Checksum { .. }), "{error}");

  assert_eq!(
    fs::read_dir(dest.path())?.count(),
    0,
    "no file, no partial file, no saved hashes"
  );

  Ok(())
}

#[test]
fn a_wrong_size_is_refused() -> TestResult {
  let (address, _server) = serve(honest);
  let dest = tempfile::tempdir()?;

  // The host sends 20 bytes where 19 are published.
  let file = listed(&address, "file.csv", Some(19), None);
  let error = get(&[file], dest.path(), &FetchOptions::default()).unwrap_err();

  assert!(matches!(error, IngestError::Fetch { .. }), "{error}");
  assert_eq!(fs::read_dir(dest.path())?.count(), 0);

  // A file already in place at another size is refused too, and left alone.
  fs::write(dest.path().join("here.csv"), b"short")?;

  let file = listed(&address, "here.csv", Some(20), None);
  let error = get(&[file], dest.path(), &FetchOptions::default()).unwrap_err();

  assert!(matches!(error, IngestError::Unrecognised { .. }), "{error}");
  assert_eq!(fs::read(dest.path().join("here.csv"))?, b"short");

  Ok(())
}

#[test]
fn a_file_without_a_published_checksum_is_fetched_and_hashed() -> TestResult {
  let (address, _server) = serve(honest);
  let dest = tempfile::tempdir()?;

  // An empty checksum counts as none.
  let file = listed(&address, "file.csv", None, Some(String::new()));
  let got = get(&[file], dest.path(), &FetchOptions::default())?;

  assert_eq!(got[0].sha256, sha256(BODY));
  assert_eq!(got[0].bytes, 20);

  Ok(())
}

#[test]
fn a_file_in_place_is_checked_and_not_downloaded_again() -> TestResult {
  let (address, server) = serve(honest);
  let dest = tempfile::tempdir()?;
  fs::write(dest.path().join("file.csv"), BODY)?;

  let file = listed(&address, "file.csv", Some(20), Some(sha256(BODY)));
  let got = get(std::slice::from_ref(&file), dest.path(), &FetchOptions::default())?;

  assert_eq!(
    (got[0].bytes, got[0].resumed, got[0].sha256.as_str()),
    (20, false, sha256(BODY).as_str())
  );
  assert_eq!(server.seen().len(), 0, "the host was never asked");

  let wrong = RemoteFile {
    sha256: Some(sha256(b"other")),
    ..file
  };

  let error = get(&[wrong], dest.path(), &FetchOptions::default()).unwrap_err();
  assert!(matches!(error, IngestError::Checksum { .. }), "{error}");
  assert!(
    dest.path().join("file.csv").exists(),
    "a file the caller put there is not removed"
  );

  Ok(())
}

#[test]
fn several_files_come_back_in_the_order_given() -> TestResult {
  let (address, _server) = serve(|request, _| match request.path.as_str() {
    "/b.csv" => Reply::file(b"bb", request.range),
    _ => Reply::file(BODY, request.range),
  });

  let dest = tempfile::tempdir()?;

  let files = [
    listed(&address, "b.csv", Some(2), None),
    listed(&address, "sub/a.csv", Some(20), None),
  ];

  let got = get(&files, dest.path(), &FetchOptions { header: None, jobs: 2 })?;

  assert_eq!(got[0].path, dest.path().join("b.csv"));
  assert_eq!(got[1].path, dest.path().join("sub/a.csv"));
  assert_eq!((got[0].bytes, got[1].bytes), (2, 20));

  Ok(())
}

#[test]
fn one_failed_file_keeps_its_own_error_however_many_run_at_once() -> TestResult {
  let (address, _server) = serve(honest);
  let options = FetchOptions { header: None, jobs: 2 };

  let good = listed(&address, "good.csv", Some(20), Some(sha256(BODY)));
  let bad = listed(&address, "bad.csv", Some(20), Some(sha256(b"something else")));
  let worse = listed(&address, "worse.csv", Some(20), Some(sha256(b"another thing")));

  for streams in [1, 2] {
    let dest = tempfile::tempdir()?;
    let options = FetchOptions {
      jobs: streams,
      ..options.clone()
    };

    let error = get(&[good.clone(), bad.clone()], dest.path(), &options).unwrap_err();
    assert!(
      matches!(error, IngestError::Checksum { .. }),
      "{streams} at once: {error}"
    );

    let error = get(&[good.clone(), bad.clone(), worse.clone()], dest.path(), &options).unwrap_err();
    assert!(
      matches!(&error, IngestError::Files { total: 3, failures } if failures.len() == 2),
      "{streams} at once: {error}"
    );
  }

  Ok(())
}

#[test]
fn two_files_at_one_path_are_refused() -> TestResult {
  let (address, server) = serve(honest);
  let dest = tempfile::tempdir()?;
  let file = listed(&address, "file.csv", None, None);

  let error = get(&[file.clone(), file], dest.path(), &FetchOptions::default()).unwrap_err();

  assert!(matches!(error, IngestError::Unrecognised { .. }), "{error}");
  assert_eq!(server.seen().len(), 0, "the host was never asked");

  Ok(())
}

#[test]
fn a_fetch_that_is_already_cancelled_asks_for_nothing() -> TestResult {
  let (address, server) = serve(honest);
  let dest = tempfile::tempdir()?;

  let cancel = Cancel::new();
  cancel.cancel();

  let file = listed(&address, "file.csv", None, None);
  let error = fetch_files_with(&[file], dest.path(), &FetchOptions::default(), &cancel, &FAST).unwrap_err();

  assert!(error.is_cancelled());
  assert_eq!(server.seen().len(), 0, "the host was never asked");

  Ok(())
}

#[test]
fn a_sequential_fetch_starts_no_file_after_a_cancellation() -> TestResult {
  let cancel = Cancel::new();
  let flag = cancel.clone();

  // The host's first request fires the cancellation, as a Ctrl-C during the first download would.
  let (address, server) = serve(move |request, _| {
    flag.cancel();
    Reply::file(BODY, request.range)
  });

  let dest = tempfile::tempdir()?;
  fs::write(dest.path().join("kept.csv"), &BODY[..10])?;

  // Largest first: the download, then the file in place, then the smallest download.
  let files = [
    listed(&address, "small.csv", Some(5), None),
    listed(&address, "kept.csv", Some(10), None),
    listed(&address, "large.csv", Some(20), None),
  ];

  let error = fetch_files_with(&files, dest.path(), &FetchOptions::default(), &cancel, &FAST).unwrap_err();

  assert!(error.is_cancelled(), "{error}");

  let asked: Vec<String> = server.seen().into_iter().map(|seen| seen.path).collect();
  assert_eq!(asked, ["/large.csv"], "nothing after the first file was started");

  Ok(())
}

#[test]
fn a_cancelled_check_in_place_stops_before_reading_a_block() -> TestResult {
  let dest = tempfile::tempdir()?;
  let path = dest.path().join("file.csv");
  fs::write(&path, BODY)?;

  let file = RemoteFile {
    path: "file.csv".to_owned(),
    url: String::new(),
    bytes: Some(20),
    sha256: Some(sha256(BODY)),
  };

  let cancel = Cancel::new();
  assert!(
    in_place(&file, path.clone(), 20, &cancel).is_ok(),
    "the file checks out"
  );

  cancel.cancel();
  let error = in_place(&file, path, 20, &cancel).unwrap_err();

  assert!(error.is_cancelled(), "{error}");

  Ok(())
}

#[test]
fn the_header_is_sent_only_when_set() -> TestResult {
  let (address, server) = serve(honest);
  let dest = tempfile::tempdir()?;

  get(
    &[listed(&address, "plain.csv", None, None)],
    dest.path(),
    &FetchOptions::default(),
  )?;

  let options = FetchOptions {
    header: Some(("authorization".to_owned(), format!("Bearer {TOKEN}"))),
    jobs: 1,
  };

  get(&[listed(&address, "with.csv", None, None)], dest.path(), &options)?;

  assert_eq!(server.header("authorization"), [None, Some(format!("Bearer {TOKEN}"))]);

  Ok(())
}

#[test]
fn the_header_never_appears_in_a_log_line_or_an_error() -> TestResult {
  // The first request fails transiently, so the retry logs a warning; the second succeeds.
  let (address, _server) = serve(|request, nth| {
    if nth == 0 {
      Reply::status(503)
    } else {
      Reply::file(BODY, request.range)
    }
  });
  let dest = tempfile::tempdir()?;

  let options = FetchOptions {
    header: Some(("authorization".to_owned(), format!("Bearer {TOKEN}"))),
    jobs: 1,
  };

  let capture = Capture::default();
  let lines = Arc::clone(&capture.0);

  let files = [listed(&address, "file.csv", Some(20), None)];
  let got = tracing::subscriber::with_default(capture, || get(&files, dest.path(), &options))?;

  assert_eq!(got[0].bytes, 20);

  let logged = lines.lock().unwrap_or_else(PoisonError::into_inner).clone();

  assert!(
    logged.contains("transient failure; retrying"),
    "the retry was logged: {logged}"
  );
  assert!(!logged.contains(TOKEN), "{logged}");
  assert!(!format!("{options:?}").contains(TOKEN));

  // A refusal's error names the URL and the status, not the token.
  let (refusing, _server) = serve(|_, _| Reply::status(401));
  let missing = [listed(&refusing, "file.csv", None, None)];
  let elsewhere = tempfile::tempdir()?;
  let error = get(&missing, elsewhere.path(), &options).unwrap_err();

  assert!(!error.to_string().contains(TOKEN), "{error}");

  Ok(())
}

#[test]
fn an_obtained_file_carries_its_blake3_and_one_found_in_place_is_read_once_for_both_digests() -> TestResult {
  the_store::testing::reads::record()?;

  let (address, server) = serve(honest);
  let dest = tempfile::tempdir()?;
  let file = listed(&address, "file.csv", Some(20), Some(sha256(BODY)));

  // Downloaded: both digests were taken as the bytes streamed, and the file was not read back.
  let downloaded = get(std::slice::from_ref(&file), dest.path(), &FetchOptions::default())?;

  assert_eq!(downloaded[0].blake3, the_store::Key::from(blake3::hash(BODY)));
  assert_eq!(
    the_store::testing::reads::under(dest.path()),
    Vec::<std::path::PathBuf>::new()
  );

  // Found in place: one read gives the SHA-256 it is checked by and the BLAKE3 a store keys it by.
  let in_place = get(&[file], dest.path(), &FetchOptions::default())?;

  assert_eq!(in_place[0].blake3, downloaded[0].blake3);
  assert_eq!(in_place[0].sha256, downloaded[0].sha256);
  assert_eq!(
    the_store::testing::reads::under(dest.path()),
    [dest.path().join("file.csv")]
  );
  assert_eq!(server.seen().len(), 1, "the second call asked the host for nothing");

  Ok(())
}

/// A subscriber that keeps every event and span of its thread as text.
#[derive(Default)]
struct Capture(Arc<Mutex<String>>);

/// Writes each field it visits as `name=value `.
struct Text<'a>(&'a mut String);

impl Visit for Text<'_> {
  fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
    let _ = write!(self.0, "{}={value:?} ", field.name());
  }
}

impl Subscriber for Capture {
  fn enabled(&self, _: &Metadata<'_>) -> bool {
    true
  }

  fn new_span(&self, attributes: &Attributes<'_>) -> Id {
    let mut line = String::new();
    attributes.record(&mut Text(&mut line));
    self.0.lock().unwrap_or_else(PoisonError::into_inner).push_str(&line);

    Id::from_u64(1)
  }

  fn record(&self, _: &Id, _: &Record<'_>) {}

  fn record_follows_from(&self, _: &Id, _: &Id) {}

  fn event(&self, event: &Event<'_>) {
    let mut line = String::new();
    event.record(&mut Text(&mut line));
    line.push('\n');
    self.0.lock().unwrap_or_else(PoisonError::into_inner).push_str(&line);
  }

  fn enter(&self, _: &Id) {}

  fn exit(&self, _: &Id) {}
}

#[test]
fn a_file_another_fetch_is_downloading_is_waited_for_and_its_partial_file_left_alone_meanwhile() -> TestResult {
  let (address, server) = serve(honest);
  let dest = tempfile::tempdir()?;
  leave_partial(dest.path(), "file.csv", 8)?;

  // Another fetch of this folder holds the file's lock.
  let held = match PartLock::try_take(&dest.path().join("file.csv"))? {
    Taken::Locked(lock) => lock,
    other => return Err(format!("the filesystem under the temporary folder has locks, yet: {other:?}").into()),
  };

  let file = listed(&address, "file.csv", Some(20), Some(sha256(BODY)));

  let waiting = std::thread::spawn({
    let (file, dest) = (file.clone(), dest.path().to_path_buf());

    move || get(&[file], &dest, &FetchOptions::default())
  });

  // Nothing happens while the lock is held: an absence, so it is watched for a while.
  std::thread::sleep(Duration::from_millis(300));

  assert!(!waiting.is_finished(), "the second fetch waits");
  assert!(server.seen().is_empty(), "nothing was asked of the host");
  assert_eq!(fs::read(partial_path(&dest.path().join("file.csv")))?, &BODY[..8]);

  // Once the other fetch lets go, this one completes the file from where it was left.
  drop(held);

  let got = waiting.join().map_err(|_| "the fetch panicked")??;
  assert_eq!(fs::read(&got[0].path)?, BODY);
  assert_eq!(server.seen()[0].range, Some(8));

  Ok(())
}

#[test]
fn a_finished_fetch_leaves_no_lock_file_behind() -> TestResult {
  let (address, _server) = serve(honest);
  let dest = tempfile::tempdir()?;

  let file = listed(&address, "file.csv", Some(20), Some(sha256(BODY)));
  get(&[file], dest.path(), &FetchOptions::default())?;

  let names: Vec<_> = fs::read_dir(dest.path())?
    .map(|entry| entry.map(|entry| entry.file_name()))
    .collect::<Result<_, _>>()?;
  assert_eq!(names, ["file.csv"]);

  Ok(())
}
