//! The lock beside a partial download: a download dropped in the middle of its body keeps it until its last write,
//! and a second fetch of the file waits for it, then goes on from what the first left.

use std::sync::Arc;
use std::time::Duration;

use the_adapter::RemoteFile;
use the_store::Cancel;

use super::{FAST, Reply, TestResult, serve, stream};
use crate::fetch::files::fetch_files_with;
use crate::fetch::gauge::{self, Kind};
use crate::fetch::partial::partial_path;
use crate::fetch::{FetchOptions, fetch_files_async};
use crate::testing::{Wait, sha256};

/// The body of the file the two fetches share: four blocks.
const BODY_BYTES: usize = 4 << 20;

/// The pieces the first fetch is sent its body in, a few milliseconds apart, so the server notices a dropped
/// connection at once.
const PIECE: usize = 64 << 10;

#[test]
fn a_dropped_download_keeps_its_lock_until_its_last_write() -> TestResult {
  let body = Arc::new(stream(BODY_BYTES));
  let first = Cancel::new();

  // The first request is answered piece by piece, and the first fetch is dropped once two blocks went out; every
  // later request (the second fetch's) is answered honestly.
  let (address, server) = {
    let (body, flag) = (Arc::clone(&body), first.clone());

    serve(move |request, nth| {
      if nth > 0 {
        return Reply::file(&body, request.range);
      }

      let rest = body[PIECE..]
        .chunks(PIECE)
        .enumerate()
        .map(|(index, piece)| {
          let flag = flag.clone();

          let wait: Wait = Box::new(move || {
            if (index + 2) * PIECE == 2 << 20 {
              flag.cancel();
            }

            std::thread::sleep(Duration::from_millis(5));
          });

          (wait, piece.to_vec())
        })
        .collect();

      Reply {
        rest,
        ..Reply::ok(&body[..PIECE])
      }
    })
  };

  let dest = tempfile::tempdir()?;
  let partial = partial_path(&dest.path().join("file.bin"));

  // Slow writes, so the first download's writer still holds the lock when the second fetch starts.
  gauge::slow_writes(&partial, Duration::from_millis(40));

  let file = RemoteFile {
    path: "file.bin".to_owned(),
    url: format!("{address}/file.bin"),
    bytes: Some(BODY_BYTES as u64),
    sha256: Some(sha256(&body)),
  };

  // The async form returns at once on the cancel, and its future is dropped; its writer goes on alone.
  let work = fetch_files_async(
    vec![file.clone()],
    dest.path().to_path_buf(),
    FetchOptions::default(),
    first.clone(),
    |_, _| {},
  );

  let dropped = the_io::block_on(work, &first);
  assert!(dropped.is_err(), "the first fetch was cancelled: {dropped:?}");

  let got = fetch_files_with(&[file], dest.path(), &FetchOptions::default(), &Cancel::new(), &FAST)?;

  assert_eq!(std::fs::read(&got[0].path)?, *body);
  assert!(got[0].resumed, "the second fetch went on from the first one's bytes");

  assert_eq!(server.counts().most_in_flight_per_path.get("/file.bin"), Some(&1));
  assert_eq!(
    gauge::most(&partial, Kind::Writers),
    1,
    "one writer of the partial file at a time"
  );

  let inodes = gauge::inodes(&partial);
  assert!(
    inodes.len() >= 2 && inodes.iter().all(|inode| *inode == inodes[0]),
    "{inodes:?}"
  );

  Ok(())
}
