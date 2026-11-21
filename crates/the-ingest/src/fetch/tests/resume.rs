//! Resuming: a `.part` file is continued by range, restarted when the host will not resume it, and every byte is
//! credited to the progress bar once.

use std::fs;
use std::io::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use the_adapter::{IngestError, RemoteFile};
use the_store::{Cancel, Key};

use super::{BODY, Bench, FAST, Reply, TestResult, honest, published, serve, stream};
use crate::fetch::Fetched;
use crate::fetch::hashes::Hashes;
use crate::fetch::partial::partial_path;
use crate::fetch::retry::Retry;
use crate::fetch::state::{save, state_path};
use crate::testing::{Seen, sha256};

#[test]
fn a_body_cut_short_is_resumed_from_the_byte_it_stopped_at() -> TestResult {
  let (address, server) = serve(|request, _| match request.range {
    None => Reply::cut(&BODY[..8]),
    Some(_) => Reply::file(BODY, request.range),
  });

  let bench = Bench::new()?;

  let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
  assert_eq!((fetched.outcome, fetched.bytes), (Fetched::Downloaded, 20));
  assert_eq!(bench.read()?, BODY);

  let ranges: Vec<_> = server.seen().into_iter().map(|s| s.range).collect();
  assert_eq!(ranges, [None, Some(8)]);

  let target = bench.root().join("file.csv");

  assert_eq!(
    bench.store.cached_fingerprint(&target)?,
    Some(Key::from(blake3::hash(BODY))),
    "the fingerprint covers both attempts' bytes"
  );

  assert!(!bench.partial_left());

  Ok(())
}

#[test]
fn a_connection_that_breaks_off_inside_a_declared_body_is_resumed_after_the_bytes_that_arrived() -> TestResult {
  let (address, server) = serve(|request, _| match request.range {
    // The reply promises all 20 bytes but the connection closes after 8.
    None => Reply {
      headers: vec![("content-length", BODY.len().to_string())],
      ..Reply::cut(&BODY[..8])
    },
    Some(_) => Reply::file(BODY, request.range),
  });

  let bench = Bench::new()?;

  let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
  assert_eq!(fetched.outcome, Fetched::Downloaded);
  assert_eq!(bench.read()?, BODY);

  let ranges: Vec<_> = server.seen().into_iter().map(|s| s.range).collect();
  assert_eq!(ranges, [None, Some(8)]);

  Ok(())
}

#[test]
fn a_partial_file_from_an_earlier_run_is_resumed_and_reported_so() -> TestResult {
  let (address, server) = serve(|request, _| match request.range {
    Some(5) => Reply::file(BODY, request.range),
    _ => Reply::status(500),
  });

  let bench = Bench::new()?;
  fs::write(partial_path(&bench.root().join("file.csv")), &BODY[..5])?;

  let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
  assert_eq!(fetched.outcome, Fetched::Resumed);
  assert_eq!(bench.read()?, BODY);
  assert_eq!(server.seen().len(), 1);

  Ok(())
}

#[test]
fn a_host_that_ignores_the_range_sends_the_file_again_and_it_counts_as_downloaded() -> TestResult {
  let (address, server) = serve(|_, _| Reply::ok(BODY));
  let bench = Bench::new()?;
  fs::write(partial_path(&bench.root().join("file.csv")), &BODY[..5])?;

  let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
  assert_eq!(fetched.outcome, Fetched::Downloaded);

  assert_eq!(
    bench.read()?,
    BODY,
    "the partial bytes are not kept in front of the whole file"
  );

  assert_eq!(server.seen()[0].range, Some(5));

  Ok(())
}

#[test]
fn a_range_answered_from_another_offset_restarts_the_download() -> TestResult {
  let (address, server) = serve(|request, _| match request.range {
    // The host claims to answer from byte 0 although byte 5 was asked for.
    Some(_) => Reply::part(BODY, 0, 0),
    None => Reply::ok(BODY),
  });

  let bench = Bench::new()?;
  fs::write(partial_path(&bench.root().join("file.csv")), &BODY[..5])?;

  let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
  assert_eq!(fetched.outcome, Fetched::Downloaded);
  assert_eq!(bench.read()?, BODY);

  let ranges: Vec<_> = server.seen().into_iter().map(|s| s.range).collect();
  assert_eq!(ranges, [Some(5), None]);

  Ok(())
}

#[test]
fn a_whole_partial_with_no_published_size_is_fetched_again_after_an_unsatisfiable_range() -> TestResult {
  let (address, server) = serve(|request, _| match request.range {
    Some(_) => Reply::status(416),
    None => Reply::ok(BODY),
  });

  let bench = Bench::new()?;
  fs::write(partial_path(&bench.root().join("file.csv")), BODY)?;

  let fetched = bench.fetch_file(&published(&address, false), &FAST)?;
  assert_eq!((fetched.outcome, fetched.bytes), (Fetched::Downloaded, 20));
  assert_eq!(bench.read()?, BODY);

  let ranges: Vec<_> = server.seen().into_iter().map(|s| s.range).collect();
  assert_eq!(ranges, [Some(20), None]);

  Ok(())
}

#[test]
fn a_whole_partial_at_the_published_size_is_checked_and_renamed_without_asking_the_host() -> TestResult {
  let (address, server) = serve(|_, _| Reply::status(500));
  let bench = Bench::new()?;
  fs::write(partial_path(&bench.root().join("file.csv")), BODY)?;

  let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
  assert_eq!(fetched.outcome, Fetched::Resumed);
  assert_eq!(bench.read()?, BODY);
  assert_eq!(server.seen(), []);

  Ok(())
}

#[test]
fn a_partial_longer_than_the_published_file_is_dropped_and_the_file_downloaded_whole() -> TestResult {
  let (address, server) = serve(|_, _| Reply::ok(BODY));
  let bench = Bench::new()?;
  fs::write(partial_path(&bench.root().join("file.csv")), [b'x'; 64])?;

  let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
  assert_eq!(fetched.outcome, Fetched::Downloaded);
  assert_eq!(bench.read()?, BODY);
  assert_eq!(
    server.seen()[0].range,
    None,
    "nothing of the dropped partial is resumed"
  );

  Ok(())
}

#[test]
fn a_cancellation_between_chunks_keeps_what_arrived_and_the_next_fetch_resumes_after_it() -> TestResult {
  let bench = Bench::new()?;
  let cancel = Cancel::new();
  let flag = cancel.clone();

  let (address, _) = serve(move |_, _| {
    let flag = flag.clone();

    // Runs once the first eight bytes are sent, so the wait starts from that event and not from the start of the
    // test: the fetch is given a moment to read them, then it is cancelled.
    let then_cancel = move || {
      std::thread::sleep(Duration::from_millis(200));
      flag.cancel();
    };

    Reply {
      // Eight bytes at once, four more once the fetch is cancelled, the rest only long after.
      rest: vec![
        (Box::new(then_cancel), BODY[8..12].to_vec()),
        (
          Box::new(|| std::thread::sleep(Duration::from_secs(3))),
          BODY[12..].to_vec(),
        ),
      ],
      ..Reply::ok(&BODY[..8])
    }
  });

  let started = Instant::now();

  let error = bench
    .fetch_file_until(&published(&address, true), &FAST, &cancel)
    .unwrap_err();

  assert!(error.is_cancelled(), "{error}");

  assert!(
    started.elapsed() < Duration::from_secs(3),
    "the fetch stopped at the next chunk, not at the end of the body: {:?}",
    started.elapsed()
  );

  let kept = fs::read(partial_path(&bench.root().join("file.csv")))?;
  assert!((8..20).contains(&kept.len()) && BODY.starts_with(&kept), "{kept:?}");
  assert!(bench.read().is_err(), "nothing is renamed into place");

  let (address, server) = serve(|request, _| match request.range {
    Some(_) => Reply::file(BODY, request.range),
    None => Reply::status(500),
  });

  let fetched = bench.fetch_file(&published(&address, true), &FAST)?;
  assert_eq!(fetched.outcome, Fetched::Resumed);
  assert_eq!(bench.read()?, BODY);
  assert_eq!(server.seen()[0].range, Some(kept.len() as u64));

  Ok(())
}

#[test]
fn a_restart_takes_the_dropped_bytes_back_off_the_progress_bar() -> TestResult {
  // The host ignores the range: the five partial bytes found on disk are dropped and streamed again.
  let (address, _) = serve(|_, _| Reply::ok(BODY));
  let bench = Bench::new()?;
  fs::write(partial_path(&bench.root().join("file.csv")), &BODY[..5])?;

  bench.fetch_file(&published(&address, true), &FAST)?;
  assert_eq!(bench.credited(), 20, "each byte of the file counts once");

  // A file already present counts at its size.
  bench.fetch_file(&published(&address, true), &FAST)?;
  assert_eq!(bench.credited(), 40);

  Ok(())
}

#[test]
fn a_resumed_file_counts_its_kept_and_its_new_bytes_once_each() -> TestResult {
  let (address, _) = serve(|request, _| match request.range {
    Some(5) => Reply::file(BODY, request.range),
    _ => Reply::status(500),
  });

  let bench = Bench::new()?;
  fs::write(partial_path(&bench.root().join("file.csv")), &BODY[..5])?;

  assert_eq!(
    bench.fetch_file(&published(&address, true), &FAST)?.outcome,
    Fetched::Resumed
  );

  assert_eq!(bench.credited(), 20);

  Ok(())
}

#[test]
fn a_host_that_goes_silent_inside_a_body_is_given_up_on_and_the_download_resumed() -> TestResult {
  let released = Arc::new(AtomicBool::new(false));

  let (address, server) = {
    let released = Arc::clone(&released);

    serve(move |request, _| match request.range {
      // Eight bytes, then silence on an open connection for far longer than the test may take.
      None => {
        let released = Arc::clone(&released);

        let silence = move || {
          let deadline = Instant::now() + Duration::from_secs(60);

          while !released.load(Ordering::SeqCst) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
          }
        };

        Reply {
          rest: vec![(Box::new(silence), BODY[8..].to_vec())],
          ..Reply::ok(&BODY[..8])
        }
      }
      Some(_) => Reply::file(BODY, request.range),
    })
  };

  let bench = Bench::new()?;

  // A short patience with silence; attempts to spare, should a loaded machine make an honest reply look silent too.
  let impatient = Retry {
    stall: Duration::from_millis(300),
    attempts: 8,
    ..FAST
  };

  let started = Instant::now();
  let fetched = bench.fetch_file(&published(&address, true), &impatient);
  let elapsed = started.elapsed();
  released.store(true, Ordering::SeqCst);

  assert_eq!(fetched?.outcome, Fetched::Downloaded);
  assert_eq!(bench.read()?, BODY);

  assert!(
    elapsed < Duration::from_secs(30),
    "the silent connection was not waited out: {elapsed:?}"
  );

  let ranges: Vec<_> = server.seen().into_iter().map(|s| s.range).collect();

  assert_eq!(ranges[0], None);

  assert!(
    ranges.len() >= 2 && ranges[1..].iter().all(|range| *range == Some(8)),
    "{ranges:?}"
  );

  Ok(())
}

/// A host that sends at most `step` bytes of `BODY` per connection, from the byte asked for if `resumes`, else always
/// from the first, and then breaks off.
fn dripping(step: usize, resumes: bool) -> impl Fn(&Seen, usize) -> Reply + Send + Sync + 'static {
  move |request, _| {
    let start = match request.range {
      Some(start) if resumes => usize::try_from(start).unwrap_or_default(),
      _ => 0,
    };

    let end = BODY.len().min(start + step);

    Reply {
      status: if start > 0 { 206 } else { 200 },
      // The whole rest is promised; the connection closes after `step` bytes of it.
      headers: vec![
        ("content-length", (BODY.len() - start).to_string()),
        (
          "content-range",
          format!("bytes {start}-{}/{}", BODY.len() - 1, BODY.len()),
        ),
      ],
      ..Reply::cut(&BODY[start..end])
    }
  }
}

#[test]
fn a_download_that_gets_further_with_every_attempt_is_not_given_up_on() -> TestResult {
  let (address, server) = serve(dripping(4, true));
  let bench = Bench::new()?;

  // Two attempts in a row may fail; an attempt that adds a byte is not counted among them.
  let patient = Retry {
    attempts: 2,
    progress: 1,
    ..FAST
  };

  let fetched = bench.fetch_file(&published(&address, true), &patient)?;
  assert_eq!((fetched.outcome, fetched.bytes), (Fetched::Downloaded, 20));
  assert_eq!(bench.read()?, BODY);

  let ranges: Vec<_> = server.seen().into_iter().map(|s| s.range).collect();

  assert_eq!(
    ranges,
    [None, Some(4), Some(8), Some(12), Some(16)],
    "five attempts, each four bytes further"
  );

  Ok(())
}

#[test]
fn a_host_that_never_gets_a_file_further_is_given_up_on_after_the_attempts_in_a_row() -> TestResult {
  // It sends the first eight bytes whatever is asked for, so every attempt after the first ends where the first did.
  let (address, server) = serve(dripping(8, false));
  let bench = Bench::new()?;

  let patient = Retry {
    attempts: 2,
    progress: 1,
    ..FAST
  };

  let error = bench.fetch_file(&published(&address, true), &patient).unwrap_err();

  assert!(matches!(&error, IngestError::Fetch { .. }), "{error}");

  assert_eq!(
    server.seen().len(),
    3,
    "the attempt that got to byte 8, then two that got no further"
  );

  assert_eq!(
    fs::read(partial_path(&bench.root().join("file.csv")))?,
    &BODY[..8],
    "what arrived is kept"
  );

  // An attempt that adds less than the policy asks for is no progress either: the count is not started over.
  let (address, server) = serve(dripping(4, true));
  let bench = Bench::new()?;

  let demanding = Retry {
    attempts: 2,
    progress: 5,
    ..FAST
  };

  assert!(bench.fetch_file(&published(&address, true), &demanding).is_err());
  assert_eq!(server.seen().len(), 2);

  Ok(())
}

#[test]
fn a_file_is_asked_for_as_it_is_stored_so_a_resume_counts_the_bytes_on_disk() -> TestResult {
  let (address, server) = serve(honest);

  // One download from the first byte, one resumed.
  let fresh = Bench::new()?;
  fresh.fetch_file(&published(&address, true), &FAST)?;

  let resumed = Bench::new()?;
  fs::write(partial_path(&resumed.root().join("file.csv")), &BODY[..5])?;
  resumed.fetch_file(&published(&address, true), &FAST)?;

  let asked: Vec<_> = server.seen().into_iter().map(|s| (s.range, s.encoding)).collect();

  assert_eq!(
    asked,
    [
      (None, Some("identity".to_owned())),
      (Some(5), Some("identity".to_owned()))
    ],
    "a coded body would be counted in other bytes than the file's"
  );

  Ok(())
}

#[test]
fn a_resumed_file_that_fails_its_checksum_is_downloaded_once_more_from_its_start() -> TestResult {
  // The partial file is the start of an older version of the published file.
  let (address, server) = serve(honest);
  let bench = Bench::new()?;
  fs::write(partial_path(&bench.root().join("file.csv")), b"OLDER")?;

  let fetched = bench.fetch_file(&published(&address, true), &FAST)?;

  assert_eq!(fetched.outcome, Fetched::Downloaded, "its kept bytes were dropped");
  assert_eq!(bench.read()?, BODY);

  let ranges: Vec<_> = server.seen().into_iter().map(|s| s.range).collect();
  assert_eq!(ranges, [Some(5), None]);
  assert_eq!(bench.credited(), 20, "each byte of the file counts once");
  assert_eq!(bench.transferred(), 35, "15 bytes after the stale 5, then all 20");

  // A file that still fails after that is refused: once more, not for ever.
  let (address, server) = serve(honest);
  let bench = Bench::new()?;
  fs::write(partial_path(&bench.root().join("file.csv")), &BODY[..5])?;

  let wrong = RemoteFile {
    sha256: Some(sha256(b"other")),
    ..published(&address, true)
  };

  let error = bench.fetch_file(&wrong, &FAST).unwrap_err();
  assert!(matches!(error, IngestError::Checksum { .. }), "{error}");
  assert_eq!(server.seen().len(), 2);
  assert!(!bench.partial_left() && bench.read().is_err());

  Ok(())
}

#[test]
fn a_download_started_over_after_a_stale_partial_file_measures_its_progress_afresh() -> TestResult {
  // The partial file holds twelve bytes of an older version. The host completes it honestly, the whole fails its
  // checksum and is dropped, and from then on the host sends four bytes per connection.
  let drip = dripping(4, true);

  let (address, server) = serve(move |request, nth| match (nth, request.range) {
    (0, Some(_)) => Reply::file(BODY, request.range),
    _ => drip(request, nth),
  });

  let bench = Bench::new()?;
  fs::write(partial_path(&bench.root().join("file.csv")), b"OLDER BYTES.")?;

  // Two attempts in a row may fail. Measured against the twenty bytes the stale file once reached, no attempt of
  // the second download would count as progress, and it would be given up on after eight bytes.
  let patient = Retry {
    attempts: 2,
    progress: 1,
    ..FAST
  };

  let fetched = bench.fetch_file(&published(&address, true), &patient)?;

  assert_eq!((fetched.outcome, fetched.bytes), (Fetched::Downloaded, 20));
  assert_eq!(bench.read()?, BODY);

  let ranges: Vec<_> = server.seen().into_iter().map(|s| s.range).collect();

  assert_eq!(
    ranges,
    [Some(12), None, Some(4), Some(8), Some(12), Some(16)],
    "the stale file completed, then five attempts, each four bytes further"
  );

  Ok(())
}

#[test]
fn an_interrupted_download_saves_its_hashes_and_the_next_fetch_resumes_from_them() -> TestResult {
  // Two and a half blocks; the first attempt gets a little past two.
  let mib = 1_usize << 20;

  let body: Arc<Vec<u8>> = Arc::new(stream(2 * mib + mib / 2));

  let arrived = 2 * mib + 1000;

  let (address, server) = {
    let body = Arc::clone(&body);

    serve(move |request, _| match request.range {
      None => Reply {
        headers: vec![("content-length", body.len().to_string())],
        ..Reply::cut(&body[..arrived])
      },
      Some(_) => Reply::file(&body, request.range),
    })
  };

  let file = RemoteFile {
    path: "file.csv".to_owned(),
    url: format!("{address}/file.csv"),
    bytes: Some(body.len() as u64),
    sha256: Some(sha256(&body)),
  };

  let bench = Bench::new()?;

  // One attempt only, whatever it adds: the fetch fails as an interrupted one does, and leaves what arrived.
  let once = Retry {
    attempts: 1,
    progress: u64::MAX,
    ..FAST
  };

  assert!(bench.fetch_file(&file, &once).is_err());

  let partial = partial_path(&bench.root().join("file.csv"));
  let state = state_path(&partial);

  assert_eq!(fs::metadata(&partial)?.len(), arrived as u64);

  let saved: serde_json::Value = serde_json::from_slice(&fs::read(&state)?)?;

  assert_eq!(
    saved["hashes"]["bytes"],
    2 * mib,
    "the hashes of the two whole blocks a byte followed"
  );

  let fetched = bench.fetch_file(&file, &FAST)?;

  assert_eq!((fetched.outcome, fetched.bytes), (Fetched::Resumed, body.len() as u64));
  assert_eq!(fs::read(bench.root().join("file.csv"))?, *body);
  assert_eq!(server.seen().last().and_then(|s| s.range), Some(arrived as u64));
  assert_eq!(bench.transferred(), body.len() as u64, "no byte was received twice");

  assert_eq!(
    bench.store.cached_fingerprint(bench.root().join("file.csv"))?,
    Some(Key::from(blake3::hash(&body))),
    "the fingerprint covers the bytes of both fetches"
  );

  assert!(
    !partial.exists() && !state.exists(),
    "nothing of the download is left beside the file"
  );

  Ok(())
}

#[test]
fn bytes_changed_on_disk_between_two_fetches_are_never_vouched_for_by_the_saved_hashes() -> TestResult {
  // Two and a half blocks; the first fetch stops a little past two and saves the hashes of both.
  let mib = 1_usize << 20;

  let body: Arc<Vec<u8>> = Arc::new(stream(2 * mib + mib / 2));

  let arrived = 2 * mib + 1000;

  let (address, _server) = {
    let body = Arc::clone(&body);

    serve(move |request, _| match request.range {
      None => Reply {
        headers: vec![("content-length", body.len().to_string())],
        ..Reply::cut(&body[..arrived])
      },
      Some(_) => Reply::file(&body, request.range),
    })
  };

  let file = RemoteFile {
    path: "file.csv".to_owned(),
    url: format!("{address}/file.csv"),
    bytes: Some(body.len() as u64),
    sha256: Some(sha256(&body)),
  };

  let bench = Bench::new()?;

  let once = Retry {
    attempts: 1,
    progress: u64::MAX,
    ..FAST
  };

  assert!(bench.fetch_file(&file, &once).is_err());

  let partial = partial_path(&bench.root().join("file.csv"));
  assert!(state_path(&partial).exists());

  // The first mebibyte, behind the saved hashes, is zeroed on disk. Dated far in the past, so no clock is too coarse
  // to tell the write from the one the hashes were saved after.
  let mut changed = fs::read(&partial)?;
  changed[..mib].fill(0);
  fs::write(&partial, &changed)?;

  fs::File::options()
    .write(true)
    .open(&partial)?
    .set_modified(std::time::UNIX_EPOCH + Duration::from_secs(1))?;

  // Read in full, the partial file fails the checksum, and the file comes again from its start.
  let fetched = bench.fetch_file(&file, &FAST)?;
  let target = bench.root().join("file.csv");

  assert_eq!(fetched.outcome, Fetched::Downloaded);
  assert_eq!(fs::read(&target)?, *body);

  assert_eq!(
    bench.store.cached_fingerprint(&target)?,
    Some(Key::from(blake3::hash(&body))),
    "the fingerprint recorded is that of the bytes on disk"
  );

  Ok(())
}

/// A partial file as a download killed outright leaves it: `body[..checkpoint]` saved at a checkpoint (flushed, its
/// hashes and stamp saved), then `more` bytes written after it with no save.
fn killed_after_a_checkpoint(bench: &Bench, body: &[u8], checkpoint: usize, more: usize) -> TestResult {
  let partial = partial_path(&bench.root().join("file.csv"));
  fs::write(&partial, &body[..checkpoint])?;

  let mut hashes = Hashes::new();
  hashes.update(&body[..checkpoint]);
  save(&partial, &hashes, &fs::metadata(&partial)?)?;

  fs::OpenOptions::new()
    .append(true)
    .open(&partial)?
    .write_all(&body[checkpoint..checkpoint + more])?;

  Ok(())
}

/// A body, the length of its checkpoint, and the address of the host that serves it with the host itself.
type Killed = (Arc<Vec<u8>>, usize, String, crate::testing::Server);

// The partial file is written by hand, so its checkpoint can be any whole number of blocks: four is past several
// blocks and costs little memory.
/// A download the size of one checkpoint and a few blocks more, its checkpoint, and a host that serves it honestly.
fn killed_download() -> Killed {
  let checkpoint = 4 << 20;
  let body = Arc::new(stream(checkpoint + (3 << 20)));

  let (address, server) = {
    let body = Arc::clone(&body);

    serve(move |request, _| Reply::file(&body, request.range))
  };

  (body, checkpoint, address, server)
}

#[test]
fn a_killed_download_resumes_from_its_last_checkpoint() -> TestResult {
  let (body, checkpoint, address, server) = killed_download();
  let bench = Bench::new()?;
  killed_after_a_checkpoint(&bench, &body, checkpoint, 2 << 20)?;

  let file = RemoteFile {
    path: "file.csv".to_owned(),
    url: format!("{address}/file.csv"),
    bytes: Some(body.len() as u64),
    sha256: Some(sha256(&body)),
  };

  let fetched = bench.fetch_file(&file, &FAST)?;

  assert_eq!(fetched.outcome, Fetched::Resumed);
  assert_eq!(
    server.seen().into_iter().map(|seen| seen.range).collect::<Vec<_>>(),
    [Some(checkpoint as u64)]
  );
  assert_eq!(
    bench.transferred(),
    (body.len() - checkpoint) as u64,
    "what was asked for after the kill is the total less the checkpoint"
  );
  assert_eq!(bench.read()?, *body);

  Ok(())
}

#[test]
fn a_prefix_changed_after_the_kill_is_refused_not_trusted() -> TestResult {
  let (body, checkpoint, address, server) = killed_download();
  let bench = Bench::new()?;
  killed_after_a_checkpoint(&bench, &body, checkpoint, 2 << 20)?;

  // A byte inside the checkpointed prefix changes on disk, in place.
  let partial = partial_path(&bench.root().join("file.csv"));
  let mut changed = fs::OpenOptions::new().write(true).open(&partial)?;
  std::io::Seek::seek(&mut changed, std::io::SeekFrom::Start(1000))?;
  changed.write_all(&[body[1000].wrapping_add(1)])?;
  drop(changed);

  let file = RemoteFile {
    path: "file.csv".to_owned(),
    url: format!("{address}/file.csv"),
    bytes: Some(body.len() as u64),
    sha256: Some(sha256(&body)),
  };

  let fetched = bench.fetch_file(&file, &FAST)?;

  // The prefix was hashed from the disk, so the resumed file failed its check and came again from its start.
  assert_eq!(fetched.outcome, Fetched::Downloaded);
  assert_eq!(
    server.seen().into_iter().map(|seen| seen.range).collect::<Vec<_>>(),
    [Some(checkpoint as u64), None]
  );
  assert_eq!(bench.read()?, *body);

  Ok(())
}
