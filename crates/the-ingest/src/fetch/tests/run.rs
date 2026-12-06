//! A whole fetch: listed, downloaded and checked end to end, failures named, the order and number of downloads at
//! once, the threads a blocking fetch refuses, and the futures of the async forms.

use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use the_adapter::{IngestError, Remote, RemoteFile};
use the_store::{Cancel, Store};

use super::{BODY, Bench, FAST, Reply, TestResult, Toy, honest, in_child, published, serve, serve_at, stream};
use crate::fetch::files::fetch_files_with;
use crate::fetch::partial::partial_path;
use crate::fetch::run::fetch_with;
use crate::fetch::{FetchOptions, FetchSummary, Fetched, MAX_DOWNLOADS, fetch_async, fetch_files_async};
use crate::jobs::Options;
use crate::testing::{Seen, sha256};

#[test]
fn an_osf_project_is_listed_downloaded_and_checked_end_to_end() -> TestResult {
  let (address, _) = serve_at(|base| {
    move |request: &Seen, _| match request.path.as_str() {
      "/nodes/p/files/osfstorage/" => Reply::ok(
        serde_json::json!({ "data": [{
          "attributes": {
            "kind": "file", "materialized_path": "/sub/file.csv", "size": BODY.len(),
            "extra": { "hashes": { "sha256": sha256(BODY) } },
          },
          "links": { "download": format!("{base}/blob") },
        }]})
        .to_string(),
      ),
      "/blob" => Reply::ok(BODY),
      _ => Reply::status(404),
    }
  });

  let bench = Bench::new()?;

  let toy = Toy {
    remote: Some(Remote::Osf { project: "p" }),
  };

  let summary = fetch_with(&bench.store, &toy, &bench.root(), &Options::default(), &FAST, &address)?;
  assert_eq!(summary.files.len(), 1);

  assert_eq!(
    (
      summary.files[0].path.as_str(),
      summary.files[0].outcome,
      summary.downloaded
    ),
    ("sub/file.csv", Fetched::Downloaded, 20)
  );

  assert_eq!(fs::read(bench.root().join("sub/file.csv"))?, BODY);

  Ok(())
}

#[test]
fn a_failed_file_is_named_and_the_others_are_kept() -> TestResult {
  let (address, _) = serve(|request, _| match request.path.as_str() {
    "/file.csv" => Reply::ok(BODY),
    _ => Reply::status(404),
  });

  let bench = Bench::new()?;

  let missing = RemoteFile {
    path: "gone.csv".to_owned(),
    url: format!("{address}/gone.csv"),
    bytes: None,
    sha256: None,
  };

  let toy = Toy {
    remote: Some(Remote::Files(vec![published(&address, true), missing])),
  };

  let error = fetch_with(&bench.store, &toy, &bench.root(), &Options::default(), &FAST, "unused").unwrap_err();

  match error {
    IngestError::Files { total, failures } => {
      assert_eq!(total, 2);
      assert_eq!(failures.len(), 1);
      assert_eq!(failures[0].0, "gone.csv");
    }
    other => panic!("expected the failed file named, got {other}"),
  }

  assert_eq!(bench.read()?, BODY);

  Ok(())
}

#[test]
fn two_files_placed_at_one_path_are_refused_before_any_download() -> TestResult {
  let (address, server) = serve(|_, _| Reply::ok(BODY));
  let bench = Bench::new()?;

  let twice = vec![
    published(&address, true),
    RemoteFile {
      url: format!("{address}/elsewhere.csv"),
      ..published(&address, true)
    },
  ];

  let toy = Toy {
    remote: Some(Remote::Files(twice)),
  };

  let error = fetch_with(&bench.store, &toy, &bench.root(), &Options::default(), &FAST, "unused").unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { path, reason } if path.ends_with("file.csv") && reason.contains("elsewhere.csv")),
    "{error}"
  );

  assert_eq!(server.seen(), []);

  Ok(())
}

#[test]
fn a_fetch_cancelled_before_it_starts_asks_the_host_nothing() -> TestResult {
  let (address, server) = serve(|_, _| Reply::ok(r#"{"data": []}"#));
  let bench = Bench::new()?;
  let options = Options::default();
  options.cancel.cancel();

  for remote in [
    Remote::Osf { project: "p" },
    Remote::Files(vec![published(&address, true)]),
  ] {
    let toy = Toy { remote: Some(remote) };
    let error = fetch_with(&bench.store, &toy, &bench.root(), &options, &FAST, &address).unwrap_err();

    assert!(error.is_cancelled(), "{error}");
  }

  assert_eq!(server.seen(), []);
  assert!(bench.read().is_err() && !bench.partial_left());

  Ok(())
}

/// Fetches twelve files with `downloads` asked for, from a host that holds every request until `expected` of them are in
/// flight at once (or gives up waiting), from a plain thread. Returns the most requests in flight at once, and the
/// summary.
fn most_at_once(downloads: usize, expected: usize) -> Result<(usize, FetchSummary), Box<dyn std::error::Error>> {
  let (running, most) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));

  let (address, _) = {
    let (running, most) = (Arc::clone(&running), Arc::clone(&most));

    serve(move |_, _| {
      let now = running.fetch_add(1, Ordering::SeqCst) + 1;
      most.fetch_max(now, Ordering::SeqCst);

      // A latch, not a sleep: a request is answered once as many as expected were in flight together. A fetch that
      // runs fewer never gets there, and each of its requests gives up after the bound.
      let deadline = Instant::now() + Duration::from_secs(3);

      while most.load(Ordering::SeqCst) < expected && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
      }

      // Held a little longer, so a request beyond the expected number would be seen beside these.
      std::thread::sleep(Duration::from_millis(20));
      running.fetch_sub(1, Ordering::SeqCst);

      Reply::ok(BODY)
    })
  };

  let files: Vec<RemoteFile> = (0..2 * MAX_DOWNLOADS)
    .map(|i| RemoteFile {
      path: format!("f{i:02}.csv"),
      url: format!("{address}/f{i:02}.csv"),
      bytes: Some(BODY.len() as u64),
      sha256: None,
    })
    .collect();

  let toy = Toy {
    remote: Some(Remote::Files(files)),
  };

  let bench = Bench::new()?;

  // One job: the units a build runs at once say nothing about a fetch.
  let options = Options {
    jobs: 1,
    downloads,
    cancel: Cancel::new(),
    ..Options::default()
  };

  // The downloads run on the runtime, so the caller's threads do not bound them.
  let summary = fetch_with(&bench.store, &toy, &bench.root(), &options, &FAST, "unused")?;

  Ok((most.load(Ordering::SeqCst), summary))
}

// The process's network permits are shared by every test of the binary, so a count of downloads at once is taken in
// a process of its own, on a runtime of one worker: the downloads wait on sockets, not on threads.
#[test]
fn no_more_than_max_downloads_run_at_once_whatever_was_asked_or_the_callers_pool_has() -> TestResult {
  let name = "no_more_than_max_downloads_run_at_once_whatever_was_asked_or_the_callers_pool_has";

  in_child(module_path!(), name, Some(1), &[], || {
    let (most, summary) = most_at_once(64, MAX_DOWNLOADS)?;

    assert_eq!(summary.files.len(), 2 * MAX_DOWNLOADS);
    assert_eq!(most, MAX_DOWNLOADS, "the cap is reached and never passed");

    Ok(())
  })
}

#[test]
fn fewer_downloads_than_the_cap_run_that_many_at_once() -> TestResult {
  in_child(
    module_path!(),
    "fewer_downloads_than_the_cap_run_that_many_at_once",
    Some(1),
    &[],
    || {
      let (most, summary) = most_at_once(2, 2)?;

      assert_eq!(summary.files.len(), 2 * MAX_DOWNLOADS);
      assert_eq!(most, 2, "two at once, never more");

      // Zero downloads count as one.
      assert_eq!(most_at_once(0, 1)?.0, 1);

      Ok(())
    },
  )
}

#[test]
fn the_old_call_inside_a_one_thread_pool_returns_wrong_thread() -> TestResult {
  let (address, server) = serve(|_, _| Reply::ok(BODY));
  let bench = Bench::new()?;

  let toy = Toy {
    remote: Some(Remote::Files(vec![published(&address, true)])),
  };

  let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
  let fetched = pool.install(|| fetch_with(&bench.store, &toy, &bench.root(), &Options::default(), &FAST, "unused"));

  assert!(
    matches!(
      fetched,
      Err(IngestError::WrongThread {
        use_instead: "the_ingest::fetch_async"
      })
    ),
    "{fetched:?}"
  );

  let files = [published(&address, true)];
  let got = pool.install(|| fetch_files_with(&files, &bench.root(), &FetchOptions::default(), &Cancel::new(), &FAST));

  assert!(
    matches!(
      got,
      Err(IngestError::WrongThread {
        use_instead: "the_ingest::fetch_files_async"
      })
    ),
    "{got:?}"
  );

  assert_eq!(server.seen(), [], "nothing was asked of the host");
  assert!(bench.read().is_err() && !bench.partial_left());

  Ok(())
}

#[test]
fn downloads_1_keeps_one_exchange_in_flight() -> TestResult {
  let (address, server) = serve(|_, _| Reply::ok(BODY));
  server.set_delay(Duration::from_millis(20));

  let files = (0..4)
    .map(|i| RemoteFile {
      path: format!("f{i}.csv"),
      url: format!("{address}/f{i}.csv"),
      bytes: Some(BODY.len() as u64),
      sha256: None,
    })
    .collect();

  let toy = Toy {
    remote: Some(Remote::Files(files)),
  };

  let bench = Bench::new()?;
  let options = Options::default().with_downloads(Some(1));
  let summary = fetch_with(&bench.store, &toy, &bench.root(), &options, &FAST, "unused")?;

  assert_eq!(summary.files.len(), 4);
  assert_eq!(server.counts().requests, 4);
  assert_eq!(server.counts().most_in_flight, 1, "one exchange at a time");

  Ok(())
}

/// The bytes of the second file of the resume below, and its pieces: small, a few milliseconds apart.
const TRICKLE: usize = 32;

#[test]
fn a_large_resume_at_one_worker_leaves_another_download_moving() -> TestResult {
  in_child(
    module_path!(),
    "a_large_resume_at_one_worker_leaves_another_download_moving",
    Some(1),
    // One worker, the leaf lane at its default: a one-thread leaf lane has no thread left for the small file while
    // the kept bytes are hashed.
    &[("THE_IO_THREADS", None)],
    || {
      let mib = 1_usize << 20;
      let large = Arc::new(stream(64 * mib + 1000));
      let events: Arc<Mutex<Vec<(&'static str, Instant)>>> = Arc::default();

      // The large file is resumed from a 64 MiB partial file with no saved hashes: all of it is read and hashed
      // before the rest is asked for. The small one trickles in meanwhile.
      let (address, _server) = {
        let (large, events) = (Arc::clone(&large), Arc::clone(&events));

        serve(move |request, _| {
          if request.path == "/large.csv" {
            events
              .lock()
              .unwrap_or_else(PoisonError::into_inner)
              .push(("large asked", Instant::now()));

            return Reply::file(&large, request.range);
          }

          let rest = (1..TRICKLE)
            .map(|i| {
              let wait: crate::testing::Wait = Box::new(|| std::thread::sleep(Duration::from_millis(5)));

              (wait, BODY[i % BODY.len()..=i % BODY.len()].to_vec())
            })
            .collect();

          Reply {
            rest,
            ..Reply::ok(&BODY[..1])
          }
        })
      };

      let dest = tempfile::tempdir()?;
      let kept = partial_path(&dest.path().join("large.csv"));
      fs::write(&kept, &large[..64 * mib])?;

      // However fast this machine hashes, the kept bytes take longer than the small file needs.
      crate::fetch::gauge::slow_begin(&kept, Duration::from_millis(600));

      let small_body: Vec<u8> = (0..TRICKLE).map(|i| BODY[i % BODY.len()]).collect();

      let files = vec![
        RemoteFile {
          path: "large.csv".to_owned(),
          url: format!("{address}/large.csv"),
          bytes: Some(large.len() as u64),
          sha256: Some(sha256(&large)),
        },
        RemoteFile {
          path: "small.csv".to_owned(),
          url: format!("{address}/small.csv"),
          bytes: Some(TRICKLE as u64),
          sha256: Some(sha256(&small_body)),
        },
      ];

      let cancel = Cancel::new();
      let done = Arc::clone(&events);

      let work = fetch_files_async(
        files,
        dest.path().to_path_buf(),
        FetchOptions { header: None, jobs: 2 },
        cancel.clone(),
        move |index, _| {
          if index == 1 {
            done
              .lock()
              .unwrap_or_else(PoisonError::into_inner)
              .push(("small done", Instant::now()));
          }
        },
      );

      let got = the_io::block_on(work, &cancel)??;
      assert!(got[0].resumed && got[1].bytes == TRICKLE as u64);

      let events = events.lock().unwrap_or_else(PoisonError::into_inner).clone();
      let names: Vec<&str> = events.iter().map(|(name, _)| *name).collect();

      assert_eq!(
        names,
        ["small done", "large asked"],
        "the small file finished while the large one's kept bytes were hashed"
      );

      Ok(())
    },
  )
}

/// Asks the compiler whether a value is `Send` and `'static`: what a future must be to cross a spawn.
fn send_and_static<T: Send + 'static>(_: &T) {}

/// A dataset that publishes nothing, for as long as the process runs.
static NOTHING: Toy = Toy { remote: None };

#[test]
fn fetch_futures_are_send_and_static() -> TestResult {
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path().join("store"))?;

  let fetched = fetch_async(store, &NOTHING, work.path().join("src"), Options::default());
  send_and_static(&fetched);

  let files = fetch_files_async(
    Vec::new(),
    work.path().to_path_buf(),
    FetchOptions::default(),
    Cancel::new(),
    |_, _| {},
  );
  send_and_static(&files);

  Ok(())
}

#[test]
fn a_fetch_reports_the_bytes_it_received_and_the_partial_downloads_nothing_will_complete() -> TestResult {
  let (address, _) = serve(honest);
  let bench = Bench::new()?;
  let root = bench.root();

  let at = |path: &str| RemoteFile {
    path: path.to_owned(),
    ..published(&address, true)
  };

  // One file is resumed, one downloaded whole, one is there already beside the remains of a download of it.
  fs::create_dir_all(root.join("sub"))?;
  fs::write(partial_path(&root.join("file.csv")), &BODY[..5])?;
  fs::write(root.join("sub/present.csv"), BODY)?;
  fs::write(root.join("sub/present.csv.part"), &BODY[..3])?;
  fs::write(root.join("sub/present.csv.part.state"), b"{}")?;

  // The remains of a file that is no longer published (a state half written among them), and a file that only looks
  // like one.
  fs::write(root.join("gone.csv.part"), b"x")?;
  fs::write(root.join("gone.csv.part.state.tmp"), b"x")?;
  fs::write(root.join("notes.partial"), b"x")?;

  // A folder no fetched file is in is not looked at.
  fs::create_dir_all(root.join("elsewhere"))?;
  fs::write(root.join("elsewhere/old.csv.part"), b"x")?;

  let toy = Toy {
    remote: Some(Remote::Files(vec![
      at("file.csv"),
      at("whole.csv"),
      at("sub/present.csv"),
    ])),
  };

  let summary = fetch_with(&bench.store, &toy, &root, &Options::default(), &FAST, "unused")?;

  let outcomes: Vec<_> = summary.files.iter().map(|f| (f.path.as_str(), f.outcome)).collect();

  assert_eq!(
    outcomes,
    [
      ("file.csv", Fetched::Resumed),
      ("sub/present.csv", Fetched::Present),
      ("whole.csv", Fetched::Downloaded)
    ]
  );

  assert_eq!(summary.downloaded, 40, "both files put in place by this run, whole");

  assert_eq!(
    summary.transferred, 35,
    "the 15 bytes the resumed file lacked, and the whole of the other"
  );

  assert_eq!(
    summary.leftovers,
    [
      "gone.csv.part",
      "gone.csv.part.state.tmp",
      "sub/present.csv.part",
      "sub/present.csv.part.state"
    ]
  );

  assert!(
    root.join("gone.csv.part").exists(),
    "leftovers are reported, not removed"
  );

  Ok(())
}

#[test]
fn downloads_start_largest_first() -> TestResult {
  let sizes = [("a.csv", 3), ("b.csv", 20), ("c.csv", 7), ("d.csv", 12)];

  let (address, server) = serve(move |request, _| {
    let size = sizes
      .iter()
      .find(|(name, _)| request.path == format!("/{name}"))
      .map_or(0, |(_, size)| *size);

    Reply::ok(&BODY[..size])
  });

  let files = sizes
    .iter()
    .map(|(name, size)| RemoteFile {
      path: (*name).to_owned(),
      url: format!("{address}/{name}"),
      bytes: Some(*size as u64),
      sha256: None,
    })
    .collect();

  let toy = Toy {
    remote: Some(Remote::Files(files)),
  };

  let bench = Bench::new()?;

  let options = Options::default().with_downloads(Some(1));

  let summary = fetch_with(&bench.store, &toy, &bench.root(), &options, &FAST, "unused")?;
  let paths: Vec<String> = server.seen().into_iter().map(|s| s.path).collect();

  assert_eq!(paths, ["/b.csv", "/d.csv", "/c.csv", "/a.csv"]);

  let listed: Vec<&str> = summary.files.iter().map(|f| f.path.as_str()).collect();

  assert_eq!(
    listed,
    ["a.csv", "b.csv", "c.csv", "d.csv"],
    "the summary is sorted by path"
  );

  assert_eq!(summary.downloaded, 42);

  Ok(())
}
