//! A whole fetch: listed, downloaded and checked end to end, failures named, and the order and number of downloads
//! at once.

use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use the_adapter::{IngestError, Remote, RemoteFile};
use the_store::Cancel;

use super::{BODY, Bench, FAST, Reply, TestResult, Toy, honest, published, serve, serve_at};
use crate::fetch::partial::partial_path;
use crate::fetch::{FetchSummary, Fetched, MAX_DOWNLOADS, fetch_with};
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
/// flight at once (or gives up waiting), on a caller's pool of one thread. Returns the most requests in flight at
/// once, and the summary.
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
  };

  // The caller's pool has one thread: the downloads run on threads of the fetch's own, so it does not bound them.
  let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
  let summary = pool.install(|| fetch_with(&bench.store, &toy, &bench.root(), &options, &FAST, "unused"))?;

  Ok((most.load(Ordering::SeqCst), summary))
}

#[test]
fn no_more_than_max_downloads_run_at_once_whatever_was_asked_or_the_callers_pool_has() -> TestResult {
  let (most, summary) = most_at_once(64, MAX_DOWNLOADS)?;

  assert_eq!(summary.files.len(), 2 * MAX_DOWNLOADS);
  assert_eq!(most, MAX_DOWNLOADS, "the cap is reached and never passed");

  Ok(())
}

#[test]
fn fewer_downloads_than_the_cap_run_that_many_at_once() -> TestResult {
  let (most, summary) = most_at_once(2, 2)?;

  assert_eq!(summary.files.len(), 2 * MAX_DOWNLOADS);
  assert_eq!(most, 2, "two at once, never more");

  // Zero downloads count as one.
  assert_eq!(most_at_once(0, 1)?.0, 1);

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
