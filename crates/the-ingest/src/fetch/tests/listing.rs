//! Listing an OSF project: pages and folders followed, malformed pages named, loops and endless listings ended.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use the_adapter::IngestError;
use the_store::Cancel;

use super::{FAST, Reply, TestResult, Toy, in_child, serve, serve_at};
use crate::fetch::agent;
use crate::fetch::listing::{MAX_PAGES, list_async, list_osf, osf_listing};
use crate::testing::Seen;

#[test]
fn an_osf_listing_follows_every_page_and_lists_only_the_folders_the_adapter_descends_into() -> TestResult {
  let (address, server) = serve_at(|base| {
    move |request: &Seen, _| {
      let file = |path: &str, extra: serde_json::Value| {
        let mut entry = serde_json::json!({
          "attributes": { "kind": "file", "materialized_path": path },
          "links": { "download": format!("{base}/download{path}") },
        });

        if let (Some(entry), Some(extra)) = (entry["attributes"].as_object_mut(), extra.as_object()) {
          entry.extend(extra.clone());
        }

        entry
      };

      let folder = |path: &str, href: &str| {
        serde_json::json!({
          "attributes": { "kind": "folder", "materialized_path": path },
          "relationships": { "files": { "links": { "related": { "href": format!("{base}{href}") } } } },
        })
      };

      let page = match request.path.as_str() {
        "/nodes/p/files/osfstorage/" => serde_json::json!({
          "data": [
            folder("/keep/", "/keep"),
            folder("/skip/", "/skip"),
            file("/a.csv", serde_json::json!({ "size": 3, "extra": { "hashes": { "sha256": "abc" } } })),
            file("/notes.txt", serde_json::json!({ "size": 9 })),
          ],
          "links": { "next": format!("{base}/page2") },
        }),
        "/page2" => serde_json::json!({ "data": [file("/b.csv", serde_json::json!({}))], "links": { "next": null } }),
        "/keep" => serde_json::json!({ "data": [file("/keep/c.csv", serde_json::json!({ "size": 5 }))] }),
        _ => return Reply::status(404),
      };

      Reply::ok(page.to_string())
    }
  });

  let start = osf_listing(&address, "p");

  let mut files = list_osf(
    &agent(FAST.stall),
    &Toy { remote: None },
    &start,
    &FAST,
    &Cancel::new(),
    MAX_PAGES,
  )?;

  files.sort_by(|a, b| a.path.cmp(&b.path));

  let listed: Vec<_> = files
    .iter()
    .map(|f| (f.path.as_str(), f.bytes, f.sha256.as_deref()))
    .collect();

  assert_eq!(
    listed,
    [
      ("a.csv", Some(3), Some("abc")),
      ("b.csv", None, None),
      ("keep/c.csv", Some(5), None)
    ]
  );

  assert_eq!(files[0].url, format!("{address}/download/a.csv"));

  let paths: Vec<String> = server.seen().into_iter().map(|s| s.path).collect();

  assert!(
    !paths.iter().any(|p| p == "/skip"),
    "a folder the adapter skips is never listed: {paths:?}"
  );

  assert_eq!(paths.len(), 3, "the root, its next page and one folder: {paths:?}");

  Ok(())
}

#[test]
fn a_listing_that_is_not_json_has_no_data_or_lacks_a_wanted_link_is_an_error_naming_the_page() {
  let (address, _) = serve(|request, _| match request.path.as_str() {
    "/html" => Reply::ok("<html>maintenance</html>"),
    "/empty" => Reply::ok(r#"{"links": {}}"#),
    "/file" => Reply::ok(r#"{"data": [{"attributes": {"kind": "file", "materialized_path": "/x.csv"}}]}"#),
    "/folder" => Reply::ok(r#"{"data": [{"attributes": {"kind": "folder", "materialized_path": "/sub/"}}]}"#),
    // An unwanted file needs no link: it is never downloaded.
    "/unwanted" => Reply::ok(r#"{"data": [{"attributes": {"kind": "file", "materialized_path": "/x.txt"}}]}"#),
    _ => Reply::status(404),
  });

  let list = |path: &str| {
    list_osf(
      &agent(FAST.stall),
      &Toy { remote: None },
      &format!("{address}{path}"),
      &FAST,
      &Cancel::new(),
      MAX_PAGES,
    )
  };

  for (path, reason) in [
    ("/html", "expected"),
    ("/empty", "no `data` array"),
    ("/file", "/x.csv has no download link"),
    ("/folder", "/sub/ has no listing link"),
  ] {
    match list(path) {
      Err(IngestError::Fetch { url, reason: why }) => {
        assert_eq!(url, format!("{address}{path}"));
        assert!(why.contains(reason), "{path}: {why}");
      }
      other => panic!("{path}: expected a fetch error, got {other:?}"),
    }
  }

  assert!(matches!(list("/unwanted").as_deref(), Ok([])));
}

#[test]
fn a_listing_page_is_retried_after_a_transient_failure_but_not_after_a_missing_page() -> TestResult {
  let (address, server) = serve(|request, nth| match (request.path.as_str(), nth) {
    ("/flaky", 0) => Reply::status(503),
    ("/flaky", _) => Reply::ok(r#"{"data": []}"#),
    _ => Reply::status(404),
  });

  let toy = Toy { remote: None };

  assert_eq!(
    list_osf(
      &agent(FAST.stall),
      &toy,
      &format!("{address}/flaky"),
      &FAST,
      &Cancel::new(),
      MAX_PAGES
    )?,
    []
  );

  assert_eq!(server.seen().len(), 2);

  let missing = list_osf(
    &agent(FAST.stall),
    &toy,
    &format!("{address}/missing"),
    &FAST,
    &Cancel::new(),
    MAX_PAGES,
  );

  assert!(matches!(missing, Err(IngestError::Fetch { .. })), "{missing:?}");
  assert_eq!(server.seen().len(), 3, "a 404 is asked once");

  Ok(())
}

#[test]
fn a_cancellation_during_a_listing_stops_before_the_next_page() {
  let cancel = Cancel::new();
  let flag = cancel.clone();

  let (address, server) = serve_at(move |base| {
    move |request: &Seen, _| {
      if request.path == "/first" {
        flag.cancel();
      }

      Reply::ok(serde_json::json!({ "data": [], "links": { "next": format!("{base}/second") } }).to_string())
    }
  });

  let listed = list_osf(
    &agent(FAST.stall),
    &Toy { remote: None },
    &format!("{address}/first"),
    &FAST,
    &cancel,
    MAX_PAGES,
  );

  assert!(listed.as_ref().is_err_and(IngestError::is_cancelled), "{listed:?}");

  let paths: Vec<String> = server.seen().into_iter().map(|s| s.path).collect();
  assert_eq!(paths, ["/first"]);
}

#[test]
fn a_listing_that_links_back_to_a_page_already_read_ends_with_each_file_once() -> TestResult {
  let (address, server) = serve_at(|base| {
    move |_: &Seen, _| {
      // The page's next link and its one folder both lead back to the page itself.
      Reply::ok(
        serde_json::json!({
          "data": [
            {
              "attributes": { "kind": "file", "materialized_path": "/a.csv" },
              "links": { "download": format!("{base}/a.csv") },
            },
            {
              "attributes": { "kind": "folder", "materialized_path": "/loop/" },
              "relationships": { "files": { "links": { "related": { "href": format!("{base}/root") } } } },
            },
          ],
          "links": { "next": format!("{base}/root") },
        })
        .to_string(),
      )
    }
  });

  let files = list_osf(
    &agent(FAST.stall),
    &Toy { remote: None },
    &format!("{address}/root"),
    &FAST,
    &Cancel::new(),
    MAX_PAGES,
  )?;

  assert_eq!(files.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(), ["a.csv"]);
  assert_eq!(server.seen().len(), 1, "the page is read once");

  Ok(())
}

#[test]
fn a_listing_that_never_ends_is_refused_after_the_page_limit() {
  let (address, server) = serve_at(|base| {
    move |request: &Seen, _| {
      // Every page links to a fresh one: /p0 -> /p1 -> /p2 ...
      let page: u64 = request.path.trim_start_matches("/p").parse().unwrap_or(0);
      Reply::ok(serde_json::json!({ "data": [], "links": { "next": format!("{base}/p{}", page + 1) } }).to_string())
    }
  });

  let listed = list_osf(
    &agent(FAST.stall),
    &Toy { remote: None },
    &format!("{address}/p0"),
    &FAST,
    &Cancel::new(),
    3,
  );

  match listed {
    Err(IngestError::Fetch { url, reason }) => {
      assert_eq!(url, format!("{address}/p3"));
      assert!(reason.contains("runs past 3 pages"), "{reason}");
    }
    other => panic!("expected the listing refused, got {other:?}"),
  }

  assert_eq!(server.seen().len(), 3);
}

#[test]
fn the_listings_of_sibling_folders_are_read_side_by_side_and_their_files_come_out_the_same() -> TestResult {
  let (running, most) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));

  let (address, server) = {
    let (running, most) = (Arc::clone(&running), Arc::clone(&most));

    serve_at(move |base| {
      move |request: &Seen, _| {
        let folder = |name: &str| {
          serde_json::json!({
            "attributes": { "kind": "folder", "materialized_path": format!("/{name}/") },
            "relationships": { "files": { "links": { "related": { "href": format!("{base}/{name}") } } } },
          })
        };

        if request.path == "/root" {
          return Reply::ok(serde_json::json!({ "data": [folder("a"), folder("b"), folder("c")] }).to_string());
        }

        // A latch: a folder's listing is answered once all three are asked for at once. A listing read one page at
        // a time never gets there, and each page gives up after the bound.
        let now = running.fetch_add(1, Ordering::SeqCst) + 1;
        most.fetch_max(now, Ordering::SeqCst);

        let deadline = Instant::now() + Duration::from_secs(3);

        while most.load(Ordering::SeqCst) < 3 && Instant::now() < deadline {
          std::thread::sleep(Duration::from_millis(1));
        }

        running.fetch_sub(1, Ordering::SeqCst);

        let name = request.path.trim_start_matches('/');

        Reply::ok(
          serde_json::json!({ "data": [{
            "attributes": { "kind": "file", "materialized_path": format!("/{name}/x.csv") },
            "links": { "download": format!("{base}/download/{name}") },
          }]})
          .to_string(),
        )
      }
    })
  };

  // As inside a fetch: from a plain thread, the pages of a round fetched on the runtime.
  let files = list_osf(
    &agent(FAST.stall),
    &Toy { remote: None },
    &format!("{address}/root"),
    &FAST,
    &Cancel::new(),
    MAX_PAGES,
  )?;

  assert_eq!(most.load(Ordering::SeqCst), 3, "the three folders were listed at once");
  assert_eq!(server.seen().len(), 4);

  // In the order the root page names the folders, whichever answered first.
  let listed: Vec<&str> = files.iter().map(|f| f.path.as_str()).collect();
  assert_eq!(listed, ["a/x.csv", "b/x.csv", "c/x.csv"]);

  Ok(())
}

/// A listing of `folders` folders under `/root`, each holding one `.csv` file named after it.
fn folders(folders: usize) -> (String, crate::testing::Server) {
  serve_at(move |base| {
    move |request: &Seen, _| {
      if request.path == "/root" {
        let data: Vec<serde_json::Value> = (0..folders)
          .map(|i| {
            serde_json::json!({
              "attributes": { "kind": "folder", "materialized_path": format!("/f{i:02}/") },
              "relationships": { "files": { "links": { "related": { "href": format!("{base}/f{i:02}") } } } },
            })
          })
          .collect();

        return Reply::ok(serde_json::json!({ "data": data }).to_string());
      }

      let name = request.path.trim_start_matches('/');

      Reply::ok(
        serde_json::json!({ "data": [{
          "attributes": { "kind": "file", "materialized_path": format!("/{name}/x.csv"), "size": 3 },
          "links": { "download": format!("{base}/download/{name}") },
        }]})
        .to_string(),
      )
    }
  })
}

#[test]
fn the_listing_is_the_same_for_the_sync_and_async_drivers() -> TestResult {
  /// The adapter the awaited listing reads, for as long as the process runs.
  static TOY: Toy = Toy { remote: None };

  let (address, _server) = folders(9);
  let start = format!("{address}/root");

  let sync = list_osf(
    &agent(FAST.stall),
    &Toy { remote: None },
    &start,
    &FAST,
    &Cancel::new(),
    MAX_PAGES,
  )?;

  let cancel = Cancel::new();
  let flag = cancel.clone();

  let awaited = the_io::block_on(
    async move { list_async(&agent(FAST.stall), &TOY, &start, &FAST, &flag, MAX_PAGES).await },
    &cancel,
  )??;

  let named = |files: &[the_adapter::RemoteFile]| -> Vec<(String, String, Option<u64>)> {
    files.iter().map(|f| (f.path.clone(), f.url.clone(), f.bytes)).collect()
  };

  assert_eq!(named(&sync), named(&awaited));
  assert_eq!(sync.len(), 9);

  Ok(())
}

#[test]
fn a_listing_round_has_at_most_six_pages_in_flight() -> TestResult {
  // The process's network permits are shared by every test of the binary: counted in a process of its own.
  in_child(
    module_path!(),
    "a_listing_round_has_at_most_six_pages_in_flight",
    None,
    &[],
    || {
      let (address, server) = folders(19);
      server.set_delay(Duration::from_millis(50));

      let files = list_osf(
        &agent(FAST.stall),
        &Toy { remote: None },
        &format!("{address}/root"),
        &FAST,
        &Cancel::new(),
        MAX_PAGES,
      )?;

      assert_eq!(files.len(), 19);
      assert_eq!(server.counts().requests, 20, "the root and its nineteen folders");
      assert_eq!(server.counts().most_in_flight, 6, "a round of six pages at a time");

      Ok(())
    },
  )
}
