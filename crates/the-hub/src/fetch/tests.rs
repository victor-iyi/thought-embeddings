//! The fetch's one work list: streams on the network budget, one request per missing file, each file published as it
//! is checked on the call lane, and the refusals that come before any request.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use the_ingest::IngestError;
use the_ingest::testing::{Server, sha256};
use the_store::io::Lane;
use the_store::{Cancel, Store};

use super::download::hook;
use super::{HubOptions, ModelState, fetch, fetch_async, fetch_planned, status, status_many};
use crate::HubError;
use crate::source::{ModelEntry, SourceFile, endpoint_host};
use crate::test_support::{Barrier, TestResult, in_child, serial};
use crate::testing::{self, answer, hub_replying};

/// A store in a fresh folder, and the folder.
fn scratch_store() -> Result<(tempfile::TempDir, Store), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path().join("store"))?;

  Ok((root, store))
}

/// The fixture entry holding `count` files of its own, and their bodies.
fn many_files(count: usize) -> (ModelEntry, Vec<(String, Vec<u8>)>) {
  let bodies: Vec<(String, Vec<u8>)> = (0..count)
    .map(|index| {
      (
        format!("part-{index:02}.bin"),
        format!("file {index} of {count}").into_bytes(),
      )
    })
    .collect();

  let mut entry = testing::entry();
  entry.source.files = bodies
    .iter()
    .map(|(path, body)| SourceFile {
      path: path.clone(),
      bytes: body.len() as u64,
      sha256: sha256(body).parse().ok(),
    })
    .collect();

  (entry, bodies)
}

/// The fixture Hub serving `files`, where each of the first `held` replies waits at a barrier of `held` first;
/// `stuck` says whether a wait gave up.
fn holding_hub(files: Vec<(String, Vec<u8>)>, held: usize, stuck: &Arc<AtomicBool>) -> Server {
  let (barrier, stuck) = (Arc::new(Barrier::new(held)), Arc::clone(stuck));

  hub_replying(files, Vec::<(String, Vec<u8>)>::new(), move |request, nth, body| {
    if nth < held && !barrier.wait() {
      stuck.store(true, Ordering::Release);
    }

    answer(request, body)
  })
}

/// Options that ask `server`, `jobs` files at once.
fn asking(server: &Server, jobs: usize) -> HubOptions {
  HubOptions {
    jobs,
    ..testing::options(server)
  }
}

#[test]
fn the_hub_downloads_six_files_at_once_by_default() -> TestResult {
  let _serial = serial();

  let (entry, bodies) = many_files(8);
  let stuck = Arc::new(AtomicBool::new(false));
  let server = holding_hub(bodies, 6, &stuck);
  let (_root, store) = scratch_store()?;

  let defaults = HubOptions::from_env();

  assert_eq!(defaults.jobs, 6);

  let states = fetch(&store, &[&entry], &asking(&server, defaults.jobs), &Cancel::new())?;

  assert!(states[0].complete());
  assert!(!stuck.load(Ordering::Acquire), "six replies were in flight together");
  assert_eq!(server.counts().most_in_flight, 6);
  assert_eq!(server.counts().requests, 8);

  Ok(())
}

#[test]
fn jobs_one_and_six_give_equal_states_and_keys() -> TestResult {
  let registry = testing::registry();
  let entries: Vec<&ModelEntry> = registry.entries().iter().collect();
  let mut seen = Vec::new();

  for jobs in [1, 6] {
    let server = testing::hub(testing::files());
    let (_root, store) = scratch_store()?;
    let states = fetch(&store, &entries, &asking(&server, jobs), &Cancel::new())?;

    seen.push((states, store.keys()?));
  }

  assert_eq!(seen[0], seen[1]);

  Ok(())
}

#[test]
fn jobs_one_keeps_one_exchange_in_flight() -> TestResult {
  let _serial = serial();

  let (entry, bodies) = many_files(4);
  let server = testing::hub(bodies);
  let (_root, store) = scratch_store()?;

  assert!(fetch(&store, &[&entry], &asking(&server, 1), &Cancel::new())?[0].complete());
  assert_eq!(server.counts().most_in_flight, 1);

  Ok(())
}

#[test]
fn three_entries_share_one_work_list() -> TestResult {
  let _serial = serial();

  // Three entries of one repository, with one, one and two of its files: four files, held until all four are asked.
  let whole = testing::entry();
  let parts: Vec<ModelEntry> = [&[0][..], &[1], &[2, 3]]
    .iter()
    .enumerate()
    .map(|(index, picks)| {
      let mut entry = whole.clone();
      entry.name = format!("part-{index}");
      entry.source.files = picks.iter().map(|pick| whole.source.files[*pick].clone()).collect();

      entry
    })
    .collect();

  let stuck = Arc::new(AtomicBool::new(false));
  let server = holding_hub(testing::files(), 4, &stuck);
  let (_root, store) = scratch_store()?;
  let entries: Vec<&ModelEntry> = parts.iter().collect();

  let states = fetch(&store, &entries, &asking(&server, 6), &Cancel::new())?;

  assert!(states.iter().all(ModelState::complete));
  assert!(
    !stuck.load(Ordering::Acquire),
    "the files of all three entries were in flight together"
  );
  assert_eq!(server.counts().requests, 4, "one request per missing file");
  assert_eq!(server.counts().most_in_flight, 4);

  Ok(())
}

#[test]
fn a_failed_fetch_keeps_its_finished_files() -> TestResult {
  the_store::testing::reads::record()?;

  let entry = testing::entry();
  let (root, store) = scratch_store()?;

  // The host lacks the tokeniser: that file fails, the three others are published.
  let mut lacking = testing::files();
  lacking.retain(|(path, _)| path != "tokenizer.json");

  let partial = testing::hub(lacking);
  let error = fetch(&store, &[&entry], &testing::options(&partial), &Cancel::new()).expect_err("the call fails");

  assert!(matches!(&error, HubError::Ingest(_)), "{error}");

  let after = status(&store, &entry)?;
  let present: Vec<&str> = after
    .files
    .iter()
    .filter(|file| file.present)
    .map(|file| file.path.as_str())
    .collect();

  assert_eq!(present, ["config.json", "1_Pooling/config.json", "model.safetensors"]);

  // The rerun asks for the one file left, and reads none of those it finished.
  let whole = testing::hub(testing::files());

  assert!(fetch(&store, &[&entry], &testing::options(&whole), &Cancel::new())?[0].complete());

  let asked: Vec<String> = whole.seen().into_iter().map(|seen| seen.path).collect();

  assert_eq!(asked.len(), 1, "{asked:?}");
  assert!(asked[0].ends_with("/tokenizer.json"));

  let read = the_store::testing::reads::under(root.path());

  assert!(read.is_empty(), "no finished file was read again: {read:?}");

  Ok(())
}

#[test]
fn a_planned_fetch_asks_only_for_what_the_plan_lists_as_missing() -> TestResult {
  let entry = testing::entry();
  let server = testing::hub(testing::files());
  let (_root, store) = scratch_store()?;

  let mut plan = status_many(&store, &[&entry])?;

  for file in &mut plan[0].files {
    file.present = file.path != "config.json";
  }

  let states = fetch_planned(
    &store,
    &[&entry],
    plan.clone(),
    &testing::options(&server),
    &Cancel::new(),
  )?;

  let asked: Vec<String> = server.seen().into_iter().map(|seen| seen.path).collect();

  assert_eq!(asked.len(), 1, "{asked:?}");
  assert!(asked[0].ends_with("/config.json"));

  // The plan comes back with that file marked present; the store holds it and nothing else.
  plan[0].files[0].present = true;

  assert_eq!(states, plan);
  assert_eq!(status(&store, &entry)?.missing(), 3);

  Ok(())
}

#[test]
fn the_states_a_fetch_returns_equal_status_after_it() -> TestResult {
  let registry = testing::registry();
  let entries: Vec<&ModelEntry> = registry.entries().iter().collect();
  let server = testing::hub(testing::files());
  let (_root, store) = scratch_store()?;

  let states = fetch(&store, &entries, &testing::options(&server), &Cancel::new())?;

  assert_eq!(states, status_many(&store, &entries)?);
  assert_eq!(states.len(), 2);

  Ok(())
}

#[test]
fn two_entries_naming_one_file_download_it_once() -> TestResult {
  let entry = testing::entry();
  let mut twin = entry.clone();
  twin.name = "tiny-encoder-twin".to_owned();

  let server = testing::hub(testing::files());
  let (_root, store) = scratch_store()?;

  let states = fetch(&store, &[&entry, &twin], &testing::options(&server), &Cancel::new())?;

  assert!(states.iter().all(ModelState::complete));
  assert_eq!(server.counts().requests, 4, "each file once");

  Ok(())
}

#[test]
fn an_unpinned_entry_is_refused_before_any_request() -> TestResult {
  let entry = testing::entry();
  let mut unpinned = entry.clone();
  unpinned.name = "not-pinned".to_owned();
  unpinned.source.files[2].sha256 = None;

  let server = testing::hub(testing::files());
  let (_root, store) = scratch_store()?;

  let error = fetch(&store, &[&entry, &unpinned], &testing::options(&server), &Cancel::new()).expect_err("refused");

  assert!(
    matches!(&error, HubError::Unpinned { name, path } if name == "not-pinned" && path == "1_Pooling/config.json"),
    "{error}"
  );
  assert_eq!(
    server.counts().requests,
    0,
    "the pinned entry before it was not fetched either"
  );

  Ok(())
}

#[test]
fn a_part_left_by_the_old_layout_resumes() -> TestResult {
  let mut entry = testing::entry();
  entry.source.files.retain(|file| file.path == "model.safetensors");

  let weights = testing::files()
    .into_iter()
    .find(|(path, _)| path == "model.safetensors")
    .ok_or("the fixture holds weights")?
    .1;

  let (_root, store) = scratch_store()?;

  // Where an earlier fetch left its partial files: the SHA-256 of the host, the repository and the commit.
  let folder = the_ingest::fetch::sha256_hex(
    format!(
      "{}\n{}\n{}",
      endpoint_host(&entry.source.endpoint),
      entry.source.repo,
      entry.source.revision
    )
    .as_bytes(),
  );
  let partial = store.local(the_store::Area::Downloads)?.join(folder);

  std::fs::create_dir_all(&partial)?;
  std::fs::write(partial.join("model.safetensors.part"), &weights[..50])?;

  let server = testing::hub(testing::files());

  assert!(fetch(&store, &[&entry], &testing::options(&server), &Cancel::new())?[0].complete());

  let ranges: Vec<Option<u64>> = server.seen().into_iter().map(|seen| seen.range).collect();

  assert_eq!(ranges, [Some(50)], "the download resumed after the 50 bytes in place");

  Ok(())
}

#[test]
fn a_publish_runs_on_the_call_lane_not_in_done() -> TestResult {
  in_child(
    "fetch::tests::a_publish_runs_on_the_call_lane_not_in_done",
    &[("THE_IO_WORKERS", "1")],
    || {
      let entry = testing::entry();
      let server = testing::hub(testing::files());
      let (_root, store) = scratch_store()?;

      assert!(fetch(&store, &[&entry], &testing::options(&server), &Cancel::new())?[0].complete());

      let threads = hook::THREADS.lock().map_err(|error| error.to_string())?.clone();

      assert_eq!(threads.len(), 4, "{threads:?}");
      assert!(
        threads.iter().all(|name| name.starts_with("the-store call")),
        "{threads:?}"
      );

      Ok(())
    },
  )
}

#[test]
fn a_sync_fetch_on_a_rayon_worker_returns_wrong_thread() -> TestResult {
  let entry = testing::entry();
  let server = testing::hub(testing::files());
  let (_root, store) = scratch_store()?;
  let options = testing::options(&server);

  let (refused, planned) = the_store::io::pool(Lane::Leaf).install(|| {
    (
      fetch(&store, &[&entry], &options, &Cancel::new()),
      fetch_planned(&store, &[&entry], Vec::new(), &options, &Cancel::new()),
    )
  });

  for result in [refused, planned] {
    assert!(
      matches!(
        &result,
        Err(HubError::Ingest(IngestError::WrongThread {
          use_instead: "the_hub::fetch_async"
        }))
      ),
      "{result:?}"
    );
  }

  assert_eq!(server.counts().requests, 0);

  Ok(())
}

#[test]
fn fetch_async_is_send_and_static() -> TestResult {
  fn send_and_static<T: Send + 'static>(_: &T) {}

  let (_root, store) = scratch_store()?;
  let work = fetch_async(store, Vec::new(), HubOptions::default(), Cancel::new());

  send_and_static(&work);

  Ok(())
}

#[test]
fn a_short_call_finishes_while_sixteen_publishes_wait() -> TestResult {
  in_child(
    "fetch::tests::a_short_call_finishes_while_sixteen_publishes_wait",
    &[("THE_IO_CALLS", "3")],
    || {
      assert_eq!(the_store::io::LONG_CALLS.count(), 1, "one long call at a time");

      *hook::DELAY.lock().map_err(|error| error.to_string())? = Duration::from_millis(100);

      let (entry, bodies) = many_files(16);
      let server = testing::hub(bodies);
      let (_root, store) = scratch_store()?;
      let options = asking(&server, 6);

      let fetching = std::thread::spawn(move || fetch(&store, &[&entry], &options, &Cancel::new()));

      while hook::STARTED.load(Ordering::SeqCst) == 0 {
        std::thread::sleep(Duration::from_millis(1));
      }

      // Started after the publishes were queued, it still finds a call thread free.
      let cancel = Cancel::new();
      the_io::block_on(the_io::blocking(Lane::Call, &cancel, |_| ()), &cancel)??;

      let finished = hook::FINISHED.load(Ordering::SeqCst);

      assert!(
        finished < 16,
        "the short call ended before the publishes did ({finished} of 16 ended)"
      );

      let states = fetching.join().map_err(|_| "the fetch thread panicked")??;

      assert!(states[0].complete());
      assert_eq!(hook::FINISHED.load(Ordering::SeqCst), 16);

      Ok(())
    },
  )
}
