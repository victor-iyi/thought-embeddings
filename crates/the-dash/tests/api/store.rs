//! A call to every `GET` endpoint leaves the quarantine folder as it was, the store sends its sizes with a live
//! source and removes nothing, and its own warnings are an empty list when the disk is never read.

use std::sync::Arc;
use std::time::{Duration, Instant};

use the_dash::http::DashOptions;
use the_runs::testing::{self, Ending, Synthetic};
use the_store::{DirTier, Store};

use crate::support::{Checked, Events, every_state, get, live_source, options, serve};

/// The names in a store's `quarantine/` folder.
fn quarantine(store: &Store) -> Result<Vec<String>, std::io::Error> {
  let mut names = std::fs::read_dir(store.root().join("quarantine"))?
    .map(|entry| entry.map(|entry| entry.file_name().to_string_lossy().into_owned()))
    .collect::<Result<Vec<_>, _>>()?;
  names.sort();

  Ok(names)
}

#[test]
fn no_get_request_changes_the_quarantine_folder() -> Checked {
  let (drive, mine, theirs) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let spec = Synthetic {
    ending: Ending::Stopped,
    segments: 1,
    seed: 750,
    ..Synthetic::default()
  };

  // The other machine sealed ordinal 0 first and pushed it; this one sealed its own, which lost.
  let other = Store::open(theirs.path())?.with_remote(DirTier::open(drive.path())?);
  let run = testing::run(&other, &spec)?;
  let first = the_runs::artifacts::segment_recipe(&run, 0, None, testing::EPOCH)?.key();
  other.push_one(&first)?;

  let store = Store::open(mine.path())?.with_remote(DirTier::open(drive.path())?);
  testing::run(&store, &spec)?;
  let finished = Synthetic {
    seed: 751,
    ..Synthetic::default()
  };
  testing::plan(&store, std::slice::from_ref(&finished))?;

  let options = DashOptions {
    tier: Some(Arc::new(DirTier::open(drive.path())?)),
    ..options()
  };
  let (dashboard, address) = serve(&store, &options)?;
  let before = quarantine(&store)?;
  let (id, other_id) = (run.to_hex(), testing::key(&finished)?.to_hex());

  let mut paths: Vec<String> = [
    "/",
    "/api/meta",
    "/api/now",
    "/api/runs",
    "/api/devices",
    "/api/models",
    "/api/library",
    "/api/store",
    "/api/matrix?plan=plan.demo.demo.loso",
  ]
  .iter()
  .map(|path| (*path).to_owned())
  .collect();

  for tail in [
    "",
    "/series?names=loss/total",
    "/cards",
    "/report",
    "/system",
    "/events",
    "/lineage",
    "/verify",
    "/export?format=csv",
    "/export?format=tfevents",
    "/export?format=json",
  ] {
    paths.push(format!("/api/runs/{id}{tail}"));
  }

  paths.push(format!("/api/diff?runs={id},{other_id}"));
  paths.push(format!("/api/pair?a={id}&b={other_id}&label=synthetic"));
  paths.push(format!("/api/artifacts/{}", first.to_hex()));

  for path in &paths {
    let reply = get(&address, path)?;
    assert!(reply.status < 500, "{path}: {} {}", reply.status, reply.text());
  }

  let lineage = get(&address, &format!("/api/runs/{id}/lineage"))?.json()?;
  assert_eq!(
    lineage["losers"].as_array().map(Vec::len),
    Some(1),
    "the losing local copy is named"
  );

  let verify = get(&address, &format!("/api/runs/{id}/verify"))?.json()?;
  assert_eq!(verify["losers"][0]["ordinal"], 0);

  let mut events = Events::open(&address, &format!("runs={id}&after={}:0", &id[..16]), None)?;
  let _ = events.until(Instant::now() + Duration::from_millis(1500), |_| false);
  drop(events);

  assert_eq!(quarantine(&store)?, before, "nothing was set aside");
  assert!(store.contains(&first), "the losing copy is where it was");

  dashboard.stop()?;

  Ok(())
}

#[test]
fn the_store_sends_its_sizes_by_kind_and_area_and_what_a_collection_would_free_and_removes_nothing() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  testing::plan(&store, &every_state(800))?;

  // One artifact no pin reaches: made moments ago, so a collection spares it.
  let recipe = the_store::Recipe::new("demo.loose", the_store::Producer::built_in("api-test", "1"));
  let (loose, _) = store.get_or_create(&recipe, the_store::Determinism::Exact, |dir| {
    Ok(std::fs::write(dir.join("x.bin"), [0_u8; 10])?)
  })?;
  let before = store.status()?;

  let (dashboard, address) = serve(&store, &options())?;
  let reply = get(&address, "/api/store")?;
  assert_eq!(reply.status, 200, "{}", reply.text());
  let sizes = reply.json()?;

  assert!(live_source(&sizes["totals"], "store"));
  assert_eq!(sizes["totals"]["artifacts"], before.artifacts);
  assert_eq!(sizes["totals"]["bytes"], before.bytes);

  let kinds = sizes["kinds"].as_array().ok_or("kinds")?;
  assert!(
    kinds.iter().all(|kind| live_source(kind, "store")),
    "every kind is sourced"
  );
  let summed = |field: &str| kinds.iter().filter_map(|kind| kind[field].as_u64()).sum::<u64>();
  assert_eq!(
    summed("artifacts"),
    before.artifacts as u64,
    "the kinds hold every artifact"
  );
  assert_eq!(summed("bytes"), before.bytes, "and every byte");
  assert!(
    kinds
      .iter()
      .any(|kind| kind["kind"] == "demo.loose" && kind["bytes"] == 10),
    "the loose artifact's kind"
  );
  assert!(
    sizes["areas"]
      .as_array()
      .ok_or("areas")?
      .iter()
      .all(|area| live_source(area, "store"))
  );

  let collection = &sizes["collection"];
  assert!(live_source(collection, "store"), "{collection}");
  assert!(
    collection["artifacts"].is_u64() && collection["bytes"].is_u64(),
    "{collection}"
  );
  assert!(
    collection["spared"].as_u64() >= Some(1),
    "the young loose artifact is spared: {collection}"
  );

  assert!(store.contains(&loose.key()), "nothing was collected");
  assert_eq!(store.status()?.artifacts, before.artifacts);

  dashboard.stop()?;

  Ok(())
}

#[test]
fn the_store_warnings_are_an_empty_list_when_the_disk_is_never_read() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;

  // The tests switch the disk reading off; the field must still be there. What a reading puts in it is checked
  // beside the reading, with made-up disks.
  let now = get(&address, "/api/now")?.json()?;
  let items = now["store_attention"].as_array().ok_or("store_attention is a list")?;

  assert!(items.is_empty(), "{items:?}");

  dashboard.stop()?;

  Ok(())
}
