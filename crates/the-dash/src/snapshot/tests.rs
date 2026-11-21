//! The snapshot's page pin and the whole-file copy that writes it.

use super::{PAGE_DIGEST, VERSION, copy_whole};

#[test]
fn the_version_is_bumped_with_every_change_of_an_embedded_asset() {
  let mut hasher = blake3::Hasher::new();

  for (path, bytes) in crate::assets::FILES {
    hasher.update(&(path.len() as u64).to_le_bytes());
    hasher.update(path.as_bytes());
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
  }

  assert_eq!(
    (VERSION, hasher.finalize().to_hex().as_str()),
    (4, PAGE_DIGEST),
    "an asset changed: bump `VERSION`, and pin it here with the new digest"
  );
}

/// The names in `dir`, sorted.
fn names(dir: &std::path::Path) -> std::io::Result<Vec<String>> {
  let mut names = std::fs::read_dir(dir)?
    .map(|entry| entry.map(|entry| entry.file_name().to_string_lossy().into_owned()))
    .collect::<std::io::Result<Vec<_>>>()?;
  names.sort_unstable();

  Ok(names)
}

#[test]
fn a_failed_copy_leaves_the_file_at_out_as_it_was_and_no_part_beside_it() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let (from, out) = (dir.path().join("stored.html"), dir.path().join("snapshot.html"));
  std::fs::write(&out, b"an earlier snapshot")?;

  assert!(copy_whole(&from, &out).is_err(), "there is nothing to copy");
  assert_eq!(std::fs::read(&out)?, b"an earlier snapshot");
  assert_eq!(names(dir.path())?, ["snapshot.html"], "no part beside it");

  std::fs::write(&from, b"<!doctype html>")?;

  assert_eq!(copy_whole(&from, &out)?, 15);
  assert_eq!(std::fs::read(&out)?, b"<!doctype html>");
  assert_eq!(
    names(dir.path())?,
    ["snapshot.html", "stored.html"],
    "renamed onto `out`"
  );

  Ok(())
}

#[test]
fn copies_to_one_out_at_once_each_land_whole() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let out = dir.path().join("snapshot.html");
  let page = vec![b'x'; 1 << 20];
  let sources: Vec<_> = (0..8)
    .map(|index| dir.path().join(format!("stored{index}.html")))
    .collect();

  for source in &sources {
    std::fs::write(source, &page)?;
  }

  std::thread::scope(|scope| {
    let copies: Vec<_> = sources
      .iter()
      .map(|from| scope.spawn(|| copy_whole(from, &out)))
      .collect();

    copies
      .into_iter()
      .map(|copy| {
        copy
          .join()
          .map_err(|_| "a copy panicked")?
          .map_err(|error| error.to_string())
      })
      .collect::<Result<Vec<_>, String>>()
  })?;

  assert_eq!(std::fs::read(&out)?, page, "one whole page");
  assert!(
    names(dir.path())?.iter().all(|name| !name.ends_with(".partial")),
    "no part left beside it"
  );

  Ok(())
}

/// Runs of the plan a concurrent snapshot is compared on.
const SNAPSHOT_RUNS: u64 = 8;

/// A store holding a plan of `runs` finished runs, and the plan's key.
fn planned_store(
  runs: u64,
) -> Result<(tempfile::TempDir, the_store::Store, the_store::Key), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = the_store::Store::open(root.path())?;
  let specs: Vec<the_runs::testing::Synthetic> = (0..runs)
    .map(|at| the_runs::testing::Synthetic {
      seed: 2701 + at,
      held_out: format!("S{:02}", at % 4 + 1),
      arm: if at < 4 { "base" } else { "other" }.to_owned(),
      ..the_runs::testing::Synthetic::default()
    })
    .collect();
  let plan = the_runs::testing::plan(&store, &specs)?;

  Ok((root, store, plan))
}

/// A store of [`SNAPSHOT_RUNS`] finished runs, built once for the tests that compare two snapshots of it; each writes
/// its pages to files of its own.
fn shared_store() -> Result<&'static (tempfile::TempDir, the_store::Store, the_store::Key), Box<dyn std::error::Error>>
{
  /// The store, or why it could not be made.
  static SHARED: std::sync::OnceLock<Result<(tempfile::TempDir, the_store::Store, the_store::Key), String>> =
    std::sync::OnceLock::new();

  SHARED
    .get_or_init(|| planned_store(SNAPSHOT_RUNS).map_err(|error| error.to_string()))
    .as_ref()
    .map_err(|error| error.clone().into())
}

/// A snapshot of `plan` in `store` written to `out`, with control off.
fn snapshot_of(
  store: &the_store::Store,
  plan: &the_store::Key,
  out: &std::path::Path,
  cancel: &the_store::Cancel,
) -> Result<super::Snapshot, crate::error::DashError> {
  let options = crate::http::DashOptions {
    control: false,
    ..crate::http::DashOptions::default()
  };

  super::snapshot(
    store,
    crate::http::HostInfo::default(),
    &options,
    &super::Selection::Plan(plan.to_hex()),
    out,
    cancel,
  )
}

#[test]
fn a_snapshot_on_a_rayon_worker_equals_one_off_it() -> Result<(), Box<dyn std::error::Error>> {
  let (root, store, plan) = shared_store()?;
  let cancel = the_store::Cancel::new();

  let off = snapshot_of(store, plan, &root.path().join("off.html"), &cancel)?;
  let on = the_store::io::pool(the_store::io::Lane::Call)
    .install(|| snapshot_of(store, plan, &root.path().join("on.html"), &cancel))?;

  assert_eq!(
    (on.key, on.answers),
    (off.key, off.answers),
    "the same answers, so the same key"
  );
  assert!(!on.created, "the second found the first");

  Ok(())
}

#[test]
fn a_snapshot_on_a_the_io_worker_is_refused() -> Result<(), Box<dyn std::error::Error>> {
  // The refusal comes before any run is read: one run is enough to reach it.
  let (root, store, plan) = planned_store(1)?;
  let out = root.path().join("refused.html");

  let refused = {
    let out = out.clone();

    the_io::block_on(
      async move { snapshot_of(&store, &plan, &out, &the_store::Cancel::new()).map(|made| made.key) },
      &the_store::Cancel::new(),
    )?
  };

  assert!(
    matches!(
      refused,
      Err(crate::error::DashError::Snapshot(super::SnapshotError::Io(
        the_io::IoError::SyncInsideRuntime { .. }
      )))
    ),
    "{refused:?}"
  );
  assert!(!out.exists(), "nothing written");

  Ok(())
}

#[test]
fn a_concurrent_snapshot_equals_a_serial_one() -> Result<(), Box<dyn std::error::Error>> {
  let (root, store, plan) = shared_store()?;
  let cancel = the_store::Cancel::new();

  let serial = the_store::io::pool(the_store::io::Lane::Call)
    .install(|| snapshot_of(store, plan, &root.path().join("serial.html"), &cancel))?;
  let concurrent = snapshot_of(store, plan, &root.path().join("concurrent.html"), &cancel)?;

  // The first runs' requests slowed: the runs after them finish first, and the answers are merged by index all the
  // same.
  let first: Vec<String> = serial.runs.iter().take(2).cloned().collect();
  *crate::locked(&super::collect::tests::DELAYED) = first;
  let delayed = snapshot_of(store, plan, &root.path().join("delayed.html"), &cancel);
  crate::locked(&super::collect::tests::DELAYED).clear();
  let delayed = delayed?;

  assert_eq!(serial.runs.len() as u64, SNAPSHOT_RUNS);
  assert_eq!((concurrent.key, concurrent.answers), (serial.key, serial.answers));
  assert_eq!((delayed.key, delayed.answers), (serial.key, serial.answers));
  assert_eq!(
    std::fs::read(root.path().join("delayed.html"))?,
    std::fs::read(root.path().join("serial.html"))?,
    "byte for byte"
  );

  Ok(())
}

#[test]
fn a_cancelled_snapshot_keeps_nothing() -> Result<(), Box<dyn std::error::Error>> {
  // The cancel is seen before any run is read: one run is enough to reach it.
  let (root, store, plan) = planned_store(1)?;
  let out = root.path().join("cancelled.html");
  let cancel = the_store::Cancel::new();
  cancel.cancel();

  let cancelled = snapshot_of(&store, &plan, &out, &cancel);
  let kept = store
    .scan()?
    .0
    .iter()
    .filter(|manifest| manifest.recipe.kind == super::KIND)
    .count();

  assert!(
    matches!(cancelled, Err(crate::error::DashError::Cancelled)),
    "{cancelled:?}"
  );
  assert!(!out.exists());
  assert_eq!(kept, 0, "no snapshot published");

  Ok(())
}
