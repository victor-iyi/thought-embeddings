//! The local area of a store: `Store::local` is inside the root, `keys`, `scan`, `push` and garbage collection never
//! look inside it, sizes appear in the status, and `pins_with_prefix` equals a filtered `pins`.

mod common;

use std::fs;
use std::path::Path;

use common::{COLLECT_ALL, TestResult, age, named, object_dir, writes};
use the_store::{Determinism, DirTier, Key, Store, StoreError, Tier};

#[test]
fn a_local_area_is_a_folder_inside_the_root_made_on_first_use() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  assert!(!root.path().join("local").exists(), "opening a store makes no area");

  let live = store.local("live")?;

  assert_eq!(live, root.path().join("local").join("live"));
  assert!(live.is_dir() && live.is_absolute() && live.starts_with(store.root()));

  fs::write(live.join("journal.jsonl"), "{}\n")?;

  assert_eq!(store.local("live")?, live, "asked again: the same folder");
  assert_eq!(
    fs::read(live.join("journal.jsonl"))?,
    b"{}\n",
    "and nothing in it is touched"
  );

  Ok(())
}

#[test]
fn an_area_name_must_be_one_lowercase_word() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  for refused in [
    "",
    "Live",
    "two words",
    "a/b",
    "..",
    ".",
    "live1",
    "live-runs",
    "/abs",
    "a\\b",
  ] {
    assert!(
      matches!(store.local(refused), Err(StoreError::InvalidPath(name)) if name == refused),
      "{refused:?}"
    );
  }

  assert!(!root.path().join("local").exists(), "a refused name makes nothing");

  for accepted in ["live", "compute", "downloads"] {
    assert!(store.local(accepted)?.is_dir());
  }

  Ok(())
}

#[test]
fn listings_pushes_and_collection_never_look_inside_an_area() -> TestResult {
  let work = tempfile::tempdir()?;
  let (root, elsewhere, drive) = (
    work.path().join("store"),
    work.path().join("elsewhere"),
    work.path().join("drive"),
  );
  fs::create_dir(&drive)?;

  let store = Store::open(&root)?;
  let (published, _) = store.get_or_create(&named("areas.published")?, Determinism::Exact, writes("kept"))?;

  // An area that looks like a store from the inside: a whole artifact laid out as `objects/` lays it out, and a
  // staging-like folder named after a key and old enough for any sweep. None of it may be seen as the store's.
  let (foreign, _) =
    Store::open(&elsewhere)?.get_or_create(&named("areas.foreign")?, Determinism::Exact, writes("x"))?;
  let live = store.local("live")?;
  let copied = object_dir(&live, &foreign.key());
  fs::create_dir_all(&copied)?;

  for entry in fs::read_dir(&foreign.dir)? {
    let entry = entry?;
    fs::copy(entry.path(), copied.join(entry.file_name()))?;
  }

  let downloads = store.local("downloads")?;
  let partial = downloads.join(format!("{}-1-2-3", foreign.key()));
  fs::create_dir(&partial)?;
  fs::write(partial.join("part.bin"), [9_u8; 100])?;
  age(&partial, 48)?;

  let before = snapshot(&root.join("local"))?;

  assert_eq!(store.keys()?, [published.key()]);
  assert_eq!(store.resolve(&foreign.key().to_hex()[..8])?, Vec::<Key>::new());

  let (manifests, unreadable) = store.scan()?;
  assert_eq!((manifests.len(), unreadable.len()), (1, 0));

  let tier = DirTier::open(&drive)?;
  assert_eq!(
    store.clone().with_remote(tier.clone()).push()?,
    1,
    "only the store's own artifact"
  );
  assert!(tier.has(&published.key())? && !tier.has(&foreign.key())?);

  let report = store.gc(COLLECT_ALL)?;
  assert_eq!(report.unreachable, [published.key()]);
  assert_eq!((report.stale_staging, report.old_quarantine), (0, 0));
  assert_eq!(store.keys()?, Vec::<Key>::new());

  assert_eq!(
    snapshot(&root.join("local"))?,
    before,
    "every file of every area is as it was"
  );

  Ok(())
}

#[test]
fn the_status_reports_the_bytes_each_area_holds() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  assert!(store.status()?.local.is_empty(), "no area used yet");

  let live = store.local("live")?;
  fs::write(live.join("a.jsonl"), [0_u8; 10])?;
  fs::create_dir_all(live.join("nested/deeper"))?;
  fs::write(live.join("nested/deeper/b.bin"), [0_u8; 32])?;

  let compute = store.local("compute")?;
  store.local("downloads")?;

  fs::write(compute.join("tuning.json"), [0_u8; 7])?;
  fs::write(root.path().join("local").join("stray.txt"), [0_u8; 1000])?;

  let status = store.status()?;
  let local: Vec<(&str, u64)> = status
    .local
    .iter()
    .map(|(name, bytes)| (name.as_str(), *bytes))
    .collect();

  assert_eq!(local, [("compute", 7), ("downloads", 0), ("live", 42)]);
  assert_eq!(
    (status.artifacts, status.bytes),
    (0, 0),
    "an area's bytes are not an artifact's"
  );

  Ok(())
}

#[test]
fn pins_with_a_prefix_equal_the_pins_filtered_by_that_prefix() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let names = [
    "run.a.head",
    "run.a.record",
    "run.b.head",
    "runs",
    "dataset.zz",
    "r",
    "view.x",
  ];

  for (n, name) in names.iter().enumerate() {
    store.pin(name, &named(&format!("areas.pin.{n}"))?.key())?;
  }

  // A pin that holds no key is skipped by both.
  fs::write(root.path().join("pins").join("run.broken"), "not a key")?;

  let all = store.pins()?;
  let mut prefixes: Vec<String> = names
    .iter()
    .flat_map(|name| (0..=name.len()).map(|end| name[..end].to_owned()))
    .collect();
  prefixes.extend(["x".to_owned(), "run.c".to_owned(), "RUN".to_owned()]);

  for prefix in prefixes {
    let filtered: Vec<(String, Key)> = all
      .iter()
      .filter(|(name, _)| name.starts_with(&prefix))
      .cloned()
      .collect();

    assert_eq!(store.pins_with_prefix(&prefix)?, filtered, "{prefix:?}");
  }

  Ok(())
}

/// Every file under `dir` with its bytes, sorted by path.
fn snapshot(dir: &Path) -> Result<Vec<(String, Vec<u8>)>, std::io::Error> {
  let mut files = Vec::new();
  let mut stack = vec![dir.to_owned()];

  while let Some(folder) = stack.pop() {
    for entry in fs::read_dir(&folder)? {
      let path = entry?.path();

      if path.is_dir() {
        stack.push(path);
      } else {
        files.push((
          path
            .strip_prefix(dir)
            .map_or_else(|_| String::new(), |p| p.display().to_string()),
          fs::read(&path)?,
        ));
      }
    }
  }

  files.sort();

  Ok(files)
}
