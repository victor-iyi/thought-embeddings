//! Mapped artifacts: a mapped file equals its bytes, and unsafe paths are refused as `Artifact::path` refuses them.

mod common;

use std::fs;

use common::{COLLECT_ALL, TestResult, named};
use the_store::{Determinism, Store};

/// The bytes of a file of `len` bytes that are not all the same, so an offset error shows.
fn pattern(len: usize) -> Vec<u8> {
  (0..len).map(|n| u8::try_from(n % 251).unwrap_or(0)).collect()
}

#[test]
fn a_mapped_artifact_file_equals_its_bytes() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let files = [
    ("weights.bin", pattern(3 << 20)),
    ("nested/deep/config.json", b"{}".to_vec()),
    ("empty.bin", Vec::new()),
  ];

  let (artifact, _) = store.get_or_create(&named("map.files")?, Determinism::Exact, |dir| {
    for (path, bytes) in &files {
      let path = dir.join(path);

      if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
      }

      fs::write(path, bytes)?;
    }

    Ok(())
  })?;

  for (path, bytes) in &files {
    let mapped = artifact.map(path)?;

    assert_eq!(&*mapped, bytes.as_slice(), "{path}");
    assert_eq!(mapped.as_ref(), fs::read(artifact.path(path)?)?, "{path}");
  }

  Ok(())
}

#[test]
fn unsafe_paths_are_refused_as_artifact_path_refuses_them() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (artifact, _) = store.get_or_create(&named("map.refused")?, Determinism::Exact, |dir| {
    Ok(fs::write(dir.join("a.bin"), b"a")?)
  })?;

  let refused = [
    "../a.bin",
    "/etc/hosts",
    "a/../a.bin",
    "./a.bin",
    "a\\b",
    "",
    "manifest.json",
    ".DS_Store",
    "dir/._a.bin",
    "Thumbs.db",
  ];

  for path in refused {
    let by_path = artifact.path(path).map(|_| ()).map_err(|error| error.to_string());
    let by_map = artifact.map(path).map(|_| ()).map_err(|error| error.to_string());

    assert!(by_path.is_err(), "{path:?} is refused by `path`");
    assert_eq!(by_map, by_path, "{path:?}");
  }

  // A safe name the artifact does not hold: `path` hands back where it would be, and there is nothing to map.
  assert!(artifact.path("absent.bin").is_ok());
  assert!(matches!(
    artifact.map("absent.bin"),
    Err(the_store::StoreError::Io { .. })
  ));

  Ok(())
}

#[test]
fn a_map_outlives_the_artifact_being_set_aside_and_collected() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let bytes = pattern(1 << 20);

  let (artifact, _) = store.get_or_create(&named("map.outlives")?, Determinism::Recipe, |dir| {
    Ok(fs::write(dir.join("w.bin"), &bytes)?)
  })?;

  let mapped = artifact.map("w.bin")?;

  assert!(store.set_aside(&artifact.key(), &artifact.manifest.output)?);
  store.gc(COLLECT_ALL)?;

  assert_eq!(
    fs::read_dir(root.path().join("quarantine"))?.count(),
    0,
    "the copy is gone from disk"
  );
  assert_eq!(&*mapped, bytes.as_slice(), "and the map still reads it");

  Ok(())
}
