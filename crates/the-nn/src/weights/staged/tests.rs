//! Tests of the staged save: whole or not at all, beside what the name held before.

use std::path::Path;

use serde_json::Value;
use the_store::{Key, write_file};

use super::save_staged;
use crate::error::NnError;
use crate::weights::{Saved, WeightsError};

/// A save of `weights` and `card` into the folder of `path`, as a writer returns it; with `skip_weights`, the
/// weight file is listed but never written, so putting it in place fails after the card is in.
fn written(path: &Path, weights: &[u8], card: &[u8], skip_weights: bool) -> Result<Saved, NnError> {
  let dir = path.parent().expect("a staged path has a folder");
  let name = path
    .file_name()
    .and_then(|name| name.to_str())
    .expect("a staged path names a file");
  let card_name = format!("{name}.export.json");

  let card = write_file(dir, &card_name, card)?;
  let weights = if skip_weights {
    the_store::FileEntry {
      path: name.to_owned(),
      bytes: 0,
      blake3: Key::from_bytes([0; 32]),
    }
  } else {
    write_file(dir, name, weights)?
  };

  Ok(Saved {
    files: vec![weights, card],
    digest: Key::from_bytes([0; 32]),
    sidecar: Value::Null,
  })
}

/// The names in `dir`, sorted.
fn names(dir: &Path) -> Vec<String> {
  let mut names: Vec<String> = std::fs::read_dir(dir)
    .expect("the folder reads")
    .map(|entry| {
      entry
        .expect("an entry reads")
        .file_name()
        .to_string_lossy()
        .into_owned()
    })
    .collect();
  names.sort();

  names
}

#[test]
fn a_save_replaces_the_old_files_and_leaves_no_stage() {
  let dir = tempfile::tempdir().expect("a scratch folder");
  let path = dir.path().join("w.bin");
  std::fs::write(&path, b"old").expect("the old file is written");

  save_staged(&path, |staged| written(staged, b"new", b"card", false)).expect("the save succeeds");

  assert_eq!(std::fs::read(&path).expect("the file reads"), b"new");
  assert_eq!(names(dir.path()), ["w.bin", "w.bin.export.json"], "no stage is left");
}

#[test]
fn a_failed_move_puts_every_old_file_back() {
  let dir = tempfile::tempdir().expect("a scratch folder");
  let path = dir.path().join("w.bin");
  let card = dir.path().join("w.bin.export.json");
  std::fs::write(&path, b"old").expect("the old file is written");
  std::fs::write(&card, b"old card").expect("the old card is written");

  let saved = save_staged(&path, |staged| written(staged, b"new", b"new card", true));

  assert!(
    matches!(saved, Err(NnError::Weights(WeightsError::Stage { .. }))),
    "the save fails: {saved:?}"
  );
  assert_eq!(
    std::fs::read(&path).expect("the file reads"),
    b"old",
    "the old weights stay"
  );
  assert_eq!(
    std::fs::read(&card).expect("the card reads"),
    b"old card",
    "the old card is back beside them"
  );
  assert_eq!(names(dir.path()), ["w.bin", "w.bin.export.json"], "no stage is left");
}

#[test]
fn two_saves_to_one_path_each_have_a_stage_of_their_own() {
  let dir = tempfile::tempdir().expect("a scratch folder");
  let path = dir.path().join("w.bin");

  // The inner save runs and cleans up while the outer one is still writing into its own stage.
  let outer = save_staged(&path, |staged| {
    save_staged(&path, |inner| written(inner, b"inner", b"inner card", false))?;

    written(staged, b"outer", b"outer card", false)
  });

  assert!(
    outer.is_ok(),
    "the outer save is not disturbed by the inner one: {outer:?}"
  );
  assert_eq!(std::fs::read(&path).expect("the file reads"), b"outer");
  assert_eq!(names(dir.path()), ["w.bin", "w.bin.export.json"], "no stage is left");
}
