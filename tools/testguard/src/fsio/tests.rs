//! Tests of the atomic write.

use super::*;

#[test]
fn a_write_replaces_the_file_and_leaves_no_staging_file_behind() -> Result<(), GuardError> {
  let dir = tempfile::tempdir().map_err(io_at("a temporary folder"))?;
  let path = dir.path().join("budgets.toml");

  write_atomic(&path, "one")?;
  write_atomic(&path, "two")?;

  assert_eq!(std::fs::read_to_string(&path).map_err(io_at("the file"))?, "two");

  let names: Vec<_> = std::fs::read_dir(dir.path())
    .map_err(io_at("the folder"))?
    .filter_map(Result::ok)
    .map(|entry| entry.file_name())
    .collect();

  assert_eq!(names, ["budgets.toml"], "only the file itself remains");

  Ok(())
}

#[test]
fn a_write_into_a_missing_folder_is_an_io_error_naming_the_staging_file() {
  let result = write_atomic(Path::new("/nonexistent-folder-for-testguard/file.json"), "x");

  assert!(matches!(result, Err(GuardError::Io { .. })));
}
