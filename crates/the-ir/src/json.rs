//! The two JSON files of the IR, a recording's description and a dataset's index, read and written one way.

use std::fs;
use std::path::Path;

use serde::Serialize;
use serde::de::DeserializeOwned;
use the_store::FileEntry;

use crate::error::IrError;

/// Writes `value` as pretty JSON with a final newline to `dir/name`, and returns the file's entry.
///
/// The entry is hashed from the bytes in memory, so a store that is handed it does not read the file back.
///
/// # Errors
///
/// [`IrError::Json`] if `value` cannot be serialised, and [`IrError::Store`] if the file cannot be written.
pub(crate) fn write_json(dir: &Path, name: &str, value: &impl Serialize) -> Result<FileEntry, IrError> {
  let mut text = serde_json::to_vec_pretty(value).map_err(|source| IrError::Json {
    path: dir.join(name),
    source,
  })?;

  text.push(b'\n');

  Ok(the_store::write_file(dir, name, &text)?)
}

/// Reads `dir/name` as JSON.
///
/// # Errors
///
/// [`IrError::Io`] if the file cannot be read, and [`IrError::Json`] if it does not parse as `T`.
pub(crate) fn read_json<T: DeserializeOwned>(dir: &Path, name: &str) -> Result<T, IrError> {
  let path = dir.join(name);
  let text = fs::read(&path).map_err(|source| IrError::io(&path, source))?;

  serde_json::from_slice(&text).map_err(|source| IrError::Json { path, source })
}

#[cfg(test)]
mod tests {
  use the_store::Key;

  use super::*;

  #[test]
  fn a_written_file_reads_back_and_its_entry_is_the_hash_of_its_bytes() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let value = serde_json::json!({ "name": "eeg", "rows": [1, 2, 3] });
    let entry = write_json(dir.path(), "value.json", &value)?;
    let bytes = fs::read(dir.path().join("value.json"))?;

    assert_eq!(entry.path, "value.json");
    assert_eq!(entry.bytes, bytes.len() as u64);
    assert_eq!(entry.blake3, Key::from(blake3::hash(&bytes)));
    assert_eq!(bytes.last(), Some(&b'\n'), "the file ends with a newline");
    assert_eq!(read_json::<serde_json::Value>(dir.path(), "value.json")?, value);

    Ok(())
  }

  #[test]
  fn a_missing_file_and_a_malformed_one_fail_differently() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;

    assert!(matches!(
      read_json::<u32>(dir.path(), "absent.json"),
      Err(IrError::Io { .. })
    ));

    fs::write(dir.path().join("bad.json"), "{ not json")?;

    assert!(matches!(
      read_json::<u32>(dir.path(), "bad.json"),
      Err(IrError::Json { .. })
    ));

    Ok(())
  }
}
