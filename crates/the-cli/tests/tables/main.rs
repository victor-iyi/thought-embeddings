//! The workspace's two TOML files stay consistent: `datasets/registry.toml` ([`registry`](mod@registry)) and
//! `experiments/catalog.toml` ([`catalog`]).
//!
//! Both are tested in this one binary, so the readers below serve both and every one of them is used.

mod catalog;
mod registry;

use toml::{Table, Value};

/// What each test returns: its first error fails it.
pub type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The dataset registry, parsed.
///
/// # Errors
///
/// An error if the file cannot be read or is not TOML.
pub fn registry() -> Result<Table, Box<dyn std::error::Error>> {
  read("datasets/registry.toml")
}

/// The experiment catalogue, parsed.
///
/// # Errors
///
/// An error if the file cannot be read or is not TOML.
pub fn catalogue() -> Result<Table, Box<dyn std::error::Error>> {
  read("experiments/catalog.toml")
}

/// The workspace root, two folders above this crate.
#[must_use]
pub fn workspace() -> std::path::PathBuf {
  std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The TOML file at `path`, a path from the workspace root.
fn read(path: &str) -> Result<Table, Box<dyn std::error::Error>> {
  Ok(std::fs::read_to_string(workspace().join(path))?.parse()?)
}

/// The string `key` holds in `table`; `None` if it is missing, not a string, or blank.
pub fn text<'a>(table: &'a Table, key: &str) -> Option<&'a str> {
  table
    .get(key)
    .and_then(Value::as_str)
    .filter(|value| !value.trim().is_empty())
}

/// Every string of the array `key` holds in `table`; none if it is missing.
pub fn strings<'a>(table: &'a Table, key: &str) -> Vec<&'a str> {
  table
    .get(key)
    .and_then(Value::as_array)
    .into_iter()
    .flatten()
    .filter_map(Value::as_str)
    .collect()
}

/// Every table of the array `key` holds in `table`; none if it is missing.
pub fn tables<'a>(table: &'a Table, key: &str) -> Vec<&'a Table> {
  table
    .get(key)
    .and_then(Value::as_array)
    .into_iter()
    .flatten()
    .filter_map(Value::as_table)
    .collect()
}
