//! The workspace's `.env` file: defaults for the `THE_*` variables that the shell did not set.
//!
//! A variable the process already holds (non-empty) always wins, so `.env` only fills gaps and every existing default
//! (the workspace's `res/`) still applies to what it leaves unset. Only `THE_*` names leave the file ([`read`]), so a
//! dependency's own variable (`NO_COLOR`, `RAYON_NUM_THREADS`) belongs in the shell. The `the` binary never writes the
//! file into its environment ([`load`]); the Python package sets `os.environ` from [`values`]. The file is found where
//! the store is: at the root of the thought-embeddings workspace enclosing the current directory, the executable or the
//! registered
//! [`anchor`](the_store::anchor). A non-empty [`NO_DOTENV_ENV`] turns the file off, so a test sees only the
//! environment it builds.
//!
//! ```
//! let workspace = tempfile::tempdir()?;
//! let file = workspace.path().join(the::dotenv::DOTENV_FILE);
//! std::fs::write(&file, "# where the corpus lives\nTHE_DATA=\"/Volumes/Data/the\"\n")?;
//!
//! let values = the::dotenv::read(&file)?;
//! assert_eq!(values, [("THE_DATA".to_owned(), "/Volumes/Data/the".to_owned())]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::env;
use std::path::{Path, PathBuf};

use the_store::{StoreError, workspace_res};

/// The file's name, at the workspace root; git ignores it.
pub const DOTENV_FILE: &str = ".env";

/// Set to anything but the empty string, turns the `.env` file off.
pub const NO_DOTENV_ENV: &str = "THE_NO_DOTENV";

// A host's environment reaches every program it starts, so the file must not reach beyond the names `the` reads.
/// The prefix of every name [`read`] takes from the file.
const PREFIX: &str = "THE_";

/// Why the `.env` file could not be found or read.
#[derive(Debug, thiserror::Error)]
pub enum DotenvError {
  /// The workspace could not be located (the current directory is unreadable).
  #[error("cannot locate the workspace's {DOTENV_FILE}: {0}")]
  Locate(#[from] StoreError),
  /// The file exists but cannot be read or holds a line that is not `NAME=value`.
  #[error("cannot read {path}: {source}")]
  Read {
    /// The file.
    path: PathBuf,
    /// The read or parse failure.
    #[source]
    source: dotenvy::Error,
  },
}

/// The workspace's `.env` file, if it exists and [`NO_DOTENV_ENV`] does not turn it off.
///
/// # Errors
///
/// [`DotenvError::Locate`] if the current directory cannot be read.
pub fn path() -> Result<Option<PathBuf>, DotenvError> {
  if env::var_os(NO_DOTENV_ENV).is_some_and(|value| !value.is_empty()) {
    return Ok(None);
  }

  let file = workspace_res()?
    .and_then(|res| res.parent().map(|root| root.join(DOTENV_FILE)))
    .filter(|file| file.is_file());

  Ok(file)
}

/// Every `THE_*` pair in `file` but [`NO_DOTENV_ENV`], in order, without touching the process environment.
///
/// Quotes, comments, `export` prefixes and `${NAME}` substitution follow `dotenvy`: any earlier line, prefixed or not,
/// can feed a `${NAME}`, though a `NAME` the process holds (even empty) takes precedence.
///
/// # Errors
///
/// [`DotenvError::Read`] if the file cannot be read or a line does not parse.
pub fn read(file: &Path) -> Result<Vec<(String, String)>, DotenvError> {
  let failed = |source| DotenvError::Read {
    path: file.to_path_buf(),
    source,
  };

  let pairs: Vec<(String, String)> = dotenvy::from_path_iter(file)
    .map_err(failed)?
    .collect::<Result<_, _>>()
    .map_err(failed)?;

  // The switch stays out: copied into a host's environment, it would turn the file off for every program it starts.
  let ours = |name: &str| name.starts_with(PREFIX) && name != NO_DOTENV_ENV;

  Ok(pairs.into_iter().filter(|(name, _)| ours(name)).collect())
}

/// The pairs of the workspace's `.env` (none when there is no file) for a host that sets its own environment.
///
/// # Errors
///
/// As [`path`] and [`read`].
pub fn values() -> Result<Vec<(String, String)>, DotenvError> {
  path()?.map_or_else(|| Ok(Vec::new()), |file| read(&file))
}

// Registered as defaults rather than written with `set_var`, which edition 2024 marks unsafe (it races any thread
// reading the environment): a safe lookup costs nothing, so the unsafe call would buy nothing.
/// Registers the workspace's `.env` beneath the process environment for [`the_store::env_var`]; returns the file.
///
/// Note:
///     The first registration wins, so a second call registers nothing. A host stops on its error, so `the --help`
///     also fails on a malformed file.
///
/// # Errors
///
/// As [`path`] and [`read`]; the whole file is parsed before anything is registered, so a failure registers nothing.
pub fn load() -> Result<Option<PathBuf>, DotenvError> {
  let Some(file) = path()? else {
    return Ok(None);
  };

  the_store::set_env_defaults(read(&file)?);

  Ok(Some(file))
}

#[cfg(test)]
mod tests {
  use super::*;

  type TestResult = Result<(), Box<dyn std::error::Error>>;

  #[test]
  fn quotes_comments_and_export_prefixes_are_understood() -> TestResult {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join(DOTENV_FILE);

    std::fs::write(
      &file,
      "# a comment\nexport THE_DATA='/a b/data'\n\nTHE_PARITY=\"/p\" # trailing\nTHE_EMPTY=\n",
    )?;

    assert_eq!(
      read(&file)?,
      [
        ("THE_DATA".to_owned(), "/a b/data".to_owned()),
        ("THE_PARITY".to_owned(), "/p".to_owned()),
        ("THE_EMPTY".to_owned(), String::new()),
      ]
    );

    Ok(())
  }

  #[test]
  fn a_value_can_build_on_a_variable_named_earlier_in_the_file() -> TestResult {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join(DOTENV_FILE);

    std::fs::write(
      &file,
      "THE_TEST_DOTENV_ROOT=\"/drive/My Drive/res\"\nTHE_DATA=\"${THE_TEST_DOTENV_ROOT}/data\"\n",
    )?;

    assert_eq!(
      read(&file)?,
      [
        ("THE_TEST_DOTENV_ROOT".to_owned(), "/drive/My Drive/res".to_owned()),
        ("THE_DATA".to_owned(), "/drive/My Drive/res/data".to_owned()),
      ]
    );

    Ok(())
  }

  #[test]
  fn only_prefixed_names_but_the_switch_leave_the_file_though_any_name_can_be_built_on() -> TestResult {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join(DOTENV_FILE);

    // The base's name is one no environment sets, since a variable the process holds would win the substitution.
    std::fs::write(
      &file,
      concat!(
        "DOTENV_TEST_NEVER_SET=/drive\nNO_COLOR=1\nTHE_DATA=\"${DOTENV_TEST_NEVER_SET}/data\"\n",
        "THEORY=x\nthe_lower=y\nTHE_NO_DOTENV=1\n",
      ),
    )?;

    assert_eq!(read(&file)?, [("THE_DATA".to_owned(), "/drive/data".to_owned())]);

    Ok(())
  }

  #[test]
  fn a_malformed_line_is_an_error_naming_the_file() -> TestResult {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join(DOTENV_FILE);
    std::fs::write(&file, "THE_DATA=/ok\nnot a pair\n")?;

    let error = read(&file).err().ok_or("a malformed line must fail")?;
    assert!(error.to_string().contains(DOTENV_FILE), "{error}");

    Ok(())
  }
}
