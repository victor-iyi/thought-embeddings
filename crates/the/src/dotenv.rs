//! The workspace's `.env` file: defaults for the `THE_*` variables that the shell did not set.
//!
//! - **The shell wins.** A variable the process already holds, and that is not empty, is never replaced. The file
//!   only fills gaps. What it leaves unset keeps its usual default under the workspace's `res/`.
//! - **Only `THE_*` names leave the file** ([`read`]). A dependency's own variable (`NO_COLOR`,
//!   `RAYON_NUM_THREADS`) belongs in the shell.
//! - **Where the file is.** At the root of the thought-embeddings workspace that holds the current directory, the
//!   executable or the registered [`anchor`](the_store::anchor). The store is found from the same three places.
//! - **Turning it off.** A non-empty [`NO_DOTENV_ENV`] turns the file off, so a test sees only the environment it
//!   builds.
//!
//! Hosts use the file in one of two ways. The Python package sets `os.environ` from [`values`]. The `the` binary
//! never writes the file into its environment: it calls [`load`] once, before anything reads a `THE_*` variable, and
//! then reads every one through [`the_store::env_var`]:
//!
//! ```no_run
//! // A host outside the workspace's folders says where it lives first; the `the` binary names its own crate.
//! the::store::anchor(std::path::Path::new(env!("CARGO_MANIFEST_DIR")));
//!
//! if let Some(file) = the::dotenv::load()? {
//!   println!("defaults from {}", file.display());
//! }
//!
//! // The shell's value if it set one, else the file's.
//! let data = the::store::env_var("THE_DATA");
//! # Ok::<(), the::dotenv::DotenvError>(())
//! ```
//!
//! [`read`] shows what one file holds, without registering anything.

use std::env;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use the_store::{StoreError, workspace_res};

/// The file's name, at the workspace root; git ignores it.
pub const DOTENV_FILE: &str = ".env";

/// Set to anything but the empty string, turns the `.env` file off.
pub const NO_DOTENV_ENV: &str = "THE_NO_DOTENV";

// A host's environment reaches every program it starts, so the file must not reach beyond the names `the` reads.
/// The prefix of every name [`read`] takes from the file.
const PREFIX: &str = "THE_";

/// Why the `.env` file could not be found or read.
///
/// # Examples
///
/// ```
/// use the::dotenv::DotenvError;
/// use the::store::StoreError;
///
/// let error = DotenvError::Locate(StoreError::NoWorkspace);
/// assert_eq!(error.to_string(), "cannot find the workspace's .env");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum DotenvError {
  /// The workspace could not be located (the current directory is unreadable).
  #[error("cannot find the workspace's {DOTENV_FILE}")]
  Locate(#[from] StoreError),
  /// The file exists but cannot be read or holds a line that is not `NAME=value`.
  #[error("cannot read {path}; each line must be `NAME=value`")]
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
///
/// # Examples
///
/// ```no_run
/// match the::dotenv::path()? {
///   Some(file) => println!("this workspace's defaults are in {}", file.display()),
///   None => println!("no .env here, or THE_NO_DOTENV turns it off"),
/// }
/// # Ok::<(), the::dotenv::DotenvError>(())
/// ```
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
/// Quotes, comments, `export` prefixes and `${NAME}` substitution work as in `dotenvy`. A `${NAME}` may use any
/// earlier line of the file, whatever its prefix. A `NAME` the process holds, even an empty one, is used instead of
/// the file's.
///
/// # Errors
///
/// [`DotenvError::Read`] if the file cannot be read or a line does not parse.
///
/// # Examples
///
/// ```
/// let workspace = tempfile::tempdir()?;
/// let file = workspace.path().join(the::dotenv::DOTENV_FILE);
/// std::fs::write(&file, "# where the datasets are\nexport THE_DATA=\"/data\"\nNO_COLOR=1\n")?;
///
/// // `NO_COLOR` stays in the file: only `THE_*` names leave it.
/// assert_eq!(the::dotenv::read(&file)?, [("THE_DATA".to_owned(), "/data".to_owned())]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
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
///
/// # Examples
///
/// ```no_run
/// // Every pair a host that sets its own environment (the Python package, say) takes from the file.
/// for (name, value) in the::dotenv::values()? {
///   println!("{name}={value}");
/// }
/// # Ok::<(), the::dotenv::DotenvError>(())
/// ```
pub fn values() -> Result<Vec<(String, String)>, DotenvError> {
  path()?.map_or_else(|| Ok(Vec::new()), |file| read(&file))
}

// Registered as defaults rather than written with `set_var`, which edition 2024 marks unsafe (it races any thread
// reading the environment): a safe lookup costs nothing, so the unsafe call would buy nothing.
/// Registers the workspace's `.env` beneath the process environment for [`the_store::env_var`]; returns the file.
///
/// The first successful call decides. It registers the file's pairs, or finds no file. Every later call returns the
/// same answer without reading anything again.
///
/// A host stops on the error of a malformed file, so `the --help` fails on one too.
///
/// # Errors
///
/// As [`path`] and [`read`]. The whole file is parsed before anything is registered, so a failure registers nothing
/// and a later call tries again.
///
/// # Examples
///
/// See the [module documentation](self).
pub fn load() -> Result<Option<PathBuf>, DotenvError> {
  /// What the first successful call found: the file it registered, or none.
  static LOADED: OnceLock<Option<PathBuf>> = OnceLock::new();

  if let Some(file) = LOADED.get() {
    return Ok(file.clone());
  }

  let file = path()?;

  if let Some(file) = &file {
    the_store::set_env_defaults(read(file)?);
  }

  Ok(LOADED.get_or_init(|| file).clone())
}

#[cfg(test)]
mod tests {
  use super::*;

  /// What each test returns: its first error fails it.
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
