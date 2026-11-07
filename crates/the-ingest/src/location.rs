//! Where a dataset's source and its reference digests live when nobody names them.
//!
//! An environment variable names a root holding one folder per dataset id: [`DATA_ENV`] for sources,
//! [`PARITY_ENV`] for reference digests. It must be absolute, and when set it wins even if the folder is missing, so
//! the error that follows names what the user asked for. Unset (or empty), the checkout's `res/data/<id>` and
//! `res/parity/<id>` are used, beside the store.
//!
//! # Examples
//!
//! ```
//! use the_ingest::{IngestError, source_dir};
//!
//! // Inside a checkout (or with THE_DATA set), a dataset's source folder is named by its id; elsewhere the error says
//! // what to set.
//! match source_dir("alice-eeg") {
//!   Ok(dir) => assert!(dir.ends_with("alice-eeg")),
//!   Err(error) => assert!(matches!(error, IngestError::NoDefault { .. } | IngestError::RelativeEnv { .. })),
//! }
//! ```

use std::env;
use std::ffi::OsString;
use std::path::PathBuf;

use the_store::checkout_res;

use the_adapter::IngestError;

/// The environment variable naming the data root, the folder holding one folder per dataset id (`alice-eeg/`, ...);
/// it must be absolute.
pub const DATA_ENV: &str = "THE_DATA";

/// The environment variable naming the root of the reference-digest folders (one per dataset id, written by each
/// dataset's independent reader); it must be absolute.
pub const PARITY_ENV: &str = "THE_PARITY";

/// The data root inside the checkout's `res/`.
pub(crate) const DATA_DIR: &str = "data";

/// The reference-digest root inside the checkout's `res/`.
pub(crate) const PARITY_DIR: &str = "parity";

/// One kind of per-dataset folder: what it holds, the variable naming its root, and its root under `res/`.
#[derive(Debug, Clone, Copy)]
struct Place {
  /// What the folder holds, for an error ("dataset source").
  what: &'static str,
  /// The environment variable naming the root.
  var: &'static str,
  /// The root's name inside the checkout's `res/`.
  under_res: &'static str,
}

/// Where dataset sources live.
const SOURCES: Place = Place {
  what: "dataset source",
  var: DATA_ENV,
  under_res: DATA_DIR,
};

/// Where reference digests live.
const REFERENCES: Place = Place {
  what: "reference digest",
  var: PARITY_ENV,
  under_res: PARITY_DIR,
};

/// The source folder of dataset `dataset` when none is given: `$THE_DATA/<dataset>`, else `res/data/<dataset>` in the
/// checkout, which must exist.
///
/// # Arguments
///
/// * `dataset` - the dataset id, the folder's name (`zuco1`).
///
/// # Errors
///
/// [`IngestError::NoDefault`] if the variable is unset and the checkout's folder is missing (or there is no
/// checkout), [`IngestError::RelativeEnv`] if the variable is relative, or [`IngestError::Store`] if the current
/// directory cannot be read.
///
/// # Examples
///
/// ```
/// use the_ingest::{IngestError, default_source};
///
/// // A dataset nobody has put anywhere: no folder, so a named error, never a made-up path (unless THE_DATA is set).
/// match default_source("no-such-dataset") {
///   Ok(dir) => assert!(dir.ends_with("no-such-dataset") && std::env::var_os("THE_DATA").is_some()),
///   Err(error) => assert!(matches!(error, IngestError::NoDefault { .. } | IngestError::RelativeEnv { .. })),
/// }
/// ```
pub fn default_source(dataset: &str) -> Result<PathBuf, IngestError> {
  locate(SOURCES, dataset, true, env::var_os(DATA_ENV), checkout_res)
}

/// Where dataset `dataset`'s source goes when it is fetched: as [`default_source`], but the folder need not exist yet.
///
/// # Arguments
///
/// * `dataset` - the dataset id, the folder's name.
///
/// # Errors
///
/// [`IngestError::NoDefault`] outside a checkout with the variable unset, [`IngestError::RelativeEnv`] if the
/// variable is relative, or [`IngestError::Store`] if the current directory cannot be read.
///
/// # Examples
///
/// ```
/// use the_ingest::source_dir;
///
/// if let Ok(dir) = source_dir("alice-eeg") {
///   assert_eq!(dir.file_name().and_then(|name| name.to_str()), Some("alice-eeg"));
/// }
/// ```
pub fn source_dir(dataset: &str) -> Result<PathBuf, IngestError> {
  locate(SOURCES, dataset, false, env::var_os(DATA_ENV), checkout_res)
}

/// The reference-digest folder of dataset `dataset` when none is given: `$THE_PARITY/<dataset>`, else
/// `res/parity/<dataset>` in the checkout, which must exist.
///
/// # Arguments
///
/// * `dataset` - the dataset id, the folder's name.
///
/// # Errors
///
/// [`IngestError::NoDefault`] if the variable is unset and the checkout's folder is missing (or there is no
/// checkout), [`IngestError::RelativeEnv`] if the variable is relative, or [`IngestError::Store`] if the current
/// directory cannot be read.
///
/// # Examples
///
/// ```
/// use the_ingest::{IngestError, default_parity};
///
/// match default_parity("no-such-dataset") {
///   Ok(dir) => assert!(dir.ends_with("no-such-dataset") && std::env::var_os("THE_PARITY").is_some()),
///   Err(error) => assert!(matches!(error, IngestError::NoDefault { .. } | IngestError::RelativeEnv { .. })),
/// }
/// ```
pub fn default_parity(dataset: &str) -> Result<PathBuf, IngestError> {
  locate(REFERENCES, dataset, true, env::var_os(PARITY_ENV), checkout_res)
}

// An explicitly set variable wins even if its folder is missing, so the later error names what the user asked for;
// the checkout is only looked for when the variable is unset, so a set variable works outside any checkout.
/// Dataset `dataset`'s folder of kind `place`: under the variable's root if set, else under the checkout's `res/`.
///
/// # Arguments
///
/// * `place` - which kind of folder, and the variable and `res/` root that name it.
/// * `dataset` - the dataset id, the folder's name under either root.
/// * `exists` - whether the checkout's folder must already be a directory (a fetch target need not be).
/// * `value` - the variable's value, if set; an empty value counts as unset.
/// * `res` - finds the checkout's `res/` (`None` outside a checkout); called only when the variable is unset.
///
/// # Errors
///
/// [`IngestError::RelativeEnv`] if `value` is relative, [`IngestError::NoDefault`] if the checkout's folder is
/// missing (when `exists`) or there is no checkout, or whatever `res` returns.
fn locate(
  place: Place,
  dataset: &str,
  exists: bool,
  value: Option<OsString>,
  res: impl FnOnce() -> Result<Option<PathBuf>, the_store::StoreError>,
) -> Result<PathBuf, IngestError> {
  if let Some(root) = value.filter(|value| !value.is_empty()).map(PathBuf::from) {
    // A relative value would name a different folder in every directory the variable follows the user into.
    if root.is_relative() {
      return Err(IngestError::RelativeEnv {
        var: place.var,
        path: root,
      });
    }

    return Ok(root.join(dataset));
  }

  let tried = res()?.map(|res| res.join(place.under_res).join(dataset));
  match tried {
    Some(dir) if !exists || dir.is_dir() => Ok(dir),
    tried => Err(IngestError::NoDefault {
      what: place.what,
      var: place.var,
      tried,
    }),
  }
}

#[cfg(test)]
mod tests {
  use std::path::Path;

  use super::*;

  type TestResult = Result<(), Box<dyn std::error::Error>>;

  /// A `res` finder that must not be called.
  fn unreachable_res() -> Result<Option<PathBuf>, the_store::StoreError> {
    Err(the_store::StoreError::Cancelled)
  }

  #[test]
  fn an_absolute_variable_names_the_dataset_folder_even_if_missing_without_looking_for_a_checkout() -> TestResult {
    let named = locate(SOURCES, "some-set", true, Some("/named/data".into()), unreachable_res)?;
    assert_eq!(named, PathBuf::from("/named/data/some-set"));

    let parity = locate(
      REFERENCES,
      "some-set",
      false,
      Some("/named/parity".into()),
      unreachable_res,
    )?;
    assert_eq!(parity, PathBuf::from("/named/parity/some-set"));
    Ok(())
  }

  #[test]
  fn a_relative_variable_is_refused_naming_the_variable_and_its_value() {
    for exists in [true, false] {
      let refused = locate(REFERENCES, "x", exists, Some("res/parity".into()), unreachable_res);
      assert!(
        matches!(&refused, Err(IngestError::RelativeEnv { var: PARITY_ENV, path }) if path == Path::new("res/parity")),
        "{refused:?}"
      );
    }
  }

  #[test]
  fn an_empty_variable_counts_as_unset() -> TestResult {
    let res = tempfile::tempdir()?;
    let found = locate(SOURCES, "some-set", false, Some(OsString::new()), || {
      Ok(Some(res.path().to_owned()))
    })?;
    assert_eq!(found, res.path().join("data/some-set"));
    Ok(())
  }

  #[test]
  fn the_checkout_folder_is_used_when_it_exists_or_when_it_need_not() -> TestResult {
    let res = tempfile::tempdir()?;
    let checkout = || Ok(Some(res.path().to_owned()));
    let folder = res.path().join("parity/some-set");

    let missing = locate(REFERENCES, "some-set", true, None, checkout);
    assert!(
      matches!(&missing, Err(IngestError::NoDefault { what: "reference digest", var: PARITY_ENV, tried: Some(dir) }) if *dir == folder),
      "{missing:?}"
    );
    assert_eq!(locate(REFERENCES, "some-set", false, None, checkout)?, folder);

    std::fs::create_dir_all(&folder)?;
    assert_eq!(locate(REFERENCES, "some-set", true, None, checkout)?, folder);
    Ok(())
  }

  #[test]
  fn a_file_where_the_checkout_folder_should_be_is_not_a_source_folder() -> TestResult {
    let res = tempfile::tempdir()?;
    std::fs::create_dir_all(res.path().join("data"))?;
    std::fs::write(res.path().join("data/some-set"), b"not a folder")?;

    let found = locate(SOURCES, "some-set", true, None, || Ok(Some(res.path().to_owned())));
    assert!(matches!(found, Err(IngestError::NoDefault { .. })), "{found:?}");
    Ok(())
  }

  #[test]
  fn outside_a_checkout_with_the_variable_unset_the_error_names_the_variable_and_no_folder() {
    for exists in [true, false] {
      let outside = locate(SOURCES, "some-set", exists, None, || Ok(None));
      assert!(
        matches!(
          outside,
          Err(IngestError::NoDefault {
            what: "dataset source",
            var: DATA_ENV,
            tried: None
          })
        ),
        "{outside:?}"
      );
    }
  }

  #[test]
  fn each_public_finder_names_its_own_variable_folder_and_existence_rule() {
    // What the finders return depends on the variables; with either set, `locate`'s own tests above cover the case.
    if env::var_os(DATA_ENV).is_some_and(|v| !v.is_empty()) || env::var_os(PARITY_ENV).is_some_and(|v| !v.is_empty()) {
      return;
    }
    let id = "no-such-dataset-anywhere";

    for (found, what, var, under) in [
      (default_source(id), "dataset source", DATA_ENV, DATA_DIR),
      (default_parity(id), "reference digest", PARITY_ENV, PARITY_DIR),
    ] {
      match found {
        Err(IngestError::NoDefault {
          what: named,
          var: told,
          tried,
        }) => {
          assert_eq!((named, told), (what, var));
          assert!(tried.is_none_or(|dir| dir.ends_with(Path::new(under).join(id))));
        }
        other => panic!("a folder that does not exist must not be found: {other:?}"),
      }
    }

    // A fetch target need not exist yet: inside a checkout it is named, outside one the error says what to set.
    match source_dir(id) {
      Ok(dir) => assert!(dir.ends_with(Path::new(DATA_DIR).join(id)) && !dir.exists(), "{dir:?}"),
      Err(IngestError::NoDefault {
        var: DATA_ENV,
        tried: None,
        ..
      }) => {}
      Err(other) => panic!("expected the folder or the variable named, got {other:?}"),
    }
  }

  #[test]
  fn a_failure_to_find_the_checkout_is_the_store_error() {
    let failed = locate(SOURCES, "some-set", true, None, unreachable_res);
    assert!(matches!(failed, Err(IngestError::Store(_))), "{failed:?}");
  }
}
