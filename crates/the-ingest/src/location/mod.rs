//! Where a dataset's source and its reference digests live when nobody names them.
//!
//! An environment variable names a root holding one folder per dataset id: [`DATA_ENV`] for sources,
//! [`PARITY_ENV`] for reference digests. It must be absolute. When set it wins even if the folder is missing, so the
//! error that follows names what the user asked for. When it is unset (or empty), the workspace's `res/data/<id>`
//! and `res/parity/<id>` are used, beside the store.
//!
//! # Examples
//!
//! ```
//! use the_ingest::{IngestError, source_dir};
//!
//! // Inside a workspace (or with THE_DATA set), a dataset's source folder is named by its id; elsewhere the error says
//! // what to set.
//! match source_dir("alice-eeg") {
//!   Ok(dir) => assert!(dir.ends_with("alice-eeg")),
//!   Err(error) => assert!(matches!(error, IngestError::NoDefault { .. } | IngestError::RelativeEnv { .. })),
//! }
//! ```

use std::ffi::OsString;
use std::path::PathBuf;

use the_store::workspace_res;

use the_adapter::IngestError;

/// The environment variable naming the data root; it must be absolute.
///
/// The data root is the folder holding one folder per dataset id (`alice-eeg/`, ...).
pub const DATA_ENV: &str = "THE_DATA";

/// The environment variable naming the root of the reference-digest folders; it must be absolute.
///
/// The root holds one folder per dataset id, written by that dataset's independent reader.
pub const PARITY_ENV: &str = "THE_PARITY";

/// The data root inside the workspace's `res/`.
pub(crate) const DATA_DIR: &str = "data";

/// The reference-digest root inside the workspace's `res/`.
pub(crate) const PARITY_DIR: &str = "parity";

/// One kind of per-dataset folder: what it holds, the variable naming its root, and its root under `res/`.
#[derive(Debug, Clone, Copy)]
struct Place {
  /// What the folder holds, for an error ("dataset source").
  what: &'static str,
  /// The environment variable naming the root.
  var: &'static str,
  /// The root's name inside the workspace's `res/`.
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

/// The source folder of dataset `dataset` when none is given.
///
/// It is `$THE_DATA/<dataset>`, else `res/data/<dataset>` in the workspace, which must exist. `dataset` is the
/// dataset's id, which is also the folder's name.
///
/// # Errors
///
/// [`IngestError::NoDefault`] if the variable is unset and the folder under the workspace's `res/` is missing (or there
/// is no workspace), [`IngestError::RelativeEnv`] if the variable is relative, or [`IngestError::Store`] if the current
/// directory cannot be read.
///
/// # Examples
///
/// ```
/// use the_ingest::{IngestError, default_source};
///
/// // A dataset nobody has put anywhere: no folder, so a named error, never a made-up path (unless THE_DATA is set).
/// match default_source("no-such-dataset") {
///   Ok(dir) => assert!(dir.ends_with("no-such-dataset") && the_store::env_var("THE_DATA").is_some()),
///   Err(error) => assert!(matches!(error, IngestError::NoDefault { .. } | IngestError::RelativeEnv { .. })),
/// }
/// ```
pub fn default_source(dataset: &str) -> Result<PathBuf, IngestError> {
  locate(SOURCES, dataset, true, the_store::env_var(DATA_ENV), workspace_res)
}

/// Where dataset `dataset`'s source goes when it is fetched: as [`default_source`], but the folder need not exist yet.
///
/// # Errors
///
/// [`IngestError::NoDefault`] outside a workspace with the variable unset, [`IngestError::RelativeEnv`] if the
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
  locate(SOURCES, dataset, false, the_store::env_var(DATA_ENV), workspace_res)
}

/// The reference-digest folder of dataset `dataset` when none is given.
///
/// It is `$THE_PARITY/<dataset>`, else `res/parity/<dataset>` in the workspace, which must exist. `dataset` is the
/// dataset's id, which is also the folder's name.
///
/// # Errors
///
/// [`IngestError::NoDefault`] if the variable is unset and the folder under the workspace's `res/` is missing (or there
/// is no workspace), [`IngestError::RelativeEnv`] if the variable is relative, or [`IngestError::Store`] if the current
/// directory cannot be read.
///
/// # Examples
///
/// ```
/// use the_ingest::{IngestError, default_parity};
///
/// match default_parity("no-such-dataset") {
///   Ok(dir) => assert!(dir.ends_with("no-such-dataset") && the_store::env_var("THE_PARITY").is_some()),
///   Err(error) => assert!(matches!(error, IngestError::NoDefault { .. } | IngestError::RelativeEnv { .. })),
/// }
/// ```
pub fn default_parity(dataset: &str) -> Result<PathBuf, IngestError> {
  locate(REFERENCES, dataset, true, the_store::env_var(PARITY_ENV), workspace_res)
}

// An explicitly set variable wins even if its folder is missing, so the later error names what the user asked for;
// the workspace is only looked for when the variable is unset, so a set variable works outside any workspace.
/// Dataset `dataset`'s folder of kind `place`: under the variable's root if set, else under the workspace's `res/`.
///
/// # Arguments
///
/// * `place` - which kind of folder, and the variable and `res/` root that name it.
/// * `dataset` - the dataset id, the folder's name under either root.
/// * `exists` - whether the folder under the workspace's `res/` must already be a directory (a fetch target need not
///   be).
/// * `value` - the variable's value, from [`the_store::env_var`] (which already counts an empty value as unset).
/// * `res` - finds the workspace's `res/` (`None` outside a workspace); called only when the variable is unset.
///
/// # Errors
///
/// [`IngestError::RelativeEnv`] if `value` is relative, [`IngestError::NoDefault`] if the folder under the
/// workspace's `res/` is missing (when `exists`) or there is no workspace, or whatever `res` returns.
fn locate(
  place: Place,
  dataset: &str,
  exists: bool,
  value: Option<OsString>,
  res: impl FnOnce() -> Result<Option<PathBuf>, the_store::StoreError>,
) -> Result<PathBuf, IngestError> {
  if let Some(root) = value.map(PathBuf::from) {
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
mod tests;
