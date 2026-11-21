//! The types of `models/registry.toml` and the pin of each entry.
//!
//! The registry is read once into [`ModelEntry`] values. A recipe names an entry, and nothing else names a model.

mod raw;
mod write;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::HubError;
use crate::source::ModelEntry;

#[cfg(feature = "net")]
pub(crate) use raw::is_commit;
pub use raw::render;
pub use write::write_entry;

/// The registry file, relative to the workspace root.
pub const REGISTRY_PATH: &str = "models/registry.toml";

/// The schema this build reads.
pub const SCHEMA: u32 = 1;

/// The workspace enclosing the working directory, the binary or the registered anchor: the one whose registry
/// [`Registry::find`] reads and [`write_entry`] writes.
///
/// # Errors
///
/// [`HubError::Invalid`] if no workspace encloses any of them, and the store's errors of looking.
pub fn workspace() -> Result<PathBuf, HubError> {
  let res = the_store::workspace_res()?;

  res
    .as_deref()
    .and_then(Path::parent)
    .map(Path::to_path_buf)
    .ok_or_else(|| {
      HubError::invalid(
        "registry",
        "no thought-embeddings workspace encloses the working directory",
      )
    })
}

/// Every model a recipe may name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registry {
  /// The entries, in the order the file lists them.
  entries: Vec<ModelEntry>,
}

impl Registry {
  /// Reads `models/registry.toml` of the workspace at `workspace`.
  ///
  /// # Errors
  ///
  /// [`HubError::Io`] if the file cannot be read, [`HubError::Toml`] if it is not the registry's TOML,
  /// [`HubError::Schema`] for another schema, and [`HubError::NoLicence`], [`HubError::BadRevision`] or
  /// [`HubError::Invalid`] for an entry that is refused.
  pub fn load(workspace: &Path) -> Result<Self, HubError> {
    let path = workspace.join(REGISTRY_PATH);
    let text = fs::read_to_string(&path).map_err(|source| HubError::io(&path, source))?;

    Self::parse(&text, &path)
  }

  /// The registry of the workspace enclosing the working directory, the binary or the registered anchor.
  ///
  /// # Errors
  ///
  /// [`HubError::Invalid`] if no workspace encloses any of them, and the errors of [`Registry::load`].
  pub fn find() -> Result<Self, HubError> {
    Self::load(&workspace()?)
  }

  /// Reads a registry from its text; `path` only names it in errors.
  ///
  /// # Errors
  ///
  /// As [`Registry::load`], except for the file's own I/O.
  pub fn parse(text: &str, path: &Path) -> Result<Self, HubError> {
    Self::from_entries(raw::parse(text, path)?)
  }

  /// A registry of `entries`.
  ///
  /// # Errors
  ///
  /// [`HubError::Invalid`] if two entries share a name.
  pub fn from_entries(entries: Vec<ModelEntry>) -> Result<Self, HubError> {
    let mut names = BTreeSet::new();

    for entry in &entries {
      if !names.insert(entry.name.as_str()) {
        return Err(HubError::invalid(&entry.name, "two entries have this name"));
      }
    }

    Ok(Self { entries })
  }

  /// Every entry, in the file's order.
  #[must_use]
  pub fn entries(&self) -> &[ModelEntry] {
    &self.entries
  }

  /// The entry called `name`.
  ///
  /// # Errors
  ///
  /// [`HubError::Unknown`], which lists the names that exist.
  ///
  /// # Examples
  ///
  /// ```
  /// let registry = the_hub::testing::registry();
  ///
  /// assert!(registry.get("tiny-encoder").is_ok());
  ///
  /// let error = registry.get("nope").unwrap_err().to_string();
  /// assert!(error.contains("tiny-encoder"), "{error}");
  /// ```
  pub fn get(&self, name: &str) -> Result<&ModelEntry, HubError> {
    self
      .entries
      .iter()
      .find(|entry| entry.name == name)
      .ok_or_else(|| HubError::Unknown {
        name: name.to_owned(),
        known: self
          .entries
          .iter()
          .map(|entry| entry.name.as_str())
          .collect::<Vec<_>>()
          .join(", "),
      })
  }
}
