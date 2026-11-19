//! `export.json`: what an exported weight file is, written beside it.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value, json};
use the_store::{FileEntry, Key, write_file};

use super::{Format, Naming, SIDECAR, WeightsError};
use crate::error::NnError;

/// The schema of `export.json`.
pub const EXPORT_SCHEMA: &str = "the.export/1";

/// What the `export.json` of one weight file says.
#[derive(Clone, Copy, Debug)]
pub struct Export<'a> {
  /// The weight file's name, in the same folder.
  pub file: &'a str,
  /// Its container.
  pub format: Format,
  /// The names its tensors carry.
  pub naming: Naming,
  /// The weights digest.
  pub digest: &'a Key,
  /// The module's tensors.
  pub tensors: usize,
  /// The cursor and the optimiser's tensor count, when a train state rode along.
  pub state: Option<(&'a Value, usize)>,
  /// The caller's metadata: the run, the state, the recipe, the text encoder, the licence chain.
  pub metadata: &'a BTreeMap<String, String>,
}

impl Export<'_> {
  /// The content of `export.json`.
  ///
  /// `resumable` is true only when the optimiser state rode along, which only `.bpk` and safetensors can carry.
  #[must_use]
  pub fn json(&self) -> Value {
    let state = self.state.map(|(cursor, optimizer_tensors)| {
      json!({
        "cursor": cursor,
        "optimizer_tensors": optimizer_tensors,
      })
    });

    json!({
      "schema": EXPORT_SCHEMA,
      "file": self.file,
      "format": self.format.name(),
      "naming": self.naming.name(),
      "weights_digest": self.digest.to_hex(),
      "tensors": self.tensors,
      "resumable": state.is_some(),
      "state": state,
      "limits": self.format.limits(),
      "metadata": self.metadata,
    })
  }

  /// Writes `export.json` into `dir`, and returns its entry and its content.
  ///
  /// # Errors
  ///
  /// [`WeightsError::Sidecar`] when the content cannot be serialised, and
  /// [`StoreError::Io`](the_store::StoreError::Io) when the file cannot be written.
  pub fn write(&self, dir: &Path) -> Result<(FileEntry, Value), NnError> {
    let json = self.json();

    Ok((write_card(dir, &json)?, json))
  }
}

/// Writes a finished card as `export.json` into `dir`, indented, and returns its entry.
///
/// # Errors
///
/// [`WeightsError::Sidecar`] when the card cannot be serialised, and
/// [`StoreError::Io`](the_store::StoreError::Io) when the file cannot be written.
pub(crate) fn write_card(dir: &Path, card: &Value) -> Result<FileEntry, NnError> {
  let text = serde_json::to_string_pretty(card).map_err(|error| WeightsError::Sidecar {
    reason: error.to_string(),
  })?;

  Ok(write_file(dir, SIDECAR, text.as_bytes())?)
}
