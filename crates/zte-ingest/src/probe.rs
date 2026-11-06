//! A schema dump of any MAT v5 file: every path pattern with its classes, storage types, dims and counts.

use std::path::Path;

use serde::Serialize;
use zte_store::Cancel;

use crate::error::IngestError;
use crate::mat::{ArrayClass, MatFile};
use crate::zuco::census::{Census, PathStats};

/// One top-level variable's schema.
#[derive(Debug, Clone, Serialize)]
pub struct VariableProbe {
  /// The variable's name.
  pub name: String,
  /// Its class (`empty` for a zero-byte `[]`).
  pub class: String,
  /// Its dims, as `1x400`.
  pub dims: String,
  /// Whether it is stored `miCOMPRESSED`.
  pub compressed: bool,
  /// Bytes it occupies in the file.
  pub stored_bytes: u64,
  /// Every pattern under it, in first-seen order, starting with the variable itself.
  pub paths: Vec<PathStats>,
  /// Field lists of the struct values under it, by first appearance.
  pub field_sets: Vec<Vec<String>>,
}

/// A file's schema.
#[derive(Debug, Clone, Serialize)]
pub struct Probe {
  /// The header text (platform, creation date).
  pub header: String,
  /// The file's size.
  pub bytes: u64,
  /// Each variable, in file order.
  pub variables: Vec<VariableProbe>,
}

/// Reads every variable of `path` (struct arrays one element at a time, so memory stays bounded by one element) and
/// records what is at each path pattern.
///
/// # Errors
///
/// As [`probe_with`]; it is never cancelled.
pub fn probe(path: impl AsRef<Path>) -> Result<Probe, IngestError> {
  probe_with(path, &Cancel::new())
}

/// [`probe`], polling `cancel` once per struct element.
///
/// # Errors
///
/// [`IngestError::Mat`] if the file cannot be opened or is not a well-formed MAT v5 file, and
/// a cancellation error (see [`IngestError::is_cancelled`]) if `cancel` fires.
pub fn probe_with(path: impl AsRef<Path>, cancel: &Cancel) -> Result<Probe, IngestError> {
  let mut file = MatFile::open(path)?;
  let header = file.header().text.clone();
  let bytes = file.len();
  let mut variables = Vec::new();

  while let Some(variable) = file.next_variable()? {
    let head = variable.header().clone();
    let mut census = Census::new();
    let root = census.root(&head.name);

    if head.class == Some(ArrayClass::Struct) {
      let mut reader = variable.into_struct_array()?;
      let (_, ids) = census.record_root(root, &head.dims, reader.fields());
      while let Some(element) = reader.next_element()? {
        cancel.check()?;
        for (&id, value) in ids.iter().zip(element.values()) {
          census.walk(id, value);
        }
      }
    } else {
      census.walk(root, &variable.read()?);
    }
    census.finish();

    variables.push(VariableProbe {
      name: head.name,
      class: head.class.map_or_else(|| "empty".to_owned(), |c| c.name().to_owned()),
      dims: head.dims.to_string(),
      compressed: head.compressed,
      stored_bytes: head.stored_len,
      paths: census.paths().to_vec(),
      field_sets: census.field_sets().to_vec(),
    });
  }

  Ok(Probe {
    header,
    bytes,
    variables,
  })
}
