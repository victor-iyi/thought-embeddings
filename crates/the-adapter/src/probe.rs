//! A schema dump of any MAT v5 file: every path pattern with its classes, storage types, dims and counts.
//!
//! [`probe`] is how a new MAT dataset is surveyed before its adapter is written: it reads every variable (struct
//! arrays one element at a time) and records, per path pattern such as `sentenceData.word.content`, what
//! [`Census`] counts. The result serialises to JSON.
//!
//! # Examples
//!
//! ```
//! use the_adapter::mat::testing::{WriteOptions, write_mat};
//! use the_adapter::mat::{ArrayClass, Char, Value};
//! use the_adapter::probe;
//!
//! let dir = tempfile::tempdir()?;
//! let path = dir.path().join("small.mat");
//! let text = Value::Char(Char::from_text("hi"));
//! std::fs::write(&path, write_mat(&[("greeting", &text)], WriteOptions::default())?)?;
//!
//! let schema = probe(&path)?;
//! assert_eq!(schema.variables.len(), 1);
//! assert_eq!(schema.variables[0].name, "greeting");
//! assert_eq!(schema.variables[0].class, Some(ArrayClass::Char));
//! assert_eq!(serde_json::to_value(&schema)?["variables"][0]["class"], "char");
//! assert_eq!(schema.variables[0].dims, "1x2");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::path::Path;

use serde::{Serialize, Serializer};
use the_store::Cancel;

use crate::error::IngestError;
use crate::mat::{ArrayClass, MatFile};
use crate::mat::{Census, PathStats};

/// One top-level variable's schema, as [`probe`] records it.
#[derive(Debug, Clone, Serialize)]
pub struct VariableProbe {
  /// The variable's name.
  pub name: String,
  /// Its MATLAB class (`double`, `struct`, ...); `None` for a zero-byte `[]`, which JSON writes as `empty`.
  #[serde(serialize_with = "class_name")]
  pub class: Option<ArrayClass>,
  /// Its dimensions, as `1x400`.
  pub dims: String,
  /// Whether it is stored `miCOMPRESSED`.
  pub compressed: bool,
  /// Bytes it occupies in the file after its 8-byte tag (compressed bytes, for a compressed variable).
  pub stored_bytes: u64,
  /// Every pattern under it, in first-seen order, starting with the variable itself.
  pub paths: Vec<PathStats>,
  /// Field lists of the struct values under it, by first appearance.
  pub field_sets: Vec<Vec<String>>,
}

/// Writes a variable's class by its MATLAB name, `empty` for a zero-byte `[]`.
///
/// # Examples
///
/// Private; the module's example reads it back as `char` from [`probe`]'s JSON.
#[expect(
  clippy::ref_option,
  clippy::trivially_copy_pass_by_ref,
  reason = "serde's `serialize_with` hands the field by reference"
)]
fn class_name<S: Serializer>(class: &Option<ArrayClass>, serializer: S) -> Result<S::Ok, S::Error> {
  serializer.serialize_str(class.map_or("empty", ArrayClass::name))
}

/// A MAT file's schema, as [`probe`] records it.
#[derive(Debug, Clone, Serialize)]
pub struct Probe {
  /// The header text (platform, creation date), trailing spaces removed.
  pub header: String,
  /// The file's size in bytes.
  pub bytes: u64,
  /// Each variable, in file order.
  pub variables: Vec<VariableProbe>,
}

/// Reads every variable of the MAT file at `path` and records what is at each path pattern.
///
/// Struct arrays are read one element at a time, so memory stays bounded by one element; it is never cancelled
/// ([`probe_with`] can be).
///
/// # Errors
///
/// [`IngestError::Mat`] if the file cannot be opened or is not a well-formed MAT v5 file.
pub fn probe(path: impl AsRef<Path>) -> Result<Probe, IngestError> {
  probe_with(path, &Cancel::new())
}

/// [`probe`], polling `cancel` before each top-level variable and before each element of a top-level struct array.
///
/// A cancelled flag stops the probe before it reads the next variable or element; a single large variable that is
/// not a struct array is read whole before the next poll.
///
/// # Arguments
///
/// * `cancel` - Polled before each top-level variable is read and before each struct element is read.
///
/// # Errors
///
/// [`IngestError::Mat`] if the file cannot be opened or is not a well-formed MAT v5 file, and
/// [`IngestError::Store`] wrapping [`the_store::StoreError::Cancelled`] (see [`IngestError::is_cancelled`]) if `cancel`
/// fires.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::testing::{WriteOptions, write_mat};
/// use the_adapter::mat::{Char, Value};
/// use the_adapter::probe_with;
/// use the_store::Cancel;
///
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("small.mat");
/// let text = Value::Char(Char::from_text("hi"));
/// std::fs::write(&path, write_mat(&[("greeting", &text)], WriteOptions::default())?)?;
///
/// let cancel = Cancel::new();
/// assert_eq!(probe_with(&path, &cancel)?.variables.len(), 1);
///
/// // Once the flag is set, the probe stops before it reads the next variable.
/// cancel.cancel();
/// let stopped = probe_with(&path, &cancel).err().expect("the probe was cancelled");
/// assert!(stopped.is_cancelled());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn probe_with(path: impl AsRef<Path>, cancel: &Cancel) -> Result<Probe, IngestError> {
  let mut file = MatFile::open(path)?;
  let header = file.header().text.clone();
  let bytes = file.len();
  let mut variables = Vec::new();

  loop {
    cancel.check()?;

    let Some(variable) = file.next_variable()? else {
      break;
    };

    let head = variable.header().clone();
    let mut census = Census::new();
    let root = census.root(&head.name);

    if head.class == Some(ArrayClass::Struct) {
      let mut reader = variable.into_struct_array()?;
      let (_, ids) = census.record_root(root, &head.dims, reader.fields());

      loop {
        cancel.check()?;

        let Some(element) = reader.next_element()? else {
          break;
        };

        for (&id, value) in ids.iter().zip(element.values()) {
          census.walk(id, value);
        }
      }
    } else {
      census.walk(root, &variable.read()?);
    }

    census.finish();

    let (paths, field_sets) = census.into_parts();

    variables.push(VariableProbe {
      name: head.name,
      class: head.class,
      dims: head.dims.to_string(),
      compressed: head.compressed,
      stored_bytes: head.stored_len,
      paths,
      field_sets,
    });
  }

  Ok(Probe {
    header,
    bytes,
    variables,
  })
}
