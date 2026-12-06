//! The errors of the weight-container readers and writers.

use std::io;
use std::path::PathBuf;

/// The errors of the weight-container readers and writers.
///
/// # Examples
///
/// ```
/// use the_formats::FormatsError;
///
/// let error = FormatsError::Truncated { format: "safetensors", needed: 64, have: 8 };
/// assert_eq!(error.to_string(), "the safetensors file is cut short: it needs 64 bytes from the start, and has 8");
///
/// let error = FormatsError::UnknownFormat { path: "weights.bin".into() };
/// assert_eq!(error.to_string(), "weights.bin is not a safetensors, PyTorch, ONNX or burnpack file");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum FormatsError {
  /// A file could not be opened or read.
  #[error("cannot read {}", path.display())]
  Read {
    /// The file.
    path: PathBuf,
    /// What the operating system said.
    source: io::Error,
  },

  /// The sink a writer was given failed.
  #[error("cannot write the {format} file")]
  Write {
    /// The container being written.
    format: &'static str,
    /// What the sink said.
    source: io::Error,
  },

  /// The bytes end before a part the header promises; reading `needed` bytes from the start would hold it.
  #[error("the {format} file is cut short: it needs {needed} bytes from the start, and has {have}")]
  Truncated {
    /// The container.
    format: &'static str,
    /// The bytes, from the start, that the part needs.
    needed: u64,
    /// The bytes present.
    have: u64,
  },

  /// The bytes are not a valid file of the container.
  #[error("the {format} file is malformed: {reason}")]
  Malformed {
    /// The container.
    format: &'static str,
    /// What is wrong, in words.
    reason: String,
  },

  /// A size is above a limit this crate or the container sets.
  #[error("the {format} file's {what} is {size} bytes, above the limit of {limit} ({why})")]
  TooLarge {
    /// The container.
    format: &'static str,
    /// What is too large.
    what: &'static str,
    /// Its size.
    size: u64,
    /// The largest size allowed.
    limit: u64,
    /// Why the limit exists.
    why: &'static str,
  },

  /// The file stores big-endian data, and this crate reads and writes little-endian only.
  #[error("the {format} file's {what} is big-endian; only little-endian data is supported")]
  BigEndian {
    /// The container.
    format: &'static str,
    /// What declared the byte order.
    what: &'static str,
  },

  /// A tensor handed to a writer, or described by a file, is inconsistent.
  #[error("tensor `{name}` cannot be used: {reason}")]
  Tensor {
    /// The tensor's path.
    name: String,
    /// What is wrong, in words.
    reason: String,
  },

  /// The file starts with no magic bytes this crate knows.
  #[error("{} is not a safetensors, PyTorch, ONNX or burnpack file", path.display())]
  UnknownFormat {
    /// The file.
    path: PathBuf,
  },

  /// An ONNX node, or a graph output, reads a value nothing defines before it.
  #[error("in the ONNX graph, {reader} reads `{value}`, which no input, initializer or earlier node defines")]
  UndefinedValue {
    /// Which node read it, or `graph output`.
    reader: String,
    /// The value's name.
    value: String,
  },

  /// An ONNX node uses an operator outside the set this crate infers shapes for.
  #[error("ONNX node `{node}` uses operator `{op}`, which this reader does not support")]
  UnknownOperator {
    /// The node's name.
    node: String,
    /// The operator, with its domain when it has one.
    op: String,
  },

  /// An ONNX graph breaks a rule of its structure, its types or its shapes.
  #[error("the ONNX graph is not valid at {at}: {reason}")]
  Graph {
    /// Where: a node (`node `name` (Op)`), an input, an initializer or an output.
    at: String,
    /// What is wrong, in words.
    reason: String,
  },
}

impl FormatsError {
  /// A [`FormatsError::Malformed`] for `format`.
  pub(crate) fn malformed(format: &'static str, reason: impl Into<String>) -> Self {
    Self::Malformed {
      format,
      reason: reason.into(),
    }
  }

  /// A [`FormatsError::Tensor`] for the tensor `name`.
  pub(crate) fn tensor(name: &str, reason: impl Into<String>) -> Self {
    Self::Tensor {
      name: name.to_owned(),
      reason: reason.into(),
    }
  }

  /// A [`FormatsError::Graph`] at `at`.
  pub(crate) fn graph(at: impl Into<String>, reason: impl Into<String>) -> Self {
    Self::Graph {
      at: at.into(),
      reason: reason.into(),
    }
  }

  /// A closure turning a sink's [`io::Error`] into [`FormatsError::Write`] for `format`.
  pub(crate) fn write(format: &'static str) -> impl Fn(io::Error) -> Self {
    move |source| Self::Write { format, source }
  }
}
