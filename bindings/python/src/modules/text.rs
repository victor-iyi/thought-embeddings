//! The `text` submodule of the native module: its exports and the type aliases of its closed sets.

use pyo3::prelude::*;

/// Text targets, piece counts, embeddings and token ids of a registry model.
#[pymodule(submodule, module = "_native", gil_used = false)]
pub(crate) mod text {
  /// Which text of a unit is embedded: the sentence a reader read, or a trial's class label.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const TextLevel: crate::choice::Alias<the::verdict::artifacts::text::TextLevel> = crate::choice::Alias::NEW;

  #[pymodule_export]
  use crate::text::{
    PyEncoder, PyPieceTable, PyTextTargets, PyTokenizer, TextError, encode, open_encoder, open_tokenizer, piece_table,
    pieces, start_encode, start_open_encoder, start_open_tokenizer, start_piece_table, start_targets, start_tokenize,
    targets, tokenize,
  };

  /// Which text of a unit is embedded: `sentence` or `label`.
  #[pymodule_export]
  const LEVELS: crate::choice::Names<the::verdict::artifacts::text::TextLevel> = crate::choice::Names::ALL;
}
