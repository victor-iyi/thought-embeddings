//! The type hints of the records the views return: each report and spec crosses as the dict its Rust record
//! serialises to, typed by the `TypedDict` of `thought_embeddings.view` that mirrors that record, and a recording entry
//! by the dataset index's own.
//!
//! # Examples
//!
//! Shown in use by
//! `tests/view/test_view.py::test_every_report_and_spec_dict_has_exactly_the_keys_and_types_its_typeddict_declares`,
//! and in the stubs, where `View.recordings` reads `list[thought_embeddings.ir.layout.RecordingEntryRecord]`.

use super::{Hint, record_hint};

record_hint!(
  RecordingEntryHint,
  RecordingEntriesHint,
  "thought_embeddings.ir.layout",
  "RecordingEntryRecord"
);
record_hint!(EpochSpecHint, "thought_embeddings.view", "EpochSpecRecord");
record_hint!(
  EpochReportHint,
  EpochReportsHint,
  "thought_embeddings.view",
  "EpochReportRecord"
);
record_hint!(
  NanReportHint,
  NanReportsHint,
  "thought_embeddings.view",
  "NanReportRecord"
);
record_hint!(
  MaskReportHint,
  MaskReportsHint,
  "thought_embeddings.view",
  "MaskReportRecord"
);
record_hint!(SplitSpecHint, "thought_embeddings.view", "SplitSpecRecord");
record_hint!(FoldHint, FoldsHint, "thought_embeddings.view", "FoldRecord");
record_hint!(
  SkippedFoldHint,
  SkippedFoldsHint,
  "thought_embeddings.view",
  "SkippedFoldRecord"
);
record_hint!(FitReportHint, "thought_embeddings.view", "FitReportRecord");

/// `collections.abc.Iterator[thought_embeddings.view.FoldRecord]`, in a type hint: what iterating a split gives.
pub(crate) struct FoldIteratorHint;

impl Hint for FoldIteratorHint {
  const TYPE: pyo3::inspect::PyStaticExpr = pyo3::inspect::PyStaticExpr::Subscript {
    value: &pyo3::inspect::PyStaticExpr::Attribute {
      value: &pyo3::inspect::PyStaticExpr::Name { id: "collections.abc" },
      attr: "Iterator",
    },
    slice: &FoldHint::TYPE,
  };
}
record_hint!(BandReportHint, "thought_embeddings.view", "BandReportRecord");
