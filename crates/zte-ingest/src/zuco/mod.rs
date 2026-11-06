//! The canonical L2 form of one ZuCo `results*.mat` file: lossless, generic, schema-driven, and digested.
//!
//! Every value of every field is kept in its MATLAB class, storage type and dims, with its presence (`missing`,
//! a zero-byte `[]`, or a value); NaNs are kept bit for bit. The files fall in three groups, each with its own
//! group hash for early cutoff: `samples/` (sentence EEG, segment rows no sentence buffer holds, eye tracking),
//! `index/` (one row per sentence and per fixation slot; a slot's EEG is a verified view into its own, the next
//! or the previous sentence's buffer, and `alignment` says which), and `fields/` (the whole value tree, one row
//! per value, every non-sample value as a deduplicated block in one zstd frame, and `schema.json`).
//! [`digest()`] recomputes from the artifact alone the per-pattern digests `tools/parity` computes with scipy.

pub mod census;
pub mod digest;
pub mod l2;
pub mod layout;
pub mod placement;
pub mod report;
pub mod writer;

pub use census::{Census, PathStats};
pub use digest::{Agreement, Digest, Parity, PatternDigest, PatternParity, compare, digest};
pub use l2::L2File;
pub use layout::{EtKind, LAYOUT_VERSION, SegmentKind, Source};
pub use placement::{Placement, place};
pub use report::{BlockCounts, FieldCounts, FileReport, SampleCounts, SegmentCounts};
pub use writer::L2Writer;
