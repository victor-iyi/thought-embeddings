//! # zte-ingest
//!
//! Reads the ZuCo corpus exactly once. Fetches only the `results*.mat` members of the three Drive zips, by byte
//! range and resumable at a byte offset, checks each member's CRC-32 in the same pass that inflates it, and walks
//! MAT v5 data elements straight into the canonical store (L2): every field, native dtype, NaNs as recorded and all
//! fixation segments in cell order, split into column groups that each carry their own output hash.
//!
//! **Status:** phase 1 of the implementation plan; not built yet. This crate exists now so the workspace's
//! dependency graph, the CLI and the Python package are wired end to end from phase 0.

use zte_store::CrateStatus;

/// This crate's status.
pub const STATUS: CrateStatus = CrateStatus {
  name: "zte-ingest",
  phase: 1,
  built: false,
  summary: "Ranged fetch of the ZuCo zips and a streaming MAT v5 parser into the canonical store",
};
