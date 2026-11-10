//! # the-view
//!
//! Views over THE-IR, the same for every dataset: epochs (an event's own extent, or a window locked to its onset),
//! segment policies, presence masks, subject and stimulus splits, fitted transforms typed by their frame, and packed,
//! unpadded batches. Most views store indexes, not samples: a small store artifact keyed by its spec and inputs, while
//! the samples stay memory-mapped in THE-IR. Resampling and band power are the exceptions, since they compute new
//! values. It reads only THE-IR and never names a dataset.
//!
//! A [`View`] is one dataset narrowed to some tasks; [`View::epochs`] makes the [`Epochs`] an [`Epoch`] spec
//! describes. Each view is computed once per (spec, input artifact) on all cores, published to the store, and mapped
//! on every later call.
//!
//! **Status:** phase 2 of the implementation plan; epochs built, the rest of the phase not yet.
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use the_ir::EventKind;
//! use the_view::{Epoch, Policy, View, testing};
//!
//! let root = tempfile::tempdir()?;
//! let store = the_store::Store::open(root.path())?;
//! testing::reading(&store, "reading")?;
//!
//! // Every fixation's EEG, and one epoch per fixated word (its longest fixation).
//! let view = View::open(&store, "reading")?;
//! let all = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;
//! let largest = view.epochs(&Epoch::new(EventKind::Fixation, "eeg").policy(Policy::Largest))?;
//! assert!(largest.len() < all.len());
//!
//! let recording = &all.recordings()[0];
//! let first = recording.segments_of(0)[0];
//! assert_eq!(recording.samples(&first)?.len(), 40 * recording.channels());
//! # Ok(())
//! # }
//! ```

mod epochs;
mod error;
mod masks;
mod nan_scan;
mod splits;
#[cfg(feature = "testing")]
pub mod testing;
mod view;

pub use epochs::{
  Containment, EPOCHS, EPOCHS_VERSION, Epoch, EpochReport, OUTSIDE, Policy, RECORDINGS, REPORT, RecordingEpochs,
  SEGMENTS, Window, epoch, recording, segment,
};
pub use error::ViewError;
pub use masks::{MASKS_VERSION, MaskReport, Masks, NAN, NAN_RUNS, UNITS, nan, run, unit};
pub use nan_scan::{NAN_VERSION, Nan, NanReport, RUNS, part_run};
pub use splits::{
  CHOSEN, CHOSEN_OFFSETS, CLASSES, FOLDS, Fold, MAX_NEAR_CANDIDATES, MAX_NEAR_PAIRS, Members, NAMES, NEAR,
  NEAR_DUPLICATE, NEAR_OFFSETS, Overlap, PLANS, Protocol, Role, SKIPPED, SPLIT_UNITS_VERSION, SPLITS_VERSION, STIMULI,
  Skipped, Split, Splits, UNIT_COLUMNS, UNIT_ROWS, unit_column, unit_row,
};
use the_store::CrateStatus;
pub use view::{Epochs, View};

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-view",
  phase: 2,
  built: false,
  summary: "Views over THE-IR for any dataset: epochs, segment policies, masks, splits, fitted transforms, packed \
    batches",
};
