//! # the-view
//!
//! Views over THE-IR, the same for every dataset: epochs (an event's own extent, or a window locked to its onset),
//! segment policies, presence masks, subject and stimulus splits, fitted transforms typed by their frame, and packed,
//! unpadded batches. Most views store indexes, not samples: a small store artifact keyed by its spec and inputs, while
//! the samples stay memory-mapped in THE-IR. Resampling and band power are the exceptions, since they compute new
//! values. It reads only THE-IR and never names a dataset.
//!
//! A [`View`] is one dataset narrowed to some tasks. From it come:
//!
//! - [`View::epochs`]: the [`Epochs`] an [`Epoch`] spec describes, each epoch a list of segments whose samples are
//!   slices of the memory-mapped parts;
//! - [`View::nan`]: where a stream's samples are NaN, as runs, found by reading each recording's samples once;
//! - [`View::masks`]: per unit event (a word, a trial) whether it was fixated and has epochs, per epoch its NaN runs,
//!   and the join between units and epochs;
//! - [`View::splits`]: which units train, validate, test or calibrate in each fold of a protocol;
//! - [`View::frame`]: a [`Frame`], the epochs read one way ([`Signal`]: kept channels, [`Reference`], rate), and with
//!   [`Frame::fold`] inside one fold of a split. Resampling, when asked for, is an artifact per recording.
//!
//! - [`View::prepare`]: all of the above for one fold in one call, the legs that need nothing of each other built side
//!   by side, with [`Frame::folds`] for one frame in many folds of a split, each with its fit.
//!
//! Each is computed once per (spec, input artifact) on all cores, published to the store, and mapped on every later
//! call. The type each call returns ([`Epochs`], [`Nan`], [`Masks`], [`Splits`]) lists the files of its artifact.
//!
//! The views join. A fold's [`Members`] are rows of the masks' units, a unit lists its epochs, and an epoch gives
//! its samples: the example on [`Members`] walks that path from a fold to the samples it trains on. A [`Frame`] walks
//! it once for every epoch, so a model asks it instead:
//!
//! - [`Frame::fit`]: a [`Fit`] ([`Transform::ZScore`] or [`Transform::Euclidean`] alignment, pooled or per subject,
//!   on some roles) computed in f64 and stored, typed by the frame it was fitted in and by its [`Basis`];
//! - [`Frame::pack`]: chosen epochs gathered into a reusable [`Batch`], unpadded, every sample read and written once
//!   (channels, rate, reference, fit, gaps to zero), with each epoch's subject, unit, stimulus, text and role.
//!
//! - [`Frame::band_power`]: every epoch's mean envelope per channel and frequency band ([`Bands`]), each run of valid
//!   rows band-passed whole (a long one in overlapping blocks) and turned into its analytic signal, stored once per
//!   frame.
//!
//! A frame also answers, from the tables it already holds, what a model reading whole units needs:
//!
//! - [`Frame::unit_members`]: the [`UnitMembers`] of a fold, each unit's epochs in word order ([`Frame::word_index`],
//!   [`Frame::ordinal`]), with [`Frame::unit_words`] and [`Frame::task`];
//! - [`Frame::positions`]: where the kept channels sit ([`Positions`]), and [`Frame::good_channels`] per recording;
//! - [`Frame::reads`]: every store artifact a batch's bytes come from ([`Read`]).
//!
//! **Status:** built in phase 2. Its tests run every view on a synthetic reading dataset (words, fixations, gaze) and
//! on a synthetic cued-trials dataset (class labels, no gaze, 1 kHz).
//!
//! # Examples
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use the_ir::EventKind;
//! use the_view::{Epoch, Policy, View, testing};
//!
//! let root = the_view::testing::tempdir()?;
//! let store = the_store::Store::open(root.path())?;
//! testing::reading(&store, "reading")?;
//!
//! // Every fixation's EEG, and one epoch per fixated word (its longest fixation).
//! let view = View::open(&store, "reading")?;
//! let all = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;
//! let largest = view.epochs(&Epoch::new(EventKind::Fixation, "eeg").policy(Policy::Largest))?;
//! assert!(largest.len() < all.len());
//!
//! // The first epoch of the view: its recording, and its samples as a slice of the mapped part.
//! let (recording, epoch) = all.epoch(0).ok_or("an epoch")?;
//! let first = recording.segments_of(epoch)[0];
//! assert_eq!(recording.samples(&first)?.len(), 40 * recording.channels());
//! # Ok(())
//! # }
//! ```

mod band;
mod batch;
mod epochs;
mod error;
mod frame;
mod json;
mod lineage;
mod masks;
mod nan_runs;
mod pack;
mod prefetch;
mod produce;
mod resample;
mod signal;
mod splits;
mod table;
#[cfg(feature = "testing")]
pub mod testing;
mod transform;
mod view;

pub use band::{BAND_POWER_VERSION, BAND_REPORT, BAND_ROWS, BAND_VALUES, Band, BandPower, BandReport, Bands, Measure};
pub use batch::ahead::{Ahead, Next, Place, RING, Reservation, Ring};
pub use epochs::{
  Containment, EPOCHS, EPOCHS_VERSION, Epoch, EpochReport, Epochs, OUTSIDE, Policy, RECORDINGS, REPORT,
  RecordingEpochs, SEGMENTS, Window, epoch, recording, segment,
};
pub use error::ViewError;
pub use frame::{FRAME_VERSION, FoldFrame, Frame, Positions, Read, UNSET, UnitMembers};
pub use masks::{
  MASKS_VERSION, MaskReport, Masks, NAN, NAN_RUNS, NO_UNIT, OWNERS, UNIT_EPOCH_OFFSETS, UNIT_EPOCHS, UNITS, nan, run,
  unit,
};
pub use nan_runs::{NAN_RECORDING_VERSION, NAN_VERSION, Nan, NanReport, RUNS, part_run, recording_run};
pub use pack::{Batch, NO_ROLE};
pub use resample::{RESAMPLED_SAMPLES, RESAMPLED_SPANS, RESAMPLED_VERSION, resampled_span};
pub use signal::{Reference, Signal};
pub use splits::{
  CHOSEN, CHOSEN_OFFSETS, CLASSES, FOLDS, Fold, MAX_NEAR_CANDIDATES, MAX_NEAR_PAIRS, Members, NAMES, NEAR,
  NEAR_DUPLICATE, NEAR_OFFSETS, Overlap, PLANS, Protocol, Role, SKIPPED, SPLIT_UNITS_VERSION, SPLITS_VERSION, STIMULI,
  Skipped, Split, Splits, UNIT_COLUMNS, UNIT_ROWS, unit_column, unit_row,
};
use the_store::CrateStatus;
pub use transform::{
  Basis, FIT_GROUPS, FIT_MATRIX, FIT_REPORT, FIT_SCALE, FIT_SHIFT, FIT_VERSION, Fit, FitReport, Fitted, GroupReport,
  Per, Transform,
};
pub use view::{Prepared, View};

/// This crate's status: its name, the phase that builds it, whether it is built, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-view",
  phase: 2,
  built: true,
  summary: "Views over THE-IR for any dataset: epochs, segment policies, masks, splits, fitted transforms, packed \
    batches",
};
