//! A [`Frame`]: the epochs of a view read one way ([`Signal`]: channels, reference, rate), optionally inside one fold
//! of a split. Transforms are fitted in a frame ([`Frame::fit`]) and batches are packed from one ([`Frame::pack`]).
//!
//! A frame stores nothing: it is derived from artifacts in a pass over the epochs table. Its id names everything it
//! was derived from, and a fit is only applied in the frame it was fitted in.

mod accessors;
mod build;
mod durations;
mod fold;
mod folds;
mod open;
mod pipeline;
mod positions;
mod read;
mod reads;
mod source;
mod units;

use std::sync::Arc;

use the_store::{Cancel, Key, Store};

use crate::epochs::Epochs;
use crate::signal::Signal;

pub use durations::{AnchorFacts, WordReading};
pub(crate) use fold::Folded;
pub use folds::FoldFrame;
pub use positions::Positions;
pub use reads::{Read, ReadRole};
pub(crate) use source::Source;
pub use units::UnitMembers;

/// Marks an absent subject, unit, stimulus or recording in a frame's and a batch's per-epoch values.
pub const UNSET: u32 = u32::MAX;

// A frame stores nothing, but its id keys every fit made in it: a change to what a frame derives must bump this.
/// The frame derivation's version.
pub const FRAME_VERSION: u32 = 2;

/// A view's epochs read one way, optionally inside one fold of a split: what fits are made in and batches packed from.
///
/// An epoch is named here as a row of the epochs table, the same number [`Masks::epochs_of`](crate::Masks::epochs_of)
/// and [`Epochs::row`] use, as a `u32`. Only the selected recordings' epochs are in the frame.
///
/// Every epoch's samples are read the same way:
///
/// 1. **Channels.** A neural stream keeps its neural channels; any other stream keeps every channel. The kept
///    channels must have the same names, in the same order, in every selected recording. A channel marked bad reads
///    zero and enters no reference and no fit.
/// 2. **Rate.** At the [`Signal`]'s rate, each recording resampled once into an artifact of its own; otherwise at the
///    recordings' own rate, which must then be one rate.
/// 3. **Reference.** Each row re-expressed against the [`Reference`](crate::Reference).
/// 4. **Gaps.** A row with a non-finite value in a good channel is invalid as a whole.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_view::{Epoch, Protocol, Reference, Role, Signal, Split, View, testing};
///
/// let root = the_view::testing::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// testing::trial_cohort(&store, "trials")?;
///
/// let view = View::open(&store, "trials")?;
/// let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
/// let masks = view.masks(&epochs, EventKind::Trial)?;
/// let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;
///
/// // Common average reference, at 250 Hz, inside the first fold.
/// let signal = Signal::default().reference(Reference::Average).rate(250.0);
/// let frame = view.frame(&epochs, &signal)?.fold(&masks, &splits, 0)?;
///
/// assert_eq!((frame.channels().len(), frame.rate_hz()), (64, 250.0));
/// assert!(!frame.role(Role::Train).is_empty() && !frame.role(Role::Test).is_empty());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Frame {
  /// What the frame was derived from, as one key.
  id: Key,
  /// The same, without the fold: what a fit's bytes depend on besides the epochs it sees.
  base: Key,
  /// The store fits are written to: the view's.
  store: Store,
  /// The epochs, sharing the tables of the view that made them.
  epochs: Epochs,
  /// How samples are read.
  signal: Signal,
  /// The kept channels' names.
  channels: Vec<String>,
  /// The rate of every row the frame reads, in Hz.
  rate_hz: f64,
  /// The subjects, sorted, as splits number them; aggregate recordings have none.
  subjects: Vec<String>,
  /// The selected recordings, in index order.
  sources: Arc<[Source]>,
  /// The keys of the resampled artifacts the frame reads, in source order.
  resampled: Vec<Key>,
  /// Each epoch row's source, or [`UNSET`] for a recording the view does not select.
  source_of: Arc<[u32]>,
  /// Each epoch row's length in rows at the frame's rate; 0 for an unselected one.
  lengths: Arc<[u32]>,
  /// Each epoch row's group event's text, as a content id, or `NO_TEXT`.
  texts: Arc<[u64]>,
  /// Each epoch row's group event's word, as a content id, or `NO_TEXT` for an event of no one word.
  words: Arc<[u64]>,
  /// The selected epochs' rows, rising.
  all: Arc<[u32]>,
  /// The fold, when the frame is in one.
  fold: Option<Folded>,
  /// Polled by the frame's builds (fits, band power): the view's token, unless replaced.
  cancel: Cancel,
}

#[cfg(test)]
mod tests;
