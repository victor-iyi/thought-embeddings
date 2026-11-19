//! A synthetic dataset built into a scratch store and folded once: what the frame-reading tests start from.

use std::error::Error;

use the_ir::{EventKind, StreamKind};
use the_store::{Key, Store};
use the_view::{Epoch, Frame, Masks, Protocol, Signal, Split, Splits, View, testing};

/// What each test returns: its first error fails it.
pub type TestResult = Result<(), Box<dyn Error>>;

/// A function that builds a synthetic dataset into a store under an id.
pub type Build = fn(&Store, &str) -> Result<Key, Box<dyn Error>>;

/// A view and everything a folded frame is made from.
pub struct Fold {
  /// The scratch directory holding the store.
  pub root: tempfile::TempDir,
  /// The store.
  pub store: Store,
  /// The view.
  pub view: View,
  /// The masks.
  pub masks: Masks,
  /// The splits.
  pub splits: Splits,
  /// The frame of fold 0.
  pub frame: Frame,
}

/// Builds the dataset `name` with `build`, then its `anchor` epochs on the neural stream, masks and a LOSO split over
/// `unit`, and fold 0.
pub fn fold(name: &str, anchor: EventKind, unit: EventKind, build: Build) -> Result<Fold, Box<dyn Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  build(&store, name)?;

  let view = View::open(&store, name)?;
  let stream = view.stream(StreamKind::Neural)?.to_owned();
  let epochs = view.epochs(&Epoch::new(anchor, stream))?;
  let masks = view.masks(&epochs, unit)?;
  let splits = view.splits(&Split::new(Protocol::Loso, unit))?;
  let frame = view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?;

  Ok(Fold {
    root,
    store,
    view,
    masks,
    splits,
    frame,
  })
}
