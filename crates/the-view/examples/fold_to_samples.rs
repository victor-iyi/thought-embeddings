//! From a dataset to the samples a fold trains on: epochs, masks, a split, and the join between them.
//!
//! `cargo run -p the-view --example fold_to_samples`
//!
//! It runs on a synthetic dataset built into a throwaway store, so it needs no data and takes no arguments. Every step
//! prints what it found and asserts it, so the program fails if a view stops keeping a promise.

use the_ir::{EventKind, StreamKind};
use the_store::{Outcome, Store};
use the_view::{Epoch, Protocol, Role, Split, View, nan, testing, unit};

/// Runs each step in a fresh store under a temporary directory in `res/tmp`, removed at the end.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let scratch = testing::tempdir()?;
  let store = Store::open(scratch.path().join("store"))?;

  // 1. A dataset, opened as a view. This one is synthetic: six subjects read and hear sentences, with EEG. The
  //    stream is found by its kind, so nothing here names what a dataset calls it.
  testing::readers(&store, "readers")?;

  let view = View::open(&store, "readers")?;
  let stream = view.stream(StreamKind::Neural)?.to_owned();

  println!(
    "1. dataset `readers`: {} recordings, neural stream `{stream}`",
    view.recordings().count()
  );

  // 2. Epochs: one per sentence. They are built once into the store; asking again maps what is there.
  let spec = Epoch::new(EventKind::Sentence, stream);
  let epochs = view.epochs(&spec)?;

  assert_eq!(epochs.outcome(), Outcome::Created);
  assert_eq!(view.epochs(&spec)?.outcome(), Outcome::Hit);

  println!("2. {} epochs, built once and then found", epochs.len());

  // 3. An epoch is a list of segments, and a segment's samples are a slice of the memory-mapped recording: nothing
  //    is copied.
  let (recording, epoch) = epochs.epoch(0).ok_or("the view has epochs")?;
  let segment = recording.segments_of(epoch)[0];
  let samples = recording.samples(&segment)?;

  assert_eq!(samples.len(), 100 * recording.channels());

  println!(
    "3. epoch 0 is {} rows of {} channels in recording {}",
    samples.len() / recording.channels(),
    recording.channels(),
    recording.position()
  );

  // 4. Masks: which units (here, sentences) have epochs, which epochs belong to each unit, and where samples are NaN.
  let masks = view.masks(&epochs, EventKind::Sentence)?;
  let with_epochs = masks.units().iter().filter(|row| row[unit::EPOCHS] > 0).count();

  assert_eq!(with_epochs, epochs.len(), "one epoch per sentence that has samples");

  println!(
    "4. {} sentences, {with_epochs} of them with an epoch",
    masks.units().len()
  );

  // 5. A split: leave one subject out. Each fold names who is held out, who validates and who trains.
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
  let fold = &splits.folds()[0];

  assert_eq!(splits.folds().len(), 6, "a fold per subject");

  println!(
    "5. fold 0 of {} holds {} out; {} validate; {} train",
    splits.folds().len(),
    fold.held_out,
    fold.validation.join(" and "),
    fold.train.join(", ")
  );

  // 6. The join. A fold's member is a row of the masks' units, the unit lists its epochs as rows of the epochs table,
  //    and each row leads to a recording's epochs and so to the samples. This is the loop a training batch is filled
  //    from.
  let members = splits.members(0);
  let (mut rows, mut not_a_number) = (0, 0);

  for &member in members.role(Role::Train) {
    for &row in masks.epochs_of(member as usize) {
      let (recording, epoch) = epochs.at_row(usize::try_from(row)?).ok_or("a selected recording")?;

      not_a_number += masks.nan_of(&recording, epoch).ok_or("an epoch of these masks")?[nan::NAN];

      for segment in recording.segments_of(epoch) {
        rows += recording.samples(segment)?.len() / recording.channels();
      }
    }
  }

  assert_eq!(
    rows,
    3 * 8 * 100,
    "three subjects train, 8 sentences each, 100 rows a sentence"
  );

  assert_eq!(not_a_number, 0);

  println!(
    "6. fold 0 trains on {} sentences: {rows} rows of samples, {not_a_number} of their values NaN",
    members.role(Role::Train).len()
  );

  // 7. Narrowing a view to a task selects rows of the same artifacts: nothing is built again.
  let heard = View::open(&store, "readers")?.tasks(&["listen"])?;
  let narrowed = heard.epochs(&spec)?;

  assert_eq!((narrowed.outcome(), narrowed.key()), (Outcome::Hit, epochs.key()));
  assert!(narrowed.len() < epochs.len());

  println!(
    "7. task `listen` alone: {} of the {} epochs, from the same artifact",
    narrowed.len(),
    epochs.len()
  );

  Ok(())
}
