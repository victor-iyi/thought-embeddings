//! From a dataset to the batches a model trains on: a frame in one fold, a fitted transform, and packed batches.
//!
//! `cargo run -p the-view --example train_batches`
//!
//! It runs on a synthetic dataset built into a throwaway store, so it needs no data and takes no arguments. Every step
//! prints what it found and asserts it, so the program fails if a frame, a fit or a batch stops keeping a promise.

use the_ir::{ContentId, EventKind, StreamKind};
use the_store::{Outcome, Store};
use the_view::{Bands, Basis, Batch, Epoch, Fit, Protocol, Reference, Role, Signal, Split, View, ViewError, testing};

/// Runs each step in a fresh store under a temporary directory in `res/tmp`, removed at the end.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let scratch = testing::tempdir()?;
  let store = Store::open(scratch.path().join("store"))?;

  // 1. A dataset shaped like an imagined-speech one: five subjects' cued trials with class labels, 64-channel EEG at
  //    1 kHz, no gaze. Its epochs, the masks of its trials and a leave-one-subject-out split are the inputs.
  testing::trial_cohort(&store, "trials")?;

  let view = View::open(&store, "trials")?;
  let stream = view.stream(StreamKind::Neural)?.to_owned();
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, stream))?;
  let masks = view.masks(&epochs, EventKind::Trial)?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;

  println!("1. {} trial epochs, {} folds", epochs.len(), splits.folds().len());

  // 2. A frame: the epochs read one way (the common average reference, resampled to 250 Hz), inside fold 0. Each
  //    recording is resampled once into the store; the frame itself stores nothing.
  let signal = Signal::default().reference(Reference::Average).rate(250.0);
  let frame = view.frame(&epochs, &signal)?.fold(&masks, &splits, 0)?;
  let (train, test) = (frame.role(Role::Train), frame.role(Role::Test));

  assert_eq!((frame.channels().len(), frame.rate_hz()), (64, 250.0));
  assert!(!train.is_empty() && !test.is_empty());

  println!(
    "2. frame: {} channels at {} Hz; fold 0 trains on {} epochs and tests on {}",
    frame.channels().len(),
    frame.rate_hz(),
    train.len(),
    test.len()
  );

  // 3. A z-score fitted on the training epochs only: stored once, typed by its frame and by what it saw.
  let zscore = frame.fit(&Fit::zscore())?;

  assert_eq!(
    (zscore.outcome(), zscore.basis()),
    (Outcome::Created, Basis::TrainSplit)
  );
  assert_eq!(frame.fit(&Fit::zscore())?.outcome(), Outcome::Hit);

  println!(
    "3. z-score fitted on {} training rows ({:?}), found again on the second ask",
    zscore.report().groups[0].rows,
    zscore.basis()
  );

  // 4. A training step: 8 epochs packed into one reusable batch, unpadded, with offsets and what each epoch is.
  let mut batch = Batch::default();
  frame.pack(&train[..8], Some(&zscore), &mut batch)?;

  let label = batch.texts()[0];
  let words = view.dataset().texts().get(ContentId(label)).map(|(_, text)| text);

  assert_eq!(batch.len(), 8);
  assert_eq!(batch.samples().len(), batch.rows() * 64);

  println!(
    "4. a step of {} epochs: {} rows x {} channels, first label {:?}",
    batch.len(),
    batch.rows(),
    batch.channels(),
    words.unwrap_or("none")
  );

  // 5. The held-out subject's epochs pack through the same fit: it saw none of them.
  frame.pack(test, Some(&zscore), &mut batch)?;

  let subjects: std::collections::BTreeSet<&str> = batch
    .subjects()
    .iter()
    .map(|&subject| frame.subjects()[subject as usize].as_str())
    .collect();

  assert_eq!(subjects.len(), 1);

  println!(
    "5. test: {} epochs of {} only, through a fit that never saw them",
    batch.len(),
    subjects.into_iter().collect::<Vec<_>>().join(", ")
  );

  // 6. A fit belongs to its frame: fold 1 refuses fold 0's z-score rather than leak it.
  let other = view.frame(&epochs, &signal)?.fold(&masks, &splits, 1)?;
  let refused = other.pack(other.role(Role::Train), Some(&zscore), &mut batch);

  assert!(matches!(refused, Err(ViewError::Frame { .. })));

  println!(
    "6. fold 1 refuses fold 0's fit: {}",
    refused.err().map(|e| e.to_string()).unwrap_or_default()
  );

  // 7. Euclidean alignment per subject: each subject's mean covariance whitened, the held-out one's on its own
  //    epochs, so its basis is enrollment.
  let aligned = frame.fit(&Fit::euclidean(0.0))?;

  assert_eq!(aligned.basis(), Basis::Enrollment);

  println!(
    "7. alignment fitted per subject: {} groups ({:?})",
    aligned.groups().len(),
    aligned.basis()
  );

  // 8. Band power: every epoch's mean envelope per channel and band, computed once for the frame and its folds, and
  //    gathered for a batch's epochs in the batch's order.
  let power = frame.band_power(&Bands::classic())?;
  let mut features = Vec::new();
  frame.pack(&train[..8], None, &mut batch)?;
  power.gather(batch.epochs(), &mut features)?;

  assert_eq!(features.len(), 8 * 64 * 5);

  println!(
    "8. band power: {} epochs x {} values; a batch of 8 gets {} features",
    power.rows().len(),
    power.width(),
    features.len()
  );

  Ok(())
}
