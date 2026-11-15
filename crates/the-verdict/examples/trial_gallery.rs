//! A cross-subject trial gallery: a KaraOne-shaped dataset (class labels, no words), a fold, and a scored held-out
//! subject.
//!
//! `cargo run -p the-verdict --example trial_gallery`
//!
//! It runs on a synthetic dataset built into a throwaway store, so it needs no data and takes no arguments. The
//! embeddings are planted (each class has a direction, each trial adds noise), so the retrieval is far above chance,
//! and the length floors, which cannot see a trial's class, sit at chance. Each step asserts what it prints.

use the_ir::{EventKind, StreamKind};
use the_store::{Cancel, Store};
use the_verdict::{
  Cosine, Embeddings, FloorInputs, FloorSpec, Gallery, GallerySpec, MetricName, Readings, ScoringContext, Stream,
  evaluate,
};
use the_view::{Epoch, Protocol, Signal, Split, View, testing};

/// The width of the planted embeddings.
const DIM: usize = 16;

/// One embedding per reading: its class's direction plus a little noise, both from counter-based streams.
fn embeddings(readings: &Readings) -> Result<Embeddings, the_verdict::VerdictError> {
  let mut noise = Stream::new(7, 0);
  let mut values = Vec::with_capacity(readings.len() * DIM);

  for row in 0..readings.len() {
    let mut direction = Stream::new(11, readings.stimulus(row));

    values.extend((0..DIM).map(|_| (direction.unit() - 0.5) + 0.3 * (noise.unit() - 0.5)));
  }

  Embeddings::new(values, DIM)
}

/// Runs each step in a fresh store under a temporary directory in `res/tmp`, removed at the end.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let scratch = testing::tempdir()?;
  let store = Store::open(scratch.path().join("store"))?;

  // 1. A dataset of trials: five subjects imagine four classes; the label is the stimulus.
  testing::trial_cohort(&store, "trials")?;

  let view = View::open(&store, "trials")?;
  let stream = view.stream(StreamKind::Neural)?.to_owned();
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, stream))?;
  let masks = view.masks(&epochs, EventKind::Trial)?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;

  // 2. The first fold holds one subject out. Its readings are the queries; every reading is a candidate, and a
  //    cross-reader gallery leaves out a query's own subject.
  let frame = view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?;
  let found = Readings::from_frame(&view, &frame, &Cancel::new())?;
  let selection = found.selection()?;
  let readings = &found.readings;

  println!(
    "1. {} readings of {} subjects; fold 0 holds {} out: {} queries",
    readings.len(),
    readings.subjects().len(),
    splits.folds()[0].held_out,
    selection.queries.len()
  );

  // 3. Score the planted embeddings against the brain-free floors on that one gallery.
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReader,
    readings,
    &selection.queries,
    &selection.gallery,
  )?;
  let embeddings = embeddings(readings)?;
  let cosine = Cosine::new(&gallery, &embeddings, &embeddings)?;
  let context = ScoringContext {
    dataset: "synthetic trials".into(),
    ..ScoringContext::default()
  };

  let floors = [FloorSpec::Length { tol: 0 }];
  let card = evaluate(
    &gallery,
    readings,
    &cosine,
    &floors,
    &FloorInputs::default(),
    &context,
    &Cancel::new(),
  )?;
  let top1 = card.metric(MetricName::Top(1)).ok_or("top-1")?;

  println!("2. {top1}");

  assert!(top1.value > 2.0 * top1.chance, "the planted classes are found");
  assert_eq!(top1.basis.queries.excluded_no_positive, 0);
  assert!(
    top1.floors.iter().all(|floor| floor.cleared),
    "a length floor cannot see a trial's class"
  );

  Ok(())
}
