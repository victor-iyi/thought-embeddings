//! A leave-one-subject-out reading gallery: sentences with word counts, a length-band gallery in every fold, floors
//! kept in the store, and a summary over the folds.
//!
//! `cargo run -p the-verdict --example reading_gallery`
//!
//! It runs on a synthetic reading dataset built into a throwaway store, so it needs no data and takes no arguments.
//! Its floors are ranked once: the second pass finds every one in the store. Each step asserts what it prints.

use the_ir::{EventKind, StreamKind};
use the_store::{Cancel, Store};
use the_verdict::{
  Cosine, Embeddings, Fit, FloorCache, FloorInputs, FloorSpec, Gallery, GallerySpec, LosoSummary, Readings, Scorecard,
  ScoringContext, Stream, frame_readings, rank, scorecard,
};
use the_view::testing::CohortSize;
use the_view::{Epoch, Protocol, Signal, Split, View, testing};

/// The width of the planted embeddings.
const DIM: usize = 16;

/// Five subjects each read six sentences of four words, in two tasks.
const SIZE: CohortSize = CohortSize {
  subjects: 5,
  sentences: 6,
  words: 4,
  channels: 2,
};

/// One embedding per reading: its sentence's direction plus a little noise.
fn embeddings(readings: &Readings) -> Result<Embeddings, the_verdict::VerdictError> {
  let mut noise = Stream::new(5, 0);
  let mut values = Vec::with_capacity(readings.len() * DIM);

  for row in 0..readings.len() {
    let mut direction = Stream::new(13, readings.stimulus(row));

    values.extend((0..DIM).map(|_| (direction.unit() - 0.5) + 0.4 * (noise.unit() - 0.5)));
  }

  Embeddings::new(values, DIM)
}

/// Runs each step in a fresh store under a temporary directory in `res/tmp`, removed at the end.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let scratch = testing::tempdir()?;
  let store = Store::open(scratch.path().join("store"))?;

  testing::cohort(&store, "cohort", SIZE)?;

  let view = View::open(&store, "cohort")?;
  let stream = view.stream(StreamKind::Neural)?.to_owned();
  let epochs = view.epochs(&Epoch::new(EventKind::Sentence, stream))?;
  let masks = view.masks(&epochs, EventKind::Sentence)?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
  let base = view.frame(&epochs, &Signal::default())?;

  let context = ScoringContext {
    dataset: "synthetic reading".into(),
    ..ScoringContext::default()
  };

  let cancel = Cancel::new();
  let floors = [FloorSpec::Length { tol: 0 }, FloorSpec::Length { tol: 1 }];
  let spec = GallerySpec::CrossReaderLengthBand { tol: 1 };

  // Each pass scores every fold: its readings and floors come from the store when an earlier pass made them.
  for pass in 1..=2 {
    let mut cards: Vec<Scorecard> = Vec::new();
    let mut hits = 0;
    let mut made = 0;

    for fold in 0..splits.folds().len() {
      let frame = base.clone().fold(&masks, &splits, fold)?;
      let stored = frame_readings(&store, &view, &frame, &cancel)?;
      let readings = &stored.readings.readings;
      let selection = stored.readings.selection()?;
      let gallery = Gallery::cross_reader(spec, readings, &selection.queries, &selection.gallery)?;

      let cached = FloorCache::new(&store).rankings(&floors, &gallery, &FloorInputs::default(), &Fit::None, &cancel)?;

      hits += cached.hits;
      made += cached.made;

      let embeddings = embeddings(readings)?;
      let cosine = Cosine::new(&gallery, &embeddings, &embeddings)?;
      let ranking = rank(&gallery, &cosine, &the_verdict::KS, &cancel)?;

      cards.push(scorecard(
        &gallery,
        readings,
        &ranking,
        &cached.rankings,
        &context,
        &cancel,
      )?);
    }

    let summary = LosoSummary::from_folds(&cards)?;
    let top1 = summary.spreads.first().ok_or("a top-1 spread")?;

    // The summary prints with the basis its folds share and each fold's own.
    println!("{pass}. {summary}");
    println!("floors: {made} made, {hits} found");

    assert!(
      top1.mean > top1.chance,
      "the planted sentences are found in every fold on average"
    );

    // The first pass makes every floor, the second only finds them.
    assert_eq!((made == 0, hits == 0), (pass == 2, pass == 1));
  }

  Ok(())
}
