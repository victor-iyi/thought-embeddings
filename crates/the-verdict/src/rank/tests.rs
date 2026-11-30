//! Tests of [`rank_many`]: each source's ranking equals [`rank`]'s bit for bit, and each query's candidates are
//! listed once for all sources.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

use the_store::Cancel;

use super::*;
use crate::floor::fixture::{Cohort, on_threads, ranking_bits};
use crate::floor::source;
use crate::{Cosine, Fit, FloorSpec, GallerySpec, Precomputed, SignatureKind};

/// A source that scores every candidate 0 and counts the blocks it fills.
struct Spy {
  /// Its shape.
  shape: (usize, usize),
  /// Blocks filled.
  fills: AtomicUsize,
}

impl ScoreSource for Spy {
  fn fill(&self, _: Range<usize>, out: &mut [f64]) {
    self.fills.fetch_add(1, Ordering::Relaxed);
    out.fill(0.0);
  }

  fn shape(&self) -> (usize, usize) {
    self.shape
  }
}

/// The cosine of `gallery` as a matrix the caller computed.
fn precomputed(gallery: &Gallery, cosine: &Cosine) -> Precomputed {
  let mut values = vec![0.0; gallery.query_count() * gallery.universe_len()];

  cosine.fill(0..gallery.query_count(), &mut values);

  Precomputed::new(values, gallery.universe_len()).unwrap_or_else(|error| panic!("{error}"))
}

#[test]
fn rank_many_equals_rank_of_each_source() -> Result<(), VerdictError> {
  let cohort = Cohort::of(5, 40);
  let gallery = cohort.gallery(GallerySpec::CrossReader);
  let inputs = cohort.inputs();
  let cosine = Cosine::from_normalised(&gallery, &cohort.vectors, &cohort.vectors)?;
  let matrix = precomputed(&gallery, &cosine);
  let floors = [
    FloorSpec::Length { tol: 0 },
    FloorSpec::Length { tol: 2 },
    FloorSpec::Signature {
      kind: SignatureKind::Total,
    },
  ]
  .map(|spec| source(&spec, &gallery, &inputs, &Fit::None));
  let [length0, length2, signature] = floors;
  let (length0, length2, signature) = (length0?, length2?, signature?);
  let sources: [&dyn ScoreSource; 5] = [&cosine, &matrix, &*length0, &*length2, &*signature];
  let mut compared = 0;

  for threads in [1, 4] {
    // A budget of one byte holds one row per task per source; the default holds whole blocks.
    for budget in [1, SCORE_BUDGET_BYTES] {
      let (many, each) = on_threads(threads, || {
        let many = rank_many_with_budget(&gallery, &sources, &KS, &Cancel::new(), budget);
        let each: Result<Vec<Ranking>, VerdictError> = sources
          .iter()
          .map(|&source| rank_with_budget(&gallery, source, &KS, &Cancel::new(), budget))
          .collect();

        (many, each)
      });
      let (many, each) = (many?, each?);

      assert_eq!(many.len(), sources.len());

      for (found, want) in many.iter().zip(&each) {
        assert_eq!(found, want, "{threads} threads, budget {budget}");
        assert_eq!(
          ranking_bits(found),
          ranking_bits(want),
          "{threads} threads, budget {budget}"
        );
        compared += 1;
      }
    }
  }

  assert_eq!(compared, 4 * sources.len());

  Ok(())
}

#[test]
fn rank_many_lists_each_querys_candidates_once() -> Result<(), VerdictError> {
  let cohort = Cohort::small();
  let gallery = cohort.gallery(GallerySpec::CrossReader);
  let inputs = cohort.inputs();
  let cosine = Cosine::from_normalised(&gallery, &cohort.vectors, &cohort.vectors)?;
  let floors: Vec<Box<dyn ScoreSource>> = crate::FloorSpec::defaults(&inputs)
    .iter()
    .take(6)
    .map(|spec| source(spec, &gallery, &inputs, &Fit::None))
    .collect::<Result<_, _>>()?;
  let sources: Vec<&dyn ScoreSource> = std::iter::once(&cosine as &dyn ScoreSource)
    .chain(floors.iter().map(|floor| &**floor))
    .collect();
  let queries = gallery.query_count();

  let together = AtomicUsize::new(0);
  rank_many_counted(&gallery, &sources, &KS, &Cancel::new(), SCORE_BUDGET_BYTES, &together)?;

  let apart = AtomicUsize::new(0);

  for &source in &sources {
    rank_counted(&gallery, source, &KS, &Cancel::new(), SCORE_BUDGET_BYTES, &apart)?;
  }

  let (together, apart) = (together.into_inner(), apart.into_inner());

  println!(
    "{} sources, {queries} queries: {together} candidate passes together, {apart} one by one",
    sources.len()
  );
  assert_eq!(sources.len(), 7);
  assert_eq!(together, queries);
  assert_eq!(apart, 7 * queries);

  Ok(())
}

#[test]
fn rank_many_refuses_a_misshapen_source_before_filling_any() {
  let cohort = Cohort::small();
  let gallery = cohort.gallery(GallerySpec::CrossReader);
  let shape = (gallery.query_count(), gallery.universe_len());
  let good = Spy {
    shape,
    fills: AtomicUsize::new(0),
  };
  let narrow = Spy {
    shape: (shape.0, shape.1 - 1),
    fills: AtomicUsize::new(0),
  };
  let short = Spy {
    shape: (shape.0 - 1, shape.1),
    fills: AtomicUsize::new(0),
  };

  let refused = rank_many(&gallery, &[&good, &narrow, &short], &KS, &Cancel::new());

  let Err(VerdictError::Shape(message)) = refused else {
    panic!("a misshapen source is refused: {refused:?}");
  };

  assert!(message.contains(&format!("{} candidates", shape.1 - 1)), "{message}");
  assert_eq!(
    [&good, &narrow, &short].map(|spy| spy.fills.load(Ordering::Relaxed)),
    [0, 0, 0]
  );
}

#[test]
fn rank_many_of_no_sources_is_empty() -> Result<(), VerdictError> {
  let cohort = Cohort::small();
  let gallery = cohort.gallery(GallerySpec::CrossReader);

  assert_eq!(rank_many(&gallery, &[], &KS, &Cancel::new())?, Vec::<Ranking>::new());

  Ok(())
}

#[test]
fn a_cancelled_rank_many_stops_before_scoring() {
  let cohort = Cohort::small();
  let gallery = cohort.gallery(GallerySpec::CrossReader);
  let spy = Spy {
    shape: (gallery.query_count(), gallery.universe_len()),
    fills: AtomicUsize::new(0),
  };
  let cancel = Cancel::new();
  let passes = AtomicUsize::new(0);

  cancel.cancel();

  let stopped = rank_many_counted(&gallery, &[&spy, &spy], &KS, &cancel, SCORE_BUDGET_BYTES, &passes);

  assert!(matches!(stopped, Err(VerdictError::Cancelled)), "{stopped:?}");
  assert_eq!((spy.fills.into_inner(), passes.into_inner()), (0, 0));
}

#[test]
fn the_ranked_cut_offs_are_the_metrics_and_the_bits_cuts_rising() {
  let mut union: Vec<u32> = KS.iter().chain(crate::BITS_CUTS.iter()).copied().collect();
  union.sort_unstable();
  union.dedup();

  assert_eq!(union, super::RANKED);
}
