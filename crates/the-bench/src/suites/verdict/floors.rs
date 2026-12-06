//! The brain-free floors on a fold, and one found in the store.

use the::store::{Cancel, Outcome};
use the::verdict::{
  Fit, FloorCache, FloorInputs, FloorSpec, Gallery, GallerySpec, Ranking, SignatureKind, floor_ranking,
};

use super::data::{Cohort, Shape};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::lazily;

/// The fold's reader gallery, in a one-word band: what a length floor is asked about.
fn gallery(cohort: &Cohort) -> Result<Gallery, BenchError> {
  Ok(Gallery::cross_reader(
    GallerySpec::CrossReaderLengthBand { tol: 1 },
    &cohort.readings,
    &cohort.fold_queries(),
    &cohort.readings.all_rows(),
  )?)
}

/// Checks that a floor ranked every query the gallery can score.
fn ranked(ranking: &Ranking, gallery: &Gallery) -> Result<(), BenchError> {
  check(
    ranking.scored() + ranking.excluded_no_positive == gallery.query_count() && ranking.scored() > 0,
    "the floor ranks the queries the gallery can score",
  )
}

/// The floor benchmarks: `floors/*`.
pub(super) fn benchmarks(suite: &mut Suite, shape: Shape, cohort: &mut Option<Cohort>) -> Result<(), BenchError> {
  let cancel = Cancel::new();
  let length = FloorSpec::Length { tol: 1 };

  suite.bench("floors/length/fold", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let gallery = gallery(cohort)?;

    b.throughput_items(gallery.query_count() as u64);

    b.try_iter(|| {
      let ranking = floor_ranking(&length, &gallery, &FloorInputs::default(), &Fit::None, &cancel)?;

      ranked(&ranking, &gallery)?;

      Ok(ranking)
    })
  })?;

  suite.bench("floors/position/fold", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let gallery = gallery(cohort)?;

    b.throughput_items(gallery.query_count() as u64);

    b.try_iter(|| {
      let ranking = floor_ranking(
        &FloorSpec::Position,
        &gallery,
        &FloorInputs::default(),
        &Fit::None,
        &cancel,
      )?;

      ranked(&ranking, &gallery)?;

      Ok(ranking)
    })
  })?;

  suite.bench("floors/signature/fold", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let gallery = gallery(cohort)?;
    let spec = FloorSpec::Signature {
      kind: SignatureKind::Total,
    };
    let inputs = FloorInputs {
      pieces: Some(&cohort.pieces),
      features: Vec::new(),
    };

    b.throughput_items(gallery.query_count() as u64);

    b.try_iter(|| {
      let ranking = floor_ranking(&spec, &gallery, &inputs, &Fit::None, &cancel)?;

      ranked(&ranking, &gallery)?;

      Ok(ranking)
    })
  })?;

  suite.bench("floors/cache/hit", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let gallery = gallery(cohort)?;
    let store = b.scratch_store()?;

    let cache = FloorCache::new(&store);
    let inputs = FloorInputs::default();
    let first = cache.ranking(&length, &gallery, &inputs, &Fit::None, &cancel)?;

    check(first.outcome == Outcome::Created, "the first ask ranks the floor")?;

    b.throughput_items(gallery.query_count() as u64);

    b.try_iter(|| {
      let again = cache.ranking(&length, &gallery, &inputs, &Fit::None, &cancel)?;

      check(
        again.outcome == Outcome::Hit && again.ranking == first.ranking,
        "the floor is found in the store, not ranked again",
      )?;

      Ok(again)
    })
  })
}
