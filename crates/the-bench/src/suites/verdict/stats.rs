//! The bootstrap behind every interval, and the scorecard that uses it for every metric and floor.

use the::store::Cancel;
use the::verdict::{
  Bootstrap, Cosine, FloorSpec, Gallery, GallerySpec, KS, Ranking, ScoringContext, bootstrap_interval, floor_ranking,
  paired_bootstrap_interval, rank, scorecard,
};

use super::data::{Cohort, Shape};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::lazily;

/// The floors of a fold with their rankings.
type Floors = Vec<(FloorSpec, Ranking)>;

/// The fold's gallery, its model ranking and three length floors' rankings.
fn fold(cohort: &Cohort, cancel: &Cancel) -> Result<(Gallery, Ranking, Floors), BenchError> {
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReader,
    &cohort.readings,
    &cohort.fold_queries(),
    &cohort.readings.all_rows(),
  )?;

  let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
  let ranking = rank(&gallery, &cosine, &KS, cancel)?;

  let floors = (0..3)
    .map(|tol| {
      let spec = FloorSpec::Length { tol };
      let floor = floor_ranking(
        &spec,
        &gallery,
        &the::verdict::FloorInputs::default(),
        &the::verdict::Fit::None,
        cancel,
      )?;

      Ok((spec, floor))
    })
    .collect::<Result<_, BenchError>>()?;

  Ok((gallery, ranking, floors))
}

/// The statistics benchmarks: `stats/*` and `scorecard/*`.
pub(super) fn benchmarks(suite: &mut Suite, shape: Shape, cohort: &mut Option<Cohort>) -> Result<(), BenchError> {
  let cancel = Cancel::new();
  let options = Bootstrap::default();

  suite.bench("stats/bootstrap/2000", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let (_, ranking, _) = fold(cohort, &cancel)?;

    b.throughput_items(u64::from(options.resamples));

    b.try_iter(|| {
      let interval = bootstrap_interval(&ranking.rank_percentile, &options, &cancel)?;

      check(interval.low <= interval.high, "an interval has its bounds in order")?;

      Ok(interval)
    })
  })?;

  suite.bench("stats/bootstrap/paired/2000", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let (_, ranking, floors) = fold(cohort, &cancel)?;
    let floor = &floors.first().ok_or_else(|| BenchError::Check("a floor".to_owned()))?.1;

    b.throughput_items(u64::from(options.resamples));

    b.try_iter(|| {
      let interval = paired_bootstrap_interval(&ranking.rank_percentile, &floor.rank_percentile, &options, &cancel)?;

      check(interval.low <= interval.high, "an interval has its bounds in order")?;

      Ok(interval)
    })
  })?;

  suite.bench("scorecard/fold", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let (gallery, ranking, floors) = fold(cohort, &cancel)?;
    let context = ScoringContext {
      dataset: "synthetic".to_owned(),
      ..ScoringContext::default()
    };

    // Five metrics, each with its own interval and one paired interval per floor.
    b.throughput_items(5);

    b.try_iter(|| {
      let card = scorecard(&gallery, &cohort.readings, &ranking, &floors, &context, &cancel)?;

      check(
        card.metrics.len() == 5 && card.metrics.iter().all(|metric| metric.floors.len() == 3),
        "five metrics, each against three floors",
      )?;

      Ok(card)
    })
  })
}
