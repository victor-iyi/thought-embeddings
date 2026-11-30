//! The bootstrap behind every interval, the scorecard that uses it for every metric and floor, the bits bound over
//! held-out subjects, and the whole-subject sign flip.

use the::store::Cancel;
use the::verdict::{
  BITS_ALPHA, BITS_CUTS, Bits, Bootstrap, ClusterKey, ClusteredHits, Cosine, FlipOptions, FloorSpec, Gallery,
  GallerySpec, KS, Ranking, Residual, ScoringContext, SubjectBlocks, bits_lower_bound, bootstrap_interval,
  floor_ranking, paired_bootstrap_interval, rank, scorecard, subject_sign_flip,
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

/// The subjects, stimuli and width of the sign-flip benchmark: `2^15` patterns over a Gram of 16 subjects.
const FLIP_SHAPE: (usize, usize, usize) = (16, 64, 32);

/// The statistics benchmarks: `stats/*`, `scorecard/*`, `bits/*` and `flip/*`.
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
  })?;

  suite.bench("bits/lower-bound/all", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let readings = &cohort.readings;
    let rows = readings.all_rows();
    let gallery = Gallery::cross_reader(GallerySpec::CrossReader, readings, &rows, &rows)?;
    let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
    let ranking = rank(&gallery, &cosine, &BITS_CUTS, &cancel)?;
    let cluster: Vec<u32> = ranking.rows.iter().map(|&row| readings.subject(row as usize)).collect();
    let models = vec!["one model"; readings.subjects().len()];

    // Every query, clustered by subject: one pass per cut, then a bound per cut and the majorant.
    b.throughput_items(ranking.scored() as u64);

    b.try_iter(|| {
      let bits = bits_lower_bound(
        &ClusteredHits {
          key: ClusterKey::Subject,
          cluster: &cluster,
          models: &models,
          candidates: &ranking.candidates,
          ks: &ranking.ks,
          hit_at: &ranking.hit_at,
          chance: Some(&ranking.chance.hit_at),
        },
        BITS_ALPHA,
      );

      check(
        matches!(bits, Bits::Bound(_)),
        "every subject is a cluster of one model",
      )?;

      Ok(bits)
    })
  })?;

  suite.bench("flip/exact/16-subjects", |b| {
    let (subjects, stimuli, dim) = FLIP_SHAPE;
    let names: Vec<String> = (0..subjects).map(|s| format!("S{s}")).collect();

    // A shared pattern plus a subject's own, both from a fixed integer mix: no draw, the same every run.
    let values: Vec<f64> = (0..subjects * stimuli * dim)
      .map(|at| {
        let own = u32::try_from((at.wrapping_mul(2_654_435_761) >> 7) % 97).unwrap_or(0);
        let shared = u32::try_from((at % (stimuli * dim)).wrapping_mul(40_503) % 31).unwrap_or(0);

        (f64::from(own) - 48.0) / 48.0 + (f64::from(shared) - 15.0) / 60.0
      })
      .collect();
    let blocks = SubjectBlocks {
      subjects: &names,
      stimuli,
      dim,
      values: &values,
    };
    let options = FlipOptions::default();

    b.throughput_items(1 << (subjects - 1));

    b.try_iter(|| {
      let test = subject_sign_flip(&blocks, &Residual::Mean, &options, &cancel)?;

      check(
        test.exact && test.patterns == 1 << (subjects - 1),
        "every pattern enumerated",
      )?;

      Ok(test)
    })
  })
}
