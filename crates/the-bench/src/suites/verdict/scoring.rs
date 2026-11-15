//! Scoring: the blocked cosine against a plain loop over the same queries, and the tie kernel on its own.

use rayon::prelude::*;
use the::store::Cancel;
use the::verdict::{Cosine, Gallery, GallerySpec, KS, NORM_EPSILON, Normalised, Ranking, first_hit_under_ties, rank};

use super::data::{Cohort, Shape};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::lazily;

/// How far two scorers' mean top-1 may differ: they sum the same products in another order.
const AGREE: f64 = 1e-9;

/// Candidates of the kernel benchmark's one query.
const CANDIDATES: usize = 8_000;

/// The mean of a per-query column.
fn mean(values: &[f64]) -> f64 {
  values.iter().sum::<f64>() / f64::from(u32::try_from(values.len().max(1)).unwrap_or(u32::MAX))
}

/// The mean top-1 of a ranking.
fn top1(ranking: &Ranking) -> f64 {
  mean(ranking.hits(1).unwrap_or_default())
}

/// Checks that a ranking scored `queries` of them and found the planted signal.
fn found(ranking: &Ranking, queries: usize) -> Result<(), BenchError> {
  let chance = mean(ranking.chance_hits(1).unwrap_or_default());

  check(
    ranking.scored() == queries && top1(ranking) > 2.0 * chance,
    "every query is scored, and the planted texts are found well above chance",
  )
}

/// The folds a sweep benchmark scores: each of the first subjects held out in turn.
const SWEEP_FOLDS: u32 = 3;

/// The cross-reader gallery of `queries` among every reading of `cohort`.
fn gallery(cohort: &Cohort, queries: &[usize]) -> Result<Gallery, BenchError> {
  Ok(Gallery::cross_reader(
    GallerySpec::CrossReader,
    &cohort.readings,
    queries,
    &cohort.readings.all_rows(),
  )?)
}

/// The queries and gallery of each fold of a sweep over the first subjects.
fn sweep_folds(cohort: &Cohort) -> Result<Vec<(Vec<usize>, Gallery)>, BenchError> {
  (0..SWEEP_FOLDS.min(u32::try_from(cohort.readings.subjects().len()).unwrap_or(0)))
    .map(|subject| {
      let queries = cohort.readings.rows_of(subject);
      let gallery = gallery(cohort, &queries)?;

      Ok((queries, gallery))
    })
    .collect()
}

/// What a plain loop does for one query: a dot product with every other subject's reading, then the kernel.
///
/// Returns the query's probability of a hit at 1.
fn plain_query(cohort: &Cohort, normalised: &the::verdict::Embeddings, query: usize) -> Result<f64, BenchError> {
  let readings = &cohort.readings;
  let (subject, stimulus) = (readings.subject(query), readings.stimulus(query));
  let vector = normalised.row(query);

  let mut scores = Vec::with_capacity(readings.len());
  let mut positives = Vec::with_capacity(readings.len());

  for candidate in 0..readings.len() {
    if readings.subject(candidate) == subject {
      continue;
    }

    scores.push(
      normalised
        .row(candidate)
        .iter()
        .zip(vector)
        .map(|(a, b)| a * b)
        .sum::<f64>(),
    );
    positives.push(readings.stimulus(candidate) == stimulus);
  }

  Ok(
    first_hit_under_ties(&scores, &positives, &KS)?
      .hit_at
      .first()
      .copied()
      .unwrap_or(0.0),
  )
}

/// The sweep benchmarks: `scoring/loso/*`, a leave-one-subject-out sweep with and without a shared archive.
fn sweeps(suite: &mut Suite, shape: Shape, cohort: &mut Option<Cohort>) -> Result<(), BenchError> {
  let cancel = Cancel::new();

  // A leave-one-subject-out sweep builds each fold's cosine from the raw vectors: the universe is gathered and
  // normalised once per fold.
  suite.bench("scoring/loso/fresh", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let folds = sweep_folds(cohort)?;

    b.throughput_items(folds.iter().map(|(queries, _)| queries.len() as u64).sum());
    b.samples(5);

    b.try_iter(|| {
      for (queries, gallery) in &folds {
        let cosine = Cosine::new(gallery, &cohort.embeddings, &cohort.embeddings)?;

        found(&rank(gallery, &cosine, &KS, &cancel)?, queries.len())?;
      }

      Ok(())
    })
  })?;

  // The same sweep with the archive normalised once: a fold copies only its own queries.
  suite.bench("scoring/loso/shared", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let folds = sweep_folds(cohort)?;
    let shared = Normalised::new(cohort.embeddings.clone());

    b.throughput_items(folds.iter().map(|(queries, _)| queries.len() as u64).sum());
    b.samples(5);

    b.try_iter(|| {
      for (queries, gallery) in &folds {
        let cosine = Cosine::from_normalised(gallery, &shared, &shared)?;

        found(&rank(gallery, &cosine, &KS, &cancel)?, queries.len())?;
      }

      Ok(())
    })
  })?;

  Ok(())
}

/// The scoring benchmarks: `scoring/*`.
pub(super) fn benchmarks(suite: &mut Suite, shape: Shape, cohort: &mut Option<Cohort>) -> Result<(), BenchError> {
  let cancel = Cancel::new();

  suite.bench("scoring/cross-reader/fold", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let queries = cohort.fold_queries();
    let gallery = gallery(cohort, &queries)?;

    b.throughput_items(queries.len() as u64);

    b.try_iter(|| {
      let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
      let ranking = rank(&gallery, &cosine, &KS, &cancel)?;

      found(&ranking, queries.len())?;

      Ok(ranking)
    })
  })?;

  sweeps(suite, shape, cohort)?;

  suite.bench("scoring/cross-reader/all", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let queries = cohort.readings.all_rows();
    let gallery = gallery(cohort, &queries)?;

    b.throughput_items(queries.len() as u64);

    // The whole cohort against itself is a dozen folds' work: a few samples are enough to read it.
    b.samples(3);

    b.try_iter(|| {
      let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
      let ranking = rank(&gallery, &cosine, &KS, &cancel)?;

      found(&ranking, queries.len())?;

      Ok(ranking)
    })
  })?;

  suite.bench("scoring/cross-reader/plain-loop", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let queries = cohort.fold_queries();
    let reference = reference_top1(cohort, &queries, &cancel)?;

    b.throughput_items(queries.len() as u64);
    b.samples(3);

    b.try_iter(|| {
      let normalised = cohort.embeddings.normalised(NORM_EPSILON);
      let hits = queries
        .iter()
        .map(|&query| plain_query(cohort, &normalised, query))
        .collect::<Result<Vec<f64>, _>>()?;

      check(
        (mean(&hits) - reference).abs() < AGREE,
        "the plain loop reaches the library's answer",
      )?;

      Ok(hits)
    })
  })?;

  suite.bench("scoring/cross-reader/plain-parallel", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let queries = cohort.fold_queries();
    let reference = reference_top1(cohort, &queries, &cancel)?;

    b.throughput_items(queries.len() as u64);
    b.samples(3);

    b.try_iter(|| {
      let normalised = cohort.embeddings.normalised(NORM_EPSILON);
      let hits = queries
        .par_iter()
        .map(|&query| plain_query(cohort, &normalised, query))
        .collect::<Result<Vec<f64>, _>>()?;

      check(
        (mean(&hits) - reference).abs() < AGREE,
        "the parallel plain loop reaches the library's answer",
      )?;

      Ok(hits)
    })
  })?;

  suite.bench("scoring/kernel/ties", |b| {
    // Nine score levels, so a block of about 900 candidates ties with the best positive.
    let scores: Vec<f64> = (0..CANDIDATES)
      .map(|candidate| f64::from(u8::try_from(candidate % 9).unwrap_or(0)))
      .collect();
    let positives: Vec<bool> = (0..CANDIDATES).map(|candidate| candidate % 500 == 3).collect();

    b.throughput_items(CANDIDATES as u64);

    b.try_iter(|| {
      let hit = first_hit_under_ties(&scores, &positives, &KS)?;

      check(
        hit.rank > 1.0 && hit.rank.is_finite(),
        "the tied block is ranked in expectation",
      )?;

      Ok(hit)
    })
  })
}

/// The mean top-1 the library gets on `queries`: what a plain loop must agree with.
fn reference_top1(cohort: &Cohort, queries: &[usize], cancel: &Cancel) -> Result<f64, BenchError> {
  let gallery = gallery(cohort, queries)?;
  let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;

  Ok(top1(&rank(&gallery, &cosine, &KS, cancel)?))
}
