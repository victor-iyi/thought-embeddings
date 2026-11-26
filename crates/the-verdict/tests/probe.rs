//! The length probe: it finds a planted length signal, its permuted control does not, and it refuses a train split
//! that saw a query.

mod common;

use common::fold::TestResult;
use the_store::Cancel;
use the_verdict::{Embeddings, Fit, ProbeTarget, Readings, Stream, VerdictError, length_probe};

/// Four subjects reading 40 sentences of 4 to 8 words, with embeddings of eight values: the first is the word count
/// plus noise of width `signal_noise`, the rest pure noise.
fn length_case(signal_noise: f64) -> Result<(Readings, Embeddings), VerdictError> {
  let cohort = common::reading_cohort(4, 40, 0.0)?;
  let readings = cohort.readings;
  let mut draw = Stream::new(19, 0);
  let values: Vec<f64> = (0..readings.len())
    .flat_map(|row| {
      let length = f64::from(readings.length(row).unwrap_or(0));
      let first = length + signal_noise * (draw.unit() - 0.5);
      let rest: Vec<f64> = (0..7).map(|_| draw.unit() - 0.5).collect();

      std::iter::once(first).chain(rest)
    })
    .collect();

  Ok((readings, Embeddings::new(values, 8)?))
}

#[test]
fn the_length_probe_finds_a_planted_length_signal_and_its_permuted_control_does_not() -> TestResult {
  let (readings, embeddings) = length_case(1.0)?;
  let queries = readings.rows_of(0);
  let train: Vec<usize> = (1..4).flat_map(|subject| readings.rows_of(subject)).collect();

  let probe = length_probe(&embeddings, &readings, &train, &queries, &Cancel::new())?;

  assert_eq!(probe.target, ProbeTarget::Length);
  assert_eq!(
    serde_json::to_string(&probe.target)?,
    r#""length""#,
    "a stored report names the target as before"
  );
  assert_eq!((probe.fitted, probe.scored), (train.len(), queries.len()));
  assert_eq!(probe.fit, Fit::TrainSplit { rows: train.clone() });

  // Lengths 4 to 8 with noise of width 1 on the planted value: the regression explains most of the variance, and
  // the fit on shuffled lengths explains none of it.
  assert!(probe.r2 > 0.8, "planted: {}", probe.r2);
  assert!(probe.r2_control < 0.2, "permuted: {}", probe.r2_control);

  // The same probe on embeddings of pure noise finds nothing.
  let mut draw = Stream::new(23, 0);
  let noise = Embeddings::new((0..readings.len() * 8).map(|_| draw.unit() - 0.5).collect(), 8)?;
  let blind = length_probe(&noise, &readings, &train, &queries, &Cancel::new())?;

  assert!(blind.r2 < 0.2, "noise: {}", blind.r2);

  // The probe refuses a train split that holds a query or a query's subject.
  let leak: Vec<usize> = train.iter().copied().chain([queries[0]]).collect();
  assert!(matches!(
    length_probe(&embeddings, &readings, &leak, &queries, &Cancel::new()),
    Err(VerdictError::FitSawQueries(_))
  ));

  // A reading of the held-out subject that is not itself scored is refused too.
  let (unscored, scored) = queries.split_first().ok_or("queries")?;
  let same_subject: Vec<usize> = train.iter().copied().chain([*unscored]).collect();
  assert!(matches!(
    length_probe(&embeddings, &readings, &same_subject, scored, &Cancel::new()),
    Err(VerdictError::FitSawQueries(reason)) if reason.contains("held-out subject")
  ));

  Ok(())
}
