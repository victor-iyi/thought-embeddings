//! The length probe: it finds a planted length signal, its permuted control does not, and it refuses a train split
//! that saw a query. The grouped probe: it finds a planted class or value, scores noise at chance, cannot memorise a
//! group's label, and gives the same numbers on any number of threads.

mod common;

use common::fold::TestResult;
use the_store::Cancel;
use the_verdict::{
  Embeddings, Fit, GroupedProbe, GroupedRequest, Grouping, ProbeLabels, ProbeMetric, ProbeTarget, Readings, Stream,
  VerdictError, grouped_probe, length_probe,
};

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

/// 300 rows in 60 groups of five, with three classes and eight features: when `planted`, the first three are the
/// class's indicator with noise of width `noise`; every other value is noise.
fn class_case(planted: bool, noise: f64) -> Result<(Embeddings, ProbeLabels, Vec<u64>), VerdictError> {
  let mut draw = Stream::new(31, 0);
  let classes: Vec<u32> = (0..300_u32).map(|row| row % 3).collect();
  let values: Vec<f64> = classes
    .iter()
    .flat_map(|&class| {
      (0..8_u32)
        .map(|at| match (planted && at < 3, at == class) {
          (true, true) => 1.0 + noise * (draw.unit() - 0.5),
          (true, false) => noise * (draw.unit() - 0.5),
          (false, _) => draw.unit() - 0.5,
        })
        .collect::<Vec<_>>()
    })
    .collect();
  let groups = (0..300).map(|row| row / 5).collect();

  Ok((
    Embeddings::new(values, 8)?,
    ProbeLabels::Classes(classes.into_iter().map(Some).collect()),
    groups,
  ))
}

/// Runs a grouped probe of every row of `features`.
fn probe_all(features: &Embeddings, labels: &ProbeLabels, groups: &[u64]) -> Result<GroupedProbe, VerdictError> {
  let rows: Vec<usize> = (0..features.len()).collect();

  grouped_probe(
    &GroupedRequest {
      target: ProbeTarget::Subject,
      features,
      rows: &rows,
      labels,
      groups,
      grouping: Grouping::Stimulus,
    },
    &Cancel::new(),
  )
}

#[test]
fn the_grouped_probe_finds_a_planted_class_and_scores_noise_at_chance() -> TestResult {
  let (planted, labels, groups) = class_case(true, 0.5)?;
  let found = probe_all(&planted, &labels, &groups)?;

  assert_eq!(
    (found.metric, found.classes, found.rows, found.groups),
    (ProbeMetric::BalancedAccuracy, 3, 300, 60)
  );
  assert!(
    (found.chance - 1.0 / 3.0).abs() < 1e-12,
    "balanced chance is one over the classes"
  );
  assert!(found.value > 0.8, "planted: {}", found.value);
  assert!(
    found.p_permutation <= 0.01 + 1e-12,
    "planted p: {}",
    found.p_permutation
  );
  assert!(
    found.ci.low <= found.value && found.value <= found.ci.high,
    "{:?}",
    found.ci
  );

  let (noise, labels, groups) = class_case(false, 0.0)?;
  let blind = probe_all(&noise, &labels, &groups)?;

  assert!((blind.value - blind.chance).abs() < 0.1, "noise: {}", blind.value);
  assert!(blind.p_permutation > 0.05, "noise p: {}", blind.p_permutation);
  assert!(
    blind.ci.low < blind.chance,
    "the interval of noise reaches chance: {:?}",
    blind.ci
  );

  Ok(())
}

#[test]
fn a_grouped_probe_cannot_memorise_a_label_that_only_its_group_identity_carries() -> TestResult {
  // Each group has its own random direction and its own random class: a probe that saw the group's other rows would
  // read its class off the direction, but a group is never on both sides of a fold.
  let mut draw = Stream::new(37, 0);
  let directions: Vec<Vec<f64>> = (0..60).map(|_| (0..16).map(|_| draw.unit() - 0.5).collect()).collect();
  let group_class: Vec<u32> = (0..60).map(|_| u32::from(draw.coin())).collect();
  let group_of: Vec<usize> = (0..300).map(|row| row / 5).collect();
  let groups: Vec<u64> = group_of.iter().map(|&group| group as u64).collect();
  let values: Vec<f64> = group_of
    .iter()
    .flat_map(|&group| {
      directions[group]
        .iter()
        .map(|value| value + 0.01 * (draw.unit() - 0.5))
        .collect::<Vec<_>>()
    })
    .collect();
  let labels = ProbeLabels::Classes(group_of.iter().map(|&group| Some(group_class[group])).collect());

  let probe = probe_all(&Embeddings::new(values, 16)?, &labels, &groups)?;

  assert!(probe.value < 0.7, "memorised: {}", probe.value);
  assert!(probe.p_permutation > 0.01, "memorised p: {}", probe.p_permutation);

  Ok(())
}

#[test]
fn a_grouped_regression_probe_finds_a_planted_value_with_r2() -> TestResult {
  let mut draw = Stream::new(41, 0);
  let targets: Vec<f64> = (0..200).map(|row| f64::from(row % 10)).collect();
  let values: Vec<f64> = targets
    .iter()
    .flat_map(|&target| [target + 0.5 * (draw.unit() - 0.5), draw.unit(), draw.unit()])
    .collect();
  let labels = ProbeLabels::Values(targets.iter().map(|&target| Some(target)).collect());
  let groups: Vec<u64> = (0..200).map(|row| row / 4).collect();

  let probe = probe_all(&Embeddings::new(values, 3)?, &labels, &groups)?;

  assert_eq!((probe.metric, probe.chance, probe.classes), (ProbeMetric::R2, 0.0, 0));
  assert!(probe.value > 0.9, "planted: {}", probe.value);
  assert!(probe.p_permutation <= 0.01 + 1e-12);

  Ok(())
}

#[test]
fn a_grouped_probe_gives_the_same_numbers_on_one_and_eight_threads() -> TestResult {
  let (planted, labels, groups) = class_case(true, 2.0)?;

  let one = common::on_pool(1, || probe_all(&planted, &labels, &groups))?;
  let eight = common::on_pool(8, || probe_all(&planted, &labels, &groups))?;

  assert_eq!(one, eight);
  assert_eq!(one.replicates, eight.replicates);

  Ok(())
}

#[test]
fn a_grouped_probe_refuses_one_class_or_one_group() -> TestResult {
  let features = Embeddings::new(vec![0.0, 1.0, 2.0, 3.0], 1)?;
  let rows = [0, 1, 2, 3];
  let request = |labels: &ProbeLabels, groups: &[u64]| {
    grouped_probe(
      &GroupedRequest {
        target: ProbeTarget::Task,
        features: &features,
        rows: &rows,
        labels,
        groups,
        grouping: Grouping::WordType,
      },
      &Cancel::new(),
    )
  };

  let one_class = ProbeLabels::Classes(vec![Some(1); 4]);
  assert!(matches!(
    request(&one_class, &[1, 2, 3, 4]),
    Err(VerdictError::NotApplicable(_))
  ));

  let two_classes = ProbeLabels::Classes(vec![Some(0), Some(1), Some(0), Some(1)]);
  assert!(matches!(
    request(&two_classes, &[7, 7, 7, 7]),
    Err(VerdictError::NotApplicable(_))
  ));
  assert!(matches!(request(&two_classes, &[7, 7]), Err(VerdictError::Shape(_))));

  Ok(())
}
