//! Tests of the statistics: reference bits from `CPython`, hand-computed intervals and thread-count invariance.

use super::*;

/// Runs `work` on a rayon pool of exactly `threads` threads.
fn on_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
  rayon::ThreadPoolBuilder::new()
    .num_threads(threads)
    .build()
    .unwrap_or_else(|error| panic!("a pool of {threads}: {error}"))
    .install(work)
}

#[test]
fn lgamma_matches_cpython_bit_for_bit() {
  // `math.lgamma(x).hex()` printed by CPython 3.14.
  let reference = [
    (0.5, "0x1.250d048e7a1c0p-1"),
    (1.5, "-0x1.eeb95b094c1a0p-4"),
    (3.0, "0x1.62e42fefa39ecp-1"),
    (4.7, "0x1.5e42861a0406cp+1"),
    (10.0, "0x1.99a8921a7f7cep+3"),
    (101.0, "0x1.6bbd47b7669b6p+8"),
    (701.0, "0x1.e63e6d37d0a2cp+11"),
    (8401.0, "0x1.07b3ba44f222bp+16"),
    (12345.5, "0x1.96163e32f65a5p+16"),
    (-2.5, "-0x1.ccbf9f5ed0f60p-5"),
  ];

  for (x, hex) in reference {
    assert_eq!(lgamma(x), parse_hex(hex), "lgamma({x})");
  }
}

#[test]
fn the_log_space_tail_matches_exact_rational_tails() {
  // Exact tails from rational arithmetic (`fractions.Fraction`, every term summed), rounded to f64.
  let exact = [
    (40_u64, 384_u64, 0.05, 1.229_666_086_674_427_7e-5),
    (5, 384, 0.015, 0.683_458_905_319_635_2),
  ];

  for (hits, n, p, tail) in exact {
    let summed = binomial_tail(hits, n, p);

    assert!(
      (summed - tail).abs() <= 1e-11 * tail,
      "{hits} of {n} at {p}: {summed} against {tail}"
    );
  }

  // Far below 1e-16, where one minus a lower sum would collapse, the upper sum keeps every digit.
  let small = binomial_tail(20, 700, 1.0 / 700.0);
  assert!(
    (small - 1.239_508_511_656_998_1e-19).abs() <= 1e-11 * small,
    "20 of 700 at 1/700: {small}"
  );
}

#[test]
fn the_log_space_tail_handles_its_edges() {
  assert_eq!(binomial_tail(0, 10, 0.3), 1.0);
  assert_eq!(binomial_tail(11, 10, 0.3), 0.0);
  assert_eq!(binomial_tail(3, 10, 0.0), 0.0);
  assert_eq!(binomial_tail(3, 10, 1.0), 1.0);
  assert!((binomial_tail(10, 10, 0.5) - 0.5_f64.powi(10)).abs() < 1e-18);
}

#[test]
fn round_half_even_is_bankers_rounding() {
  assert_eq!(round_half_even(0.5), 0.0);
  assert_eq!(round_half_even(1.5), 2.0);
  assert_eq!(round_half_even(-2.5), -2.0);
}

#[test]
fn quantile_interpolates_linearly_between_order_statistics() {
  let sorted = [1.0, 2.0, 4.0, 8.0, 16.0];

  // numpy.quantile([1, 2, 4, 8, 16], [0, 0.025, 0.3, 0.5, 0.975, 1]).
  assert_eq!(quantile(&sorted, 0.0), 1.0);
  assert!((quantile(&sorted, 0.025) - 1.1).abs() < 1e-15);
  assert!((quantile(&sorted, 0.3) - 2.4).abs() < 1e-15);
  assert_eq!(quantile(&sorted, 0.5), 4.0);
  assert!((quantile(&sorted, 0.975) - 15.2).abs() < 1e-12);
  assert_eq!(quantile(&sorted, 1.0), 16.0);
  assert!(quantile(&[], 0.5).is_nan());
}

#[test]
fn a_constant_sample_has_a_point_interval() {
  let interval = bootstrap_ci(&[0.25; 40], &Bootstrap::default());

  assert_eq!((interval.low, interval.high), (0.25, 0.25));
}

#[test]
fn an_empty_sample_has_an_unknown_interval() {
  let interval = bootstrap_ci(&[], &Bootstrap::default());

  assert!(interval.low.is_nan() && interval.high.is_nan());
  assert_eq!(interval.level, 0.95);
}

#[test]
fn the_bootstrap_interval_covers_the_mean_at_the_right_width() {
  // Bernoulli(0.3) values, n = 1000: the 95% interval half-width is about 1.96 sqrt(0.21 / 1000) = 0.028.
  let values: Vec<f64> = (0..1000).map(|i| f64::from(u8::from(i % 10 < 3))).collect();
  let interval = bootstrap_ci(&values, &Bootstrap::default());

  assert!(interval.low < 0.3 && 0.3 < interval.high);
  assert!(
    (interval.high - interval.low - 0.057).abs() < 0.01,
    "width {}",
    interval.high - interval.low
  );
}

#[test]
fn paired_bootstrap_refuses_unpaired_vectors() {
  assert!(matches!(
    paired_bootstrap_ci(&[1.0], &[1.0, 2.0], &Bootstrap::default()),
    Err(crate::VerdictError::Unpaired(_))
  ));
}

#[test]
fn bounded_draws_are_uniform_and_in_range() {
  let mut stream = Stream::new(7, 0);
  let mut counts = [0_u32; 6];

  for _ in 0..60_000 {
    let roll = stream.below(6);
    counts[usize::try_from(roll).unwrap_or(0)] += 1;
  }

  assert!(
    counts.iter().all(|&count| (9_500..10_500).contains(&count)),
    "{counts:?}"
  );
  assert_eq!(stream.below(0), 0);
}

#[test]
fn streams_are_pure_functions_of_their_counters() {
  let first: Vec<u64> = {
    let mut stream = Stream::new(3, 9);
    (0..5).map(|_| stream.next_u64()).collect()
  };
  let direct: Vec<u64> = (0..5).map(|index| draw(3, 9, index)).collect();

  assert_eq!(first, direct);
}

#[test]
fn bootstrap_and_permutations_do_not_depend_on_the_thread_count() {
  let values: Vec<f64> = (0..300).map(|i| f64::from(i * 37 % 101) / 101.0).collect();
  let options = Bootstrap {
    resamples: 500,
    ..Bootstrap::default()
  };

  let one = on_pool(1, || {
    (bootstrap_ci(&values, &options), sign_flip_test(&values, 200, 5).ok())
  });
  let four = on_pool(4, || {
    (bootstrap_ci(&values, &options), sign_flip_test(&values, 200, 5).ok())
  });

  assert_eq!(one, four);
}

#[test]
fn sign_flips_of_centred_noise_are_not_significant() -> Result<(), crate::VerdictError> {
  let differences: Vec<f64> = (0..200).map(|i| if i % 2 == 0 { 0.1 } else { -0.1 }).collect();
  let test = sign_flip_test(&differences, 999, 1)?;

  assert!(test.p > 0.2, "p {}", test.p);
  assert_eq!(test.permutations, 999);

  Ok(())
}

#[test]
fn label_permutation_finds_planted_groups_and_not_random_ones() -> Result<(), crate::VerdictError> {
  // Ten groups of four noisy copies of a group direction, in 12 dimensions.
  let mut stream = Stream::new(11, 0);
  let directions: Vec<Vec<f64>> = (0..10)
    .map(|_| (0..12).map(|_| stream.unit() - 0.5).collect())
    .collect();
  let mut values = Vec::new();
  let mut groups = Vec::new();

  for (group, direction) in directions.iter().enumerate() {
    for _ in 0..4 {
      values.extend(direction.iter().map(|x| x + 0.01 * (stream.unit() - 0.5)));
      groups.push(group as u64 + 1);
    }
  }

  let embeddings = crate::Embeddings::new(values, 12)?;
  let options = LabelPermutation {
    permutations: 199,
    ..LabelPermutation::default()
  };
  let cancel = the_store::Cancel::new();

  let planted = label_permutation_test(&embeddings, &groups, &options, &cancel)?;
  assert_eq!(planted.observed, 1.0);
  assert!((planted.p - 1.0 / 200.0).abs() < 1e-15);

  // Labels that cut across the clusters: no neighbour shares one.
  let crossed: Vec<u64> = (0..40).map(|item| item * 7 % 10 + 1).collect();
  let random = label_permutation_test(&embeddings, &crossed, &options, &cancel)?;
  assert_eq!(random.observed, 0.0);
  assert!(random.p > 0.5, "p {}", random.p);

  // A subsample of 20 is still a valid test and is the same on any pool.
  let small = LabelPermutation { max_n: 20, ..options };
  let one = on_pool(1, || label_permutation_test(&embeddings, &groups, &small, &cancel).ok());
  let four = on_pool(4, || label_permutation_test(&embeddings, &groups, &small, &cancel).ok());
  assert_eq!(one, four);
  assert_eq!(one.map(|test| test.n), Some(20));

  Ok(())
}

#[test]
fn label_permutation_refuses_too_few_items_or_singleton_groups() -> Result<(), crate::VerdictError> {
  let embeddings = crate::Embeddings::new(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.2], 2)?;
  let cancel = the_store::Cancel::new();
  let options = LabelPermutation::default();

  let singletons = label_permutation_test(&embeddings, &[1, 2, 3, 4], &options, &cancel);
  assert!(matches!(singletons, Err(crate::VerdictError::NotApplicable(_))));

  let three = crate::Embeddings::new(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 2)?;
  assert!(matches!(
    label_permutation_test(&three, &[1, 1, 2], &options, &cancel),
    Err(crate::VerdictError::NotApplicable(_))
  ));

  Ok(())
}

#[test]
fn median_is_the_middle_value_or_the_mean_of_the_two() {
  assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
  assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), 2.5);
  assert!(median(&mut []).is_nan());
}

/// Parses a C99 hex float as Python's `float.hex` prints it.
fn parse_hex(text: &str) -> f64 {
  let (negative, text) = text.strip_prefix('-').map_or((false, text), |rest| (true, rest));
  let text = text.trim_start_matches("0x");
  let (mantissa, exponent) = text.split_once('p').unwrap_or((text, "0"));
  let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
  let exponent: i32 = exponent.parse().unwrap_or(0);

  let mut value = f64::from(u32::from_str_radix(whole, 16).unwrap_or(0));
  let mut scale = 1.0 / 16.0;

  for digit in fraction.chars() {
    value += f64::from(digit.to_digit(16).unwrap_or(0)) * scale;
    scale /= 16.0;
  }

  let value = value * 2_f64.powi(exponent);

  if negative { -value } else { value }
}

#[test]
fn the_kl_lower_bound_inverts_the_chernoff_tail() {
  use super::binomial::{kl_bernoulli, kl_lower};

  // KL in nats: 0 at equal means, ln 2 from a fair coin to a certain one.
  assert_eq!(kl_bernoulli(0.3, 0.3), 0.0);
  assert!((kl_bernoulli(0.5, 0.25) - (0.5 * 2.0_f64.ln() + 0.5 * (2.0_f64 / 3.0).ln())).abs() < 1e-15);
  assert!(kl_bernoulli(0.5, 0.0).is_infinite());

  // The bound sits on the level set from below: units KL(mean || bound) is at the level, never past it.
  for (mean, units, delta) in [(0.4, 10_usize, 0.01), (0.9, 6, 0.05 / 5.0), (0.05, 1000, 0.05)] {
    let bound = kl_lower(mean, units, delta);
    let level = (1.0 / delta).ln();

    assert!(bound < mean && bound > 0.0, "{mean} {units} {delta}: {bound}");
    assert!(
      as_f64(units) * kl_bernoulli(mean, bound) >= level - 1e-9,
      "{bound} is outside the set"
    );
    assert!(
      as_f64(units) * kl_bernoulli(mean, bound + 1e-9) <= level,
      "{bound} is the set's edge"
    );
  }

  // Nothing to bound: no mean, no units, no confidence.
  assert_eq!(kl_lower(0.0, 10, 0.05), 0.0);
  assert_eq!(kl_lower(0.5, 0, 0.05), 0.0);
  assert_eq!(kl_lower(0.5, 10, 1.0), 0.0);

  // More units, a tighter bound.
  assert!(kl_lower(0.5, 1000, 0.05) > kl_lower(0.5, 10, 0.05));
}
