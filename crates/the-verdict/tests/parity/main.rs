//! Parity with the Python reference: every deterministic number its own functions returned on seeded cases, read
//! from `tests/fixtures/parity/expected.json`, is reproduced to a relative 1e-9; bootstrap bounds, drawn with numpy's
//! own generator ported, to a relative 1e-12. Every number a reference block returns is compared or the test fails.

mod check;
mod oracles;
mod retrieval;

use the_verdict::{binomial_tail_python, chance_rank_percentile, first_hit_under_ties, numpy_bootstrap_ci};

use check::{BOOTSTRAP_RELATIVE, Checker, TestResult, expected, float, indexes, number, numbers};

#[test]
fn the_kernel_matches_first_hit_under_ties() -> TestResult {
  let expected = expected()?;
  let mut check = Checker::default();

  for case in expected["first_hit_under_ties"]["cases"]
    .as_array()
    .ok_or("kernel cases")?
  {
    let name = case["name"].as_str().unwrap_or("?");
    let scores = numbers(&case["scores"]);
    let positives: Vec<bool> = case["positives"]
      .as_array()
      .ok_or("positives")?
      .iter()
      .map(|p| p.as_bool() == Some(true))
      .collect();
    let ks: Vec<u32> = indexes(&case["ks"])
      .into_iter()
      .map(|k| u32::try_from(k).unwrap_or(0))
      .collect();
    let hit = first_hit_under_ties(&scores, &positives, &ks)?;
    let reference_ks = case["hit_at"].as_object().map_or(0, serde_json::Map::len);

    check.exact(&format!("{name} rank"), hit.rank, &case["rank"]);
    check.exact(&format!("{name} reciprocal"), hit.reciprocal, &case["reciprocal"]);
    check.close(&format!("{name} cut-offs"), float(ks.len()), float(reference_ks), 0.0);

    for (k, value) in ks.iter().zip(&hit.hit_at) {
      check.exact(&format!("{name} hit_at[{k}]"), *value, &case["hit_at"][k.to_string()]);
    }
  }

  check.finish("first_hit_under_ties")
}

#[test]
fn the_python_binomial_tail_and_chance_match() -> TestResult {
  let expected = expected()?;
  let mut check = Checker::default();

  for case in expected["binomial_tail"]["cases"].as_array().ok_or("binomial cases")? {
    let (hits, n, p) = (
      case["hits"].as_i64().ok_or("hits")?,
      case["n"].as_i64().ok_or("n")?,
      number(&case["p"]),
    );

    check.exact(
      &format!("tail({hits}, {n}, {p})"),
      binomial_tail_python(hits, n, p),
      &case["expected"],
    );
  }

  for case in expected["chance_rank_percentile"]["cases"]
    .as_array()
    .ok_or("chance cases")?
  {
    let (n, k) = (
      usize::try_from(case["n"].as_u64().ok_or("n")?)?,
      usize::try_from(case["k"].as_u64().ok_or("k")?)?,
    );

    check.exact(
      &format!("chance_rank_percentile({n}, {k})"),
      chance_rank_percentile(n, k),
      &case["expected"],
    );
  }

  check.finish("binomial tail and chance")
}

#[test]
fn bootstrap_intervals_match_numpy_exactly() -> TestResult {
  let expected = expected()?;
  let mut check = Checker::default();

  for case in expected["bootstrap_ci"]["cases"].as_array().ok_or("bootstrap cases")? {
    let name = case["name"].as_str().unwrap_or("?");
    let values = numbers(&case["values"]);
    let resamples = usize::try_from(case["n_boot"].as_u64().ok_or("n_boot")?)?;
    let alpha = number(&case["alpha"]);

    for (seed_name, reference) in case["by_seed"].as_object().ok_or("seeds")? {
      let seed: u64 = seed_name.trim_start_matches("seed").parse()?;
      let (mean, low, high) = numpy_bootstrap_ci(&values, resamples, alpha, seed);
      let what = format!("{name} {seed_name}");

      check.exact(&format!("{what} mean"), mean, &reference[0]);
      check.close(&format!("{what} low"), low, number(&reference[1]), BOOTSTRAP_RELATIVE);
      check.close(&format!("{what} high"), high, number(&reference[2]), BOOTSTRAP_RELATIVE);
    }
  }

  check.finish("bootstrap_ci")
}

#[test]
fn a_bootstrap_at_the_wrong_level_fails_the_comparison() -> TestResult {
  let expected = expected()?;
  let mut check = Checker::default();
  let mut compared = 0;

  for case in expected["bootstrap_ci"]["cases"].as_array().ok_or("bootstrap cases")? {
    let values = numbers(&case["values"]);
    let reference = &case["by_seed"]["seed0"];
    let (low, high) = (number(&reference[1]), number(&reference[2]));

    // A degenerate interval says nothing about the level.
    if values.len() < 2 || high - low < 1e-12 {
      continue;
    }

    let (_, narrow_low, narrow_high) = numpy_bootstrap_ci(&values, 2000, 0.10, 0);

    check.close("90% low", narrow_low, low, BOOTSTRAP_RELATIVE);
    check.close("90% high", narrow_high, high, BOOTSTRAP_RELATIVE);
    compared += 1;
  }

  assert!(compared >= 3, "{compared} cases with a spread");
  assert!(
    check.finish("90% against 95%").is_err(),
    "a 90% interval must not pass as the 95% one"
  );

  Ok(())
}
