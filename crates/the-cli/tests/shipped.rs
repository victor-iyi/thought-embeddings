//! What the `the` binary links when it is built on its own, as `cargo install` or `cargo build -p the-cli` builds it.
//!
//! The binary links `the-bench` for `the bench`. Some suites of that crate (`the_bench::suites::FIXTURES`) need the
//! test writers or test helpers that the library crates keep behind their `testing` features, and Cargo builds one
//! copy of a crate for a whole graph: a feature any dependent switches on is on for all of them. So `the-bench` puts
//! those suites behind its own `fixtures` feature, and the binary asks for it only through its own `fixtures`
//! feature. These tests ask Cargo what each choice resolves to.

use std::collections::BTreeMap;
use std::process::Command;

/// What each test returns: its first error fails it.
type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The library crates that have a `testing` feature.
const WITH_TEST_CODE: [&str; 9] = [
  "the-ir",
  "the-adapter",
  "the-ingest",
  "the-data",
  "the-view",
  "the",
  "the-hub",
  "the-runs",
  "the-train",
];

/// The features Cargo resolves for every workspace crate the binary links, given `flags` on the command line.
///
/// Only normal and build dependencies count: what tests and examples add is never in the binary.
fn linked(flags: &[&str]) -> Result<BTreeMap<String, Vec<String>>, Box<dyn std::error::Error>> {
  // Colour off whatever `CARGO_TERM_COLOR` says: it wraps the `(*)` marker in escape codes the parse cannot strip.
  let output = Command::new(env!("CARGO"))
    .args(["tree", "--offline", "--package", "the-cli", "--edges", "normal,build"])
    .args(["--color", "never"])
    .args(["--prefix", "none", "--format", "{p}|{f}"])
    .args(flags)
    .current_dir(env!("CARGO_MANIFEST_DIR"))
    .output()?;

  if !output.status.success() {
    return Err(format!("cargo tree failed: {}", String::from_utf8_lossy(&output.stderr)).into());
  }

  let mut features = BTreeMap::new();

  for line in String::from_utf8(output.stdout)?.lines() {
    // A package Cargo has already printed is marked `(*)`; its features are the same on every line.
    let Some((package, enabled)) = line.trim_end_matches(" (*)").split_once('|') else {
      continue;
    };

    let name = package.split(' ').next().unwrap_or_default();

    if name.starts_with("the") {
      let enabled = enabled
        .split(',')
        .filter(|f| !f.is_empty())
        .map(str::to_owned)
        .collect();
      features.insert(name.to_owned(), enabled);
    }
  }

  Ok(features)
}

#[test]
fn the_binary_built_on_its_own_links_the_benchmarks_and_no_test_code() -> TestResult {
  let linked = linked(&[])?;

  assert!(
    linked.contains_key("the-bench"),
    "`the bench` runs its suites: {linked:?}"
  );
  assert_eq!(
    linked["the-bench"], [""; 0],
    "without the suites that need test writers"
  );

  for name in WITH_TEST_CODE {
    let features = linked.get(name).ok_or(name)?;

    assert!(
      !features.iter().any(|feature| feature == "testing"),
      "{name} is linked with its test code: {features:?}"
    );
  }

  Ok(())
}

#[test]
fn the_fixtures_feature_is_what_brings_the_test_writers_in() -> TestResult {
  let linked = linked(&["--features", "fixtures"])?;

  assert_eq!(linked["the-bench"], ["fixtures"]);
  assert!(
    linked["the-adapter"].iter().any(|feature| feature == "testing"),
    "{linked:?}"
  );
  assert!(
    linked["the-train"].iter().any(|feature| feature == "testing"),
    "{linked:?}"
  );

  Ok(())
}
