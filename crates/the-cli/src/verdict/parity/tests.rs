//! The instrument check cannot pass vacuously: empty references, skipped blocks, malformed entries and NaNs fail.

use std::path::PathBuf;

use serde_json::{Value, json};

use super::*;

/// The shared result type of these tests.
type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The parity fixtures the-verdict ships its own tests with.
fn fixtures() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../the-verdict/tests/fixtures/parity")
}

/// The archive of case `main` and its reference block.
fn main_case() -> Result<(NpzReadings, Value), Box<dyn std::error::Error>> {
  let extract = NpzReadings::open(fixtures().join("case-main.npz"))?;
  let expected: Value = serde_json::from_slice(&std::fs::read(fixtures().join("expected.json"))?)?;

  Ok((extract, expected["cases"]["main"].clone()))
}

#[test]
fn the_real_reference_agrees_and_compares_numbers() -> TestResult {
  let (extract, block) = main_case()?;
  let mut tally = Tally::default();

  compare(&extract, &block, None, &mut tally)?;

  assert!(tally.compared > 500, "{}", tally.compared);
  assert!(tally.mismatches.is_empty(), "{:?}", tally.mismatches);

  Ok(())
}

#[test]
fn a_reference_with_no_holdouts_is_refused_not_passed() -> TestResult {
  let (extract, mut block) = main_case()?;
  block["cross_subject_holdout_retrieval"]["by_holdout"] = json!({});

  let refused = compare(&extract, &block, None, &mut Tally::default());

  assert!(refused.is_err_and(|error| error.to_string().contains("empty")));

  Ok(())
}

#[test]
fn text_galleries_the_archive_cannot_score_fail_the_check() -> TestResult {
  let (mut extract, block) = main_case()?;
  extract.texts = None;

  let refused = compare(&extract, &block, None, &mut Tally::default());

  assert!(
    refused.is_err_and(|error| error.to_string().contains("no `text_vectors`")),
    "the reference holds rescore_cell galleries"
  );

  // A reference with no text galleries is fine without a table.
  let mut plain = block.clone();
  plain["rescore_cell"] = json!({});
  let mut tally = Tally::default();

  compare(&extract, &plain, None, &mut tally)?;

  assert!(tally.compared > 0);

  Ok(())
}

#[test]
fn a_malformed_entry_is_an_error_not_a_dropped_number() -> TestResult {
  let (extract, block) = main_case()?;
  let (variant, _) = object(&block["rescore_cell"]["variants"], "variants")?
    .iter()
    .next()
    .ok_or("a variant")?;

  for (field, bad) in [
    ("gallery_text_rows", json!([0, "one", 2])),
    ("gallery_content_id", json!([1, -2])),
    ("gallery_lengths", json!([3.0, null])),
  ] {
    let mut tampered = block.clone();
    tampered["rescore_cell"]["variants"][variant][field] = bad;

    assert!(
      compare(&extract, &tampered, None, &mut Tally::default()).is_err(),
      "{field} with a bad entry"
    );
  }

  Ok(())
}

#[test]
fn a_reference_that_is_not_a_number_is_a_difference_and_nan_agrees_with_nothing() -> TestResult {
  let mut tally = Tally::default();

  tally.compare("both NaN".into(), f64::NAN, f64::NAN);

  assert_eq!(tally.mismatches.len(), 1);

  let (extract, mut block) = main_case()?;
  let holdout = object(&block["cross_subject_holdout_retrieval"]["by_holdout"], "by_holdout")?
    .keys()
    .next()
    .cloned()
    .ok_or("a holdout")?;
  block["cross_subject_holdout_retrieval"]["by_holdout"][&holdout]["top1"] = Value::Null;

  let mut tally = Tally::default();

  compare(&extract, &block, None, &mut tally)?;

  assert_eq!(tally.mismatches.len(), 1, "{:?}", tally.mismatches);
  assert!(
    tally.mismatches[0].what.contains("not a number"),
    "{}",
    tally.mismatches[0].what
  );

  Ok(())
}
