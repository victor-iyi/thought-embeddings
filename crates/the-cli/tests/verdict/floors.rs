//! `the verdict floors` on a trial cohort and a reading cohort: floors with their basis, kept in the store.

use serde_json::Value;

use crate::common::{TestResult, text, the};
use crate::{built, json, metric};

#[test]
fn a_trial_cohorts_length_floor_sits_at_chance_with_its_basis_and_is_found_on_the_rerun() -> TestResult {
  let (_work, store) = built("trials")?;
  let args = [
    "--json",
    "verdict",
    "floors",
    "--dataset",
    "trials",
    "--anchor",
    "trial",
    "--fold",
    "0",
    "--floors",
    "length:0",
    "--resamples",
    "200",
  ];

  let first = the(&store, &args)?;
  assert!(first.status.success(), "{}", text(&first.stderr));

  let document = json(&first)?;
  let fold = &document["folds"][0];
  let floor = &fold["floors"][0];

  assert_eq!(document["dataset"], "trials");
  assert_eq!(fold["fold"], 0);
  assert_eq!(floor["cache"], "made");

  let top1 = metric(&floor["scorecard"], "top-1").ok_or("top-1")?;
  let basis = &top1["basis"];

  assert_eq!(basis["queries"]["excluded_no_positive"], 0);
  assert_eq!(basis["denominator"], basis["queries"]["scored"]);
  assert!(basis["gallery_key"].as_str().is_some_and(|key| key.len() == 64));

  // A trial has no word count, so the length floor cannot tell one candidate from another: it is at chance.
  let (value, chance) = (
    top1["value"].as_f64().ok_or("value")?,
    top1["chance"].as_f64().ok_or("chance")?,
  );

  assert!((value - chance).abs() < 1e-9, "{value} against {chance}");

  let again = json(&the(&store, &args)?)?;

  assert_eq!(again["folds"][0]["floors"][0]["cache"], "found");
  assert_eq!(again["folds"][0]["readings"], fold["readings"]);
  assert_eq!(again["folds"][0]["floors"][0]["scorecard"], floor["scorecard"]);

  Ok(())
}

#[test]
fn a_reading_cohorts_loso_floors_are_made_once_and_every_rerun_finds_them() -> TestResult {
  let (_work, store) = built("cohort")?;
  let args = [
    "--json",
    "verdict",
    "floors",
    "--dataset",
    "cohort",
    "--gallery",
    "cross-reader-band:1",
    "--loso",
    "--resamples",
    "100",
  ];

  let first = json(&the(&store, &args)?)?;
  let folds = first["folds"].as_array().ok_or("folds")?;

  assert_eq!(folds.len(), 5, "a fold per subject");
  assert_eq!(
    first["spreads"].as_array().map(Vec::len),
    Some(3),
    "length at 0 and 1, and position: in bins of 3 words, a length floor at 2 passes every candidate and equals chance"
  );

  let cache = |document: &Value| -> Vec<String> {
    document["folds"]
      .as_array()
      .into_iter()
      .flatten()
      .flat_map(|fold| fold["floors"].as_array().into_iter().flatten())
      .filter_map(|floor| floor["cache"].as_str().map(str::to_owned))
      .collect()
  };

  assert_eq!(cache(&first).len(), 5 * 3, "three floors in each of five folds");
  assert!(cache(&first).iter().all(|outcome| outcome == "made"));

  let second = json(&the(&store, &args)?)?;

  assert!(
    cache(&second).iter().all(|outcome| outcome == "found"),
    "{:?}",
    cache(&second)
  );
  assert_eq!(second["spreads"], first["spreads"], "the same numbers from the store");

  // Every sentence has four words, so a band of one loses no candidate and the length floor knows nothing.
  let top1 = metric(&folds[0]["floors"][0]["scorecard"], "top-1").ok_or("top-1")?;

  assert_eq!(top1["basis"]["queries"]["excluded_no_positive"], 0);

  // Asked for by name, the vacuous floors run and sit exactly at chance, which is why the defaults leave them out.
  let mut asked = args.to_vec();
  asked.extend(["--floors", "length:0,length:1,length:2"]);

  let explicit = json(&the(&store, &asked)?)?;

  for floor in 1..3 {
    let top1 = metric(&explicit["folds"][0]["floors"][floor]["scorecard"], "top-1").ok_or("top-1")?;
    let (value, chance) = (
      top1["value"].as_f64().ok_or("value")?,
      top1["chance"].as_f64().ok_or("chance")?,
    );

    assert!(
      (value - chance).abs() < 1e-12,
      "floor {floor}: {value} against {chance}"
    );
  }

  Ok(())
}

#[test]
fn the_text_form_prints_a_basis_a_table_a_chance_row_and_a_spread() -> TestResult {
  let (_work, store) = built("cohort")?;
  let output = the(
    &store,
    &["verdict", "floors", "--dataset", "cohort", "--resamples", "50"],
  )?;
  assert!(output.status.success(), "{}", text(&output.stderr));

  let out = text(&output.stdout);

  assert!(out.contains("fold 0: held out P000001"), "{out}");
  assert!(
    out.contains("basis: cohort (sentence readings) on a cross-reader gallery"),
    "{out}"
  );
  assert!(out.contains("length +-1"), "{out}");
  assert!(out.contains("chance"), "{out}");
  assert!(out.contains("floors: 0 found in the store, 4 made"), "{out}");
  assert!(
    out.contains("5 folds of cohort (sentence readings) on a cross-reader gallery"),
    "{out}"
  );
  assert!(out.contains("top-1 above chance in"), "{out}");

  Ok(())
}

#[test]
fn a_text_gallery_ranks_the_datasets_texts_and_a_task_narrows_the_readings() -> TestResult {
  let (_work, store) = built("cohort")?;

  let output = the(
    &store,
    &[
      "--json",
      "verdict",
      "floors",
      "--dataset",
      "cohort",
      "--tasks",
      "read",
      "--gallery",
      "text-band:0",
      "--fold",
      "1",
      "--floors",
      "length:0",
      "--resamples",
      "50",
    ],
  )?;
  assert!(output.status.success(), "{}", text(&output.stderr));

  let document = json(&output)?;
  let top1 = metric(&document["folds"][0]["floors"][0]["scorecard"], "top-1").ok_or("top-1")?;

  assert_eq!(document["folds"][0]["held_out"], "P000002");
  assert_eq!(document["tasks"], serde_json::json!(["read"]));
  assert_eq!(top1["basis"]["gallery"]["kind"], "text_length_band");
  assert!(
    top1["basis"]["dataset"]
      .as_str()
      .is_some_and(|name| name.contains("tasks read"))
  );

  Ok(())
}

#[test]
fn an_unbuilt_dataset_a_fold_past_the_end_and_a_signature_without_pieces_are_refused() -> TestResult {
  let (_work, store) = built("cohort")?;

  let unbuilt = the(&store, &["verdict", "floors", "--dataset", "zuco1"])?;
  assert_eq!(unbuilt.status.code(), Some(1));

  let past = the(&store, &["verdict", "floors", "--dataset", "cohort", "--fold", "9"])?;

  assert_eq!(past.status.code(), Some(1));
  assert!(
    text(&past.stderr).contains("fold 9 is out of range"),
    "{}",
    text(&past.stderr)
  );

  let signature = the(
    &store,
    &[
      "verdict",
      "floors",
      "--dataset",
      "cohort",
      "--fold",
      "0",
      "--floors",
      "signature:total",
    ],
  )?;

  assert_eq!(signature.status.code(), Some(1));
  assert!(
    text(&signature.stderr).contains("no piece counts"),
    "{}",
    text(&signature.stderr)
  );

  Ok(())
}

#[test]
fn one_fold_and_every_fold_are_refused_together_and_a_bad_floor_names_the_forms() -> TestResult {
  let (_work, store) = built("cohort")?;

  let both = the(
    &store,
    &["verdict", "floors", "--dataset", "cohort", "--fold", "0", "--loso"],
  )?;
  assert_eq!(both.status.code(), Some(2));

  let bad = the(&store, &["verdict", "floors", "--floors", "length"])?;

  assert_eq!(bad.status.code(), Some(2));
  assert!(text(&bad.stderr).contains("length:TOL"), "{}", text(&bad.stderr));

  Ok(())
}
