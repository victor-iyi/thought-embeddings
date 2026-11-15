//! `the verdict score` on the parity fixtures: the numbers the reference computes, with every metric's basis and floors.

use serde_json::Value;

use crate::common::{TestResult, text, the};
use crate::{fixtures, json, metric, utf8};

/// The subjects of the parity case `main`, from the reference file.
fn subjects() -> Result<Vec<String>, Box<dyn std::error::Error>> {
  let expected: Value = serde_json::from_slice(&std::fs::read(fixtures().join("parity/expected.json"))?)?;

  Ok(
    expected["cases"]["main"]["cross_subject_holdout_retrieval"]["by_holdout"]
      .as_object()
      .ok_or("holdouts")?
      .keys()
      .cloned()
      .collect(),
  )
}

/// The reference's numbers for the holdout `subject` of case `main`.
fn reference(subject: &str) -> Result<Value, Box<dyn std::error::Error>> {
  let expected: Value = serde_json::from_slice(&std::fs::read(fixtures().join("parity/expected.json"))?)?;

  Ok(expected["cases"]["main"]["cross_subject_holdout_retrieval"]["by_holdout"][subject].clone())
}

#[test]
fn a_holdout_scores_what_the_reference_computes_with_its_basis_and_floors() -> TestResult {
  let dir = tempfile::tempdir()?;
  let case = fixtures().join("parity/case-main.npz");
  let subject = subjects()?.into_iter().next().ok_or("a subject")?;

  let output = the(
    &dir.path().join("store"),
    &[
      "--json",
      "verdict",
      "score",
      "--embeddings",
      utf8(&case)?,
      "--holdout",
      &subject,
      "--resamples",
      "100",
    ],
  )?;
  assert!(output.status.success(), "{}", text(&output.stderr));

  let document = json(&output)?;
  let card = &document["scored"][0];
  let reference = reference(&subject)?;

  assert_eq!(card["queries"], subject.as_str());

  for (name, key) in [
    ("top-1", "top1"),
    ("top-5", "top5"),
    ("top-10", "top10"),
    ("mrr", "mrr"),
  ] {
    let ours = metric(&card["scorecard"], name).ok_or(name)?["value"]
      .as_f64()
      .ok_or("value")?;
    let theirs = reference[key].as_f64().ok_or(key)?;

    assert!(
      (ours - theirs).abs() <= 1e-9 * theirs.abs().max(1.0),
      "{name}: {ours} against {theirs}"
    );
  }

  let top1 = metric(&card["scorecard"], "top-1").ok_or("top-1")?;

  assert_eq!(top1["basis"]["dataset"], "case-main");
  assert_eq!(top1["basis"]["gallery"]["kind"], "cross_reader");
  assert_eq!(
    top1["basis"]["queries"]["scored"].as_f64(),
    reference["n_queries"].as_f64()
  );
  assert_eq!(
    top1["floors"].as_array().map(Vec::len),
    Some(6),
    "length at 0, 1, 2 and each signature"
  );

  Ok(())
}

#[test]
fn a_loso_run_scores_every_subject_and_summarises_the_folds_and_the_rerun_finds_every_floor() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = dir.path().join("store");
  let case = fixtures().join("parity/case-main.npz");
  let subjects = subjects()?;

  let args = [
    "--json",
    "verdict",
    "score",
    "--embeddings",
    utf8(&case)?,
    "--loso",
    "--gallery",
    "cross-reader-band:1",
    "--floors",
    "length:0,signature:total",
    "--resamples",
    "50",
  ];

  let document = json(&the(&store, &args)?)?;

  assert_eq!(document["scored"].as_array().map(Vec::len), Some(subjects.len()));
  assert_eq!(document["loso"]["folds"], subjects.len());

  // The text form says where each scorecard came from: made by the first run, found by the second.
  let text_args: Vec<&str> = args.iter().copied().filter(|arg| *arg != "--json").collect();
  let again = the(&store, &text_args)?;
  let out = text(&again.stdout);

  assert!(again.status.success(), "{}", text(&again.stderr));
  assert_eq!(
    out.matches("scorecard: found in the store").count(),
    subjects.len(),
    "every fold's scorecard is found, so a stopped sweep resumes fold by fold: {out}"
  );
  assert!(
    out.contains(&format!("{} folds of case-main on a", subjects.len())) && out.contains("top-1 above chance in"),
    "{out}"
  );

  Ok(())
}

#[test]
fn a_text_gallery_ranks_the_archives_text_vectors() -> TestResult {
  let dir = tempfile::tempdir()?;
  let case = fixtures().join("parity/case-main.npz");

  let output = the(
    &dir.path().join("store"),
    &[
      "--json",
      "verdict",
      "score",
      "--embeddings",
      utf8(&case)?,
      "--gallery",
      "text-band:1",
      "--floors",
      "length:1",
      "--resamples",
      "50",
    ],
  )?;
  assert!(output.status.success(), "{}", text(&output.stderr));

  let document = json(&output)?;
  let top1 = metric(&document["scored"][0]["scorecard"], "top-1").ok_or("top-1")?;

  assert_eq!(top1["basis"]["positives"], "one_text");
  assert_eq!(document["scored"][0]["queries"], "all");

  Ok(())
}

#[test]
fn an_archive_without_texts_an_unknown_holdout_and_a_missing_file_are_refused() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = dir.path().join("store");
  let plain = fixtures().join("npz/extract.npz");
  let case = fixtures().join("parity/case-main.npz");

  let no_texts = the(
    &store,
    &["verdict", "score", "--embeddings", utf8(&plain)?, "--gallery", "text"],
  )?;

  assert_eq!(no_texts.status.code(), Some(1));
  assert!(
    text(&no_texts.stderr).contains("`text_vectors`"),
    "{}",
    text(&no_texts.stderr)
  );

  let unknown = the(
    &store,
    &["verdict", "score", "--embeddings", utf8(&case)?, "--holdout", "nobody"],
  )?;

  assert_eq!(unknown.status.code(), Some(1));
  assert!(
    text(&unknown.stderr).contains("no subject `nobody`"),
    "{}",
    text(&unknown.stderr)
  );

  let missing = the(
    &store,
    &["verdict", "score", "--embeddings", utf8(&dir.path().join("none.npz"))?],
  )?;

  assert_eq!(missing.status.code(), Some(1));

  Ok(())
}

/// The scorecard document of `args` run on the case `main` archive, or the failed output.
fn run_case(extra: &[&str]) -> Result<std::process::Output, Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let case = fixtures().join("parity/case-main.npz");
  let mut args = vec!["verdict", "score", "--embeddings", utf8(&case)?, "--resamples", "50"];
  args.extend_from_slice(extra);

  Ok(the(&dir.path().join("store"), &args)?)
}

#[test]
fn the_model_fit_is_printed_undeclared_unless_the_owner_declares_it() -> TestResult {
  let subject = subjects()?.into_iter().next().ok_or("a subject")?;

  let undeclared = run_case(&["--holdout", &subject])?;
  assert!(undeclared.status.success(), "{}", text(&undeclared.stderr));
  assert!(
    text(&undeclared.stdout).contains("model fit: undeclared"),
    "{}",
    text(&undeclared.stdout)
  );

  let declared = run_case(&["--json", "--holdout", &subject, "--trained-on-all-but-holdout"])?;
  assert!(declared.status.success(), "{}", text(&declared.stderr));

  let document = json(&declared)?;
  let basis = &metric(&document["scored"][0]["scorecard"], "top-1").ok_or("top-1")?["basis"];
  let trained = basis["model"]["trained_on"].as_array().ok_or("trained_on")?;

  assert_eq!(basis["model"]["kind"], "declared");
  assert_eq!(trained.len(), subjects()?.len() - 1);
  assert!(
    !trained.iter().any(|name| name == subject.as_str()),
    "the held-out subject is not in it"
  );

  Ok(())
}

#[test]
fn scoring_a_subject_the_model_was_declared_trained_on_is_refused() -> TestResult {
  let subject = subjects()?.into_iter().next().ok_or("a subject")?;

  let seen = run_case(&["--holdout", &subject, "--trained-on", &subject])?;

  assert_eq!(seen.status.code(), Some(1));
  assert!(
    text(&seen.stderr).contains("was trained on subject"),
    "{}",
    text(&seen.stderr)
  );

  let nobody = run_case(&["--holdout", &subject, "--trained-on", "nobody"])?;

  assert_eq!(nobody.status.code(), Some(1));
  assert!(
    text(&nobody.stderr).contains("which the archive lacks"),
    "{}",
    text(&nobody.stderr)
  );

  let pooled = run_case(&["--trained-on-all-but-holdout"])?;

  assert_eq!(pooled.status.code(), Some(1));
  assert!(
    text(&pooled.stderr).contains("--holdout or --loso"),
    "{}",
    text(&pooled.stderr)
  );

  Ok(())
}

#[test]
fn a_loso_sweep_declares_each_folds_own_training_set() -> TestResult {
  let subjects = subjects()?;
  let output = run_case(&["--json", "--loso", "--trained-on-all-but-holdout"])?;

  assert!(output.status.success(), "{}", text(&output.stderr));

  let document = json(&output)?;

  for fold in document["scored"].as_array().ok_or("folds")? {
    let held_out = fold["queries"].as_str().ok_or("queries")?;
    let basis = &metric(&fold["scorecard"], "top-1").ok_or("top-1")?["basis"];
    let trained = basis["model"]["trained_on"].as_array().ok_or("trained_on")?;

    assert_eq!(trained.len(), subjects.len() - 1, "{held_out}");
    assert!(
      !trained.iter().any(|name| name == held_out),
      "{held_out} is held out of its own fold"
    );
  }

  assert_eq!(document["loso"]["per_fold"][0]["model"]["kind"], "declared");

  Ok(())
}

#[test]
fn the_default_floors_leave_out_the_ones_a_band_makes_vacuous() -> TestResult {
  let output = run_case(&["--json", "--gallery", "cross-reader-band:1"])?;

  assert!(output.status.success(), "{}", text(&output.stderr));

  let document = json(&output)?;
  let floors = metric(&document["scored"][0]["scorecard"], "top-1").ok_or("top-1")?["floors"]
    .as_array()
    .ok_or("floors")?
    .clone();

  assert_eq!(
    floors.len(),
    4,
    "length 0 and the three signatures: length 1 and 2 equal chance in a band of 1"
  );

  let words = run_case(&["--gallery", "cross-reader-band:1"])?;
  let out = text(&words.stdout);

  assert!(
    out.contains("length +-1: left out") && out.contains("length +-2: left out"),
    "{out}"
  );

  // Asked for by name, a vacuous floor still runs, and the output says what it is.
  let asked = run_case(&["--gallery", "cross-reader-band:1", "--floors", "length:1"])?;

  assert!(
    text(&asked.stdout).contains("length +-1: kept as asked"),
    "{}",
    text(&asked.stdout)
  );

  Ok(())
}
