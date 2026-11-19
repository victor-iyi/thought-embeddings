//! `the verdict parity`: the instrument check passes on the reference's own fixtures and fails on a tampered number.

use std::fs;
use std::path::Path;
use std::process::Output;

use serde_json::Value;
use the::verdict::{Cosine, Gallery, GallerySpec, Normalised, Npz, NpzReadings, NpzWriter, ScoreSource};

use crate::common::{TestResult, text, the};
use crate::{fixtures, json, utf8};

#[test]
fn both_parity_cases_agree_with_the_reference_on_every_number() -> TestResult {
  let dir = tempfile::tempdir()?;
  let expected = fixtures().join("parity/expected.json");

  for case in ["case-main", "case-ties"] {
    let npz = fixtures().join(format!("parity/{case}.npz"));
    let output = the(
      &dir.path().join("store"),
      &[
        "verdict",
        "parity",
        "--npz",
        utf8(&npz)?,
        "--expected",
        utf8(&expected)?,
      ],
    )?;

    assert!(
      output.status.success(),
      "{case}: {} {}",
      text(&output.stdout),
      text(&output.stderr)
    );
    assert!(text(&output.stdout).contains("0 differ"), "{}", text(&output.stdout));
  }

  Ok(())
}

#[test]
fn the_json_form_counts_the_numbers_it_compared() -> TestResult {
  let dir = tempfile::tempdir()?;
  let npz = fixtures().join("parity/case-main.npz");
  let expected = fixtures().join("parity/expected.json");

  let output = the(
    &dir.path().join("store"),
    &[
      "--json",
      "verdict",
      "parity",
      "--npz",
      utf8(&npz)?,
      "--expected",
      utf8(&expected)?,
    ],
  )?;

  let report = json(&output)?;

  assert_eq!(report["case"], "main");
  assert!(
    report["compared"].as_u64().is_some_and(|n| n > 500),
    "{}",
    report["compared"]
  );
  assert_eq!(report["mismatches"], serde_json::json!([]));

  Ok(())
}

#[test]
fn a_tampered_reference_number_exits_1_and_names_where_it_differs() -> TestResult {
  let dir = tempfile::tempdir()?;
  let npz = fixtures().join("parity/case-main.npz");

  let mut expected: Value = serde_json::from_slice(&fs::read(fixtures().join("parity/expected.json"))?)?;
  let by_holdout = expected["cases"]["main"]["cross_subject_holdout_retrieval"]["by_holdout"]
    .as_object_mut()
    .ok_or("holdouts")?;
  let (holdout, block) = by_holdout.iter_mut().next().ok_or("a holdout")?;
  let holdout = holdout.clone();
  let top1 = block["top1"].as_f64().ok_or("top1")?;

  block["top1"] = Value::from(top1 + 1e-6);

  let tampered = dir.path().join("expected.json");
  fs::write(&tampered, serde_json::to_vec(&expected)?)?;

  let output = the(
    &dir.path().join("store"),
    &[
      "verdict",
      "parity",
      "--npz",
      utf8(&npz)?,
      "--expected",
      utf8(&tampered)?,
    ],
  )?;

  assert_eq!(output.status.code(), Some(1));

  let out = text(&output.stdout);

  assert!(out.contains("1 differ"), "{out}");
  assert!(out.contains(&format!("{holdout} holdout top1")), "{out}");

  Ok(())
}

#[test]
fn a_case_the_reference_lacks_is_refused_naming_the_cases_it_has() -> TestResult {
  let dir = tempfile::tempdir()?;
  let npz = fixtures().join("npz/extract.npz");
  let expected = fixtures().join("parity/expected.json");

  let output = the(
    &dir.path().join("store"),
    &[
      "verdict",
      "parity",
      "--npz",
      utf8(&npz)?,
      "--expected",
      utf8(&expected)?,
    ],
  )?;

  assert_eq!(output.status.code(), Some(1));
  assert!(text(&output.stderr).contains("pass --case"), "{}", text(&output.stderr));

  let named = the(
    &dir.path().join("store"),
    &[
      "verdict",
      "parity",
      "--npz",
      utf8(&npz)?,
      "--expected",
      utf8(&expected)?,
      "--case",
      "nowhere",
    ],
  )?;

  assert_eq!(named.status.code(), Some(1));
  assert!(
    text(&named.stderr).contains("no case `nowhere`"),
    "{}",
    text(&named.stderr)
  );

  Ok(())
}

/// Writes the float32 cosine scores of every subject's readings against all readings, as `--scores` reads them.
fn write_scores(path: &Path, npz: &Path) -> TestResult {
  let extract = NpzReadings::from_npz(&Npz::open(npz)?)?;
  let readings = &extract.readings;
  let vectors = Normalised::new(extract.embeddings.clone());
  let mut writer = NpzWriter::new();

  for name in readings.subjects() {
    let queries = readings.rows_of(readings.subject_index(name).ok_or("a subject")?);
    let gallery = Gallery::cross_reader(GallerySpec::CrossReader, readings, &queries, &readings.all_rows())?;
    let cosine = Cosine::from_normalised(&gallery, &vectors, &vectors)?;
    let mut rows = vec![0.0; queries.len() * gallery.universe_len()];

    cosine.fill(0..queries.len(), &mut rows);

    #[expect(
      clippy::cast_possible_truncation,
      reason = "the scores are float32, as zte ranks them"
    )]
    let floats: Vec<f32> = rows.iter().map(|&value| value as f32).collect();
    let ids = queries
      .iter()
      .map(|&row| i64::try_from(row))
      .collect::<Result<Vec<_>, _>>()?;

    writer.array(&format!("queries__{name}"), &[queries.len() as u64, 1], &ids)?;
    writer.array(
      &format!("scores__{name}"),
      &[queries.len() as u64, gallery.universe_len() as u64],
      &floats,
    )?;
  }

  writer.write(path)?;

  Ok(())
}

#[test]
fn exact_scores_replace_the_embeddings_and_float32_tolerance_sets_stratified_differences_apart() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = dir.path().join("store");
  let npz = fixtures().join("parity/case-main.npz");
  let expected = fixtures().join("parity/expected.json");
  let scores = dir.path().join("scores.npz");

  write_scores(&scores, &npz)?;

  let mut tampered: Value = serde_json::from_slice(&fs::read(&expected)?)?;
  let cells = tampered["cases"]["main"]["stratified_retrieval"]["by_holdout"]
    .as_object_mut()
    .ok_or("holdouts")?
    .values_mut()
    .next()
    .ok_or("a holdout")?;
  let top1 = cells["tol1"]["top1"].as_f64().ok_or("top1")?;

  cells["tol1"]["top1"] = Value::from(top1 + 1e-3);

  let tampered_path = dir.path().join("tampered.json");
  fs::write(&tampered_path, serde_json::to_vec(&tampered)?)?;

  let run = |reference: &Path, extra: &[&str]| -> Result<Output, Box<dyn std::error::Error>> {
    let mut args = vec![
      "verdict",
      "parity",
      "--npz",
      utf8(&npz)?,
      "--expected",
      utf8(reference)?,
    ];

    args.extend(extra);

    Ok(the(&store, &args)?)
  };

  // The exact scores reproduce the reference.
  let exact = run(&expected, &["--scores", utf8(&scores)?])?;

  assert!(
    exact.status.success(),
    "{} {}",
    text(&exact.stdout),
    text(&exact.stderr)
  );
  assert!(text(&exact.stdout).contains("0 differ"), "{}", text(&exact.stdout));

  // With them, no tolerance excuses a difference.
  let wrong = run(&tampered_path, &["--scores", utf8(&scores)?, "--float32-tolerant"])?;

  assert_eq!(wrong.status.code(), Some(1));

  // Without them the check is strict by default; tolerance sets the stratified difference under its own heading.
  let strict = run(&tampered_path, &[])?;

  assert_eq!(strict.status.code(), Some(1));
  assert!(text(&strict.stdout).contains("1 differ"), "{}", text(&strict.stdout));

  let tolerant = run(&tampered_path, &["--float32-tolerant"])?;
  let out = text(&tolerant.stdout);

  assert!(tolerant.status.success(), "{out}");
  assert!(out.contains("0 differ"), "{out}");
  assert!(
    out.contains("float32 reference scores: 1 numbers differ, max relative"),
    "{out}"
  );

  Ok(())
}
