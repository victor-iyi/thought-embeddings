//! `the verdict parity`: the instrument check passes on the reference's own fixtures and fails on a tampered number.

use std::fs;
use std::path::Path;
use std::process::Output;

use serde_json::Value;
use the::verdict::{Cosine, Gallery, GallerySpec, Normalised, Npz, NpzReadings, ScoreSource};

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

/// One `.npy` member of a synthetic `.npz`: its name, dtype, shape and bytes.
type Member = (String, &'static str, [usize; 2], Vec<u8>);

/// Writes a stored (uncompressed) `.npz` of `members`; the reader does not check CRCs, so they are left at 0.
fn write_npz(path: &Path, members: &[Member]) -> TestResult {
  let mut archive = Vec::new();
  let mut directory = Vec::new();

  for (name, descr, shape, data) in members {
    let name = format!("{name}.npy");
    let header = format!(
      "{{'descr': '{descr}', 'fortran_order': False, 'shape': ({}, {}), }}",
      shape[0], shape[1]
    );

    // The header, with its length field, pads to a multiple of 64 bytes and ends in a newline.
    let padding = (64 - (10 + header.len() + 1) % 64) % 64;
    let header = format!("{header}{}\n", " ".repeat(padding));
    let mut npy = b"\x93NUMPY\x01\x00".to_vec();

    npy.extend(u16::try_from(header.len())?.to_le_bytes());
    npy.extend(header.as_bytes());
    npy.extend(data);

    let local = u32::try_from(archive.len())?;
    let size = u32::try_from(npy.len())?;
    let name_len = u16::try_from(name.len())?;

    archive.extend(0x0403_4b50_u32.to_le_bytes());
    archive.extend([20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    archive.extend(size.to_le_bytes());
    archive.extend(size.to_le_bytes());
    archive.extend(name_len.to_le_bytes());
    archive.extend(0_u16.to_le_bytes());
    archive.extend(name.as_bytes());
    archive.extend(&npy);

    directory.extend(0x0201_4b50_u32.to_le_bytes());
    directory.extend([20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    directory.extend(size.to_le_bytes());
    directory.extend(size.to_le_bytes());
    directory.extend(name_len.to_le_bytes());
    directory.extend([0; 12]);
    directory.extend(local.to_le_bytes());
    directory.extend(name.as_bytes());
  }

  let at = u32::try_from(archive.len())?;
  let count = u16::try_from(members.len())?;

  archive.extend(&directory);
  archive.extend(0x0605_4b50_u32.to_le_bytes());
  archive.extend([0; 4]);
  archive.extend(count.to_le_bytes());
  archive.extend(count.to_le_bytes());
  archive.extend(u32::try_from(directory.len())?.to_le_bytes());
  archive.extend(at.to_le_bytes());
  archive.extend(0_u16.to_le_bytes());
  fs::write(path, archive)?;

  Ok(())
}

/// Writes the float32 cosine scores of every subject's readings against all readings, as `--scores` reads them.
fn write_scores(path: &Path, npz: &Path) -> TestResult {
  let extract = NpzReadings::from_npz(&Npz::open(npz)?)?;
  let readings = &extract.readings;
  let vectors = Normalised::new(extract.embeddings.clone());
  let mut members: Vec<Member> = Vec::new();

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
    let floats: Vec<u8> = rows.iter().flat_map(|&value| (value as f32).to_le_bytes()).collect();
    let ids = queries
      .iter()
      .map(|&row| i64::try_from(row).map(i64::to_le_bytes))
      .collect::<Result<Vec<_>, _>>()?
      .concat();

    members.push((format!("queries__{name}"), "<i8", [queries.len(), 1], ids));
    members.push((
      format!("scores__{name}"),
      "<f4",
      [queries.len(), gallery.universe_len()],
      floats,
    ));
  }

  write_npz(path, &members)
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
