//! The space reads: a fixture publishes `train.embeddings`, `lens.labels`, a `lens.projection` and a `lens.report` in
//! their stored formats (pinned as `the lens` pins them), and the API names them, sends the points with their codes and
//! hits, finds neighbours by cosine in the full space among one role's rows, sends the report byte for byte, and lays
//! two runs' pictures over each other with their CKA.

use the_dash::http::binary::{Column, decode};
use the_lens::labels::{COLUMNS, Dicts, Labels, LabelsHead, publish_labels};
use the_runs::artifacts::publish_embeddings;
use the_runs::testing::{self, Synthetic};
use the_store::{Determinism, Key, NpyWriter, Producer, Recipe, Store, write_file};

use crate::support::{Checked, Failure, get, options, serve};

/// Rows in each fixture run: the first eight test, the last four train.
const ROWS: usize = 12;

/// Values per row.
const DIM: usize = 4;

/// The test rows.
const TEST: usize = 8;

/// A fixture row or count, which is always far below `u16::MAX`.
fn small(row: usize) -> u16 {
  u16::try_from(row).unwrap_or(u16::MAX)
}

/// Row `row`'s vector: two clusters by subject, so a row's nearest neighbours are its subject's.
fn vector(row: usize) -> [f32; DIM] {
  let r = f32::from(small(row));
  let subject = f32::from(small(row % 2));

  [1.0 + 3.0 * subject, 0.1 * r, (r * 0.7).sin(), 2.0 - 3.0 * subject]
}

/// How a fixture run's vectors stand to the first run's.
#[derive(Clone, Copy)]
enum Shape {
  /// As they are.
  Plain,
  /// Turned a quarter in the first two values.
  Turned,
  /// The first value negated: a mirror no rotation undoes.
  Mirrored,
}

/// Publishes run `seed`'s space on the fixture's readings, turned or not: see [`fixture_on`].
fn fixture(store: &Store, seed: u64, turn: bool) -> Result<(Key, serde_json::Value), Failure> {
  fixture_on(store, seed, if turn { Shape::Turned } else { Shape::Plain }, 7)
}

/// Publishes run `seed`'s space mirrored, on the fixture's readings.
fn fixture_mirrored(store: &Store, seed: u64) -> Result<(Key, serde_json::Value), Failure> {
  fixture_on(store, seed, Shape::Mirrored, 7)
}

/// Publishes run `seed`'s space: embeddings (shaped by `shape` for a second run), labels joined from the readings
/// `readings` names, a PCA-like projection of its test rows and a report, both pinned. Returns the run's key and the
/// report's JSON.
fn fixture_on(store: &Store, seed: u64, shape: Shape, readings: u8) -> Result<(Key, serde_json::Value), Failure> {
  let run = testing::run(
    store,
    &Synthetic {
      seed,
      ..Synthetic::default()
    },
  )?;
  let units: Vec<u32> = (0..ROWS).map(|unit| 100 + u32::from(small(unit))).collect();
  let roles: Vec<u8> = (0..ROWS).map(|row| if row < TEST { 2 } else { 0 }).collect();
  let vectors: Vec<f32> = (0..ROWS)
    .flat_map(|row| {
      let [a, b, c, d] = vector(row);
      match shape {
        Shape::Plain => [a, b, c, d],
        Shape::Turned => [-b, a, c, d],
        Shape::Mirrored => [-a, b, c, d],
      }
    })
    .collect();
  let (embeddings, _) = publish_embeddings(store, &run, testing::EPOCH, &units, &roles, &vectors, DIM)?;

  let labels = Labels {
    first_fixation: None,
    sentence: None,
    head: LabelsHead {
      schema: "the.lens.labels/1".into(),
      embeddings: embeddings.key(),
      readings: Key::from_bytes([readings; 32]),
      dataset: vec!["demo".into()],
      columns: COLUMNS.iter().map(|&name| name.to_owned()).collect(),
      gaze: None,
    },
    rows: (0..ROWS)
      .map(|row| {
        [
          units[row],
          u32::from(roles[row]),
          u32::from(small(row % 2)),
          0,
          u32::from(small(row % 3)),
          u32::from(small(row % 5)),
        ]
      })
      .collect(),
    n_words: vec![5; ROWS],
    dicts: Dicts {
      subject: vec!["S01".into(), "S02".into()],
      task: vec!["reading".into()],
      content: vec![
        ("0a".into(), "cat".into()),
        ("0b".into(), "window".into()),
        ("0c".into(), "sat".into()),
      ],
      role: vec!["train".into(), "validation".into(), "test".into()],
    },
  };
  let (labels_artifact, _) = publish_labels(store, &labels)?;

  // The projection of the test rows: their first three values, as a picture of them.
  let points: Vec<f32> = (0..TEST)
    .flat_map(|row| vectors[row * DIM..row * DIM + 3].to_vec())
    .collect();
  let rows: Vec<u32> = (0..TEST).map(|row| u32::from(small(row))).collect();
  let head = serde_json::json!({
    "schema": "the.lens.projection/1", "embeddings": embeddings.key(), "labels": labels_artifact.key(), "method": "pca",
    "params": {}, "role": "test", "rows": TEST, "explained": [0.5, 0.3, 0.1],
    "caption": "a picture, not evidence: distances in three dimensions are not the space's",
  });
  let recipe =
    Recipe::new("lens.projection", Producer::built_in("fixture", "1")).params(&serde_json::json!({ "seed": seed }))?;
  let (projection, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    Ok(vec![
      write_file(
        dir,
        "projection.json",
        &serde_json::to_vec(&head).map_err(std::io::Error::other)?,
      )?,
      NpyWriter::write_array(dir, "points.npy", &[TEST as u64, 3], &points)?,
      NpyWriter::write_array(dir, "rows.npy", &[TEST as u64], &rows)?,
    ])
  })?;
  store.pin(&format!("lens.{}.projection.test.pca", run.to_hex()), &projection.key())?;

  let report = serde_json::json!({
    "schema": "the.lens.report/1", "embeddings": embeddings.key(), "labels": labels_artifact.key(), "role": "test",
    "protocol": "loso", "presentation": null,
    "properties": [{ "name": "subject invariance", "status": "needs", "measure": "subject probe", "value": null,
      "ci": null, "chance": 0.5, "basis": "test rows", "note": "needs a hold_out_groups run" }],
    "probes": [{ "target": "subject", "metric": "balanced_accuracy", "value": 0.9, "ci": { "low": 0.8, "high": 1.0, "level": 0.95 }, "chance": 0.5,
      "p_permutation": 0.01, "floor_value": 0.55, "grouped_by": "stimulus", "rows": TEST }],
    "semantic": null, "falsifiability": { "run": ["length floor"], "not_run": ["eog_only"] },
  });
  let recipe =
    Recipe::new("lens.report", Producer::built_in("fixture", "1")).params(&serde_json::json!({ "seed": seed }))?;
  let (stored, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    Ok(vec![write_file(
      dir,
      "report.json",
      &serde_json::to_vec_pretty(&report).map_err(std::io::Error::other)?,
    )?])
  })?;
  store.pin(&format!("lens.{}.report.test", run.to_hex()), &stored.key())?;

  Ok((run, report))
}

/// A served store with one fixture run.
fn one() -> Result<(tempfile::TempDir, Store, Key, serde_json::Value), Failure> {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let (run, report) = fixture(&store, 31, false)?;

  Ok((dir, store, run, report))
}

#[test]
fn the_overview_names_the_embeddings_labels_projections_reports_and_galleries() -> Checked {
  let (_dir, store, run, _) = one()?;
  let (_dashboard, address) = serve(&store, &options())?;

  let reply = get(&address, &format!("/api/space/{}", run.to_hex()))?;
  let body = reply.json()?;

  assert_eq!(reply.status, 200, "{}", reply.text());
  assert_eq!(
    (body["embeddings"]["rows"].as_u64(), body["embeddings"]["dim"].as_u64()),
    (Some(ROWS as u64), Some(DIM as u64))
  );
  assert_eq!(
    body["embeddings"]["roles"],
    serde_json::json!({ "test": TEST, "train": ROWS - TEST })
  );
  assert_eq!(body["labels"]["subjects"], 2);
  assert_eq!(body["projections"][0]["role"], "test");
  assert_eq!(body["projections"][0]["head"]["explained"][0], 0.5);
  assert_eq!(body["reports"][0]["role"], "test");
  assert_eq!(body["galleries"], serde_json::json!(["synthetic"]));
  assert_eq!(body["job"]["kind"], "lens_run");

  Ok(())
}

#[test]
fn the_points_carry_every_label_column_the_texts_and_the_top_ten_hits() -> Checked {
  let (_dir, store, run, _) = one()?;
  let (_dashboard, address) = serve(&store, &options())?;

  let reply = get(
    &address,
    &format!(
      "/api/space/{}/points?role=test&method=pca&gallery=synthetic",
      run.to_hex()
    ),
  )?;
  assert_eq!(reply.status, 200, "{}", reply.text());
  let frame = decode(&reply.body)?;

  let Some(Column::F32(position)) = frame.column("position") else {
    return Err("no position column".into());
  };
  let Some(Column::U16(subject)) = frame.column("subject") else {
    return Err("no subject column".into());
  };
  let Some(Column::U8(hit)) = frame.column("hit") else {
    return Err("no hit column".into());
  };
  let Some(Column::U16(chars)) = frame.column("chars") else {
    return Err("no chars column".into());
  };

  assert_eq!(position.len(), TEST * 3);
  assert_eq!(&subject[..], &[0, 1, 0, 1, 0, 1, 0, 1]);
  // The synthetic report's gallery hits every query at top-10.
  assert!(hit.iter().all(|&code| code == 1), "{hit:?}");
  // Row 1's content is "window": six characters.
  assert_eq!(chars[1], 6);
  assert_eq!(frame.header["dicts"]["subject"], serde_json::json!(["S01", "S02"]));
  assert_eq!(frame.header["texts"][0], serde_json::json!([0, "cat"]));
  assert_eq!(frame.header["hits"]["k"], 10);

  Ok(())
}

#[test]
fn a_missing_projection_is_not_found_and_an_unknown_method_or_role_is_refused() -> Checked {
  let (_dir, store, run, _) = one()?;
  let (_dashboard, address) = serve(&store, &options())?;
  let id = run.to_hex();

  assert_eq!(
    get(&address, &format!("/api/space/{id}/points?method=umap"))?.status,
    404
  );
  assert_eq!(
    get(&address, &format!("/api/space/{id}/points?method=tsne"))?.status,
    400
  );
  assert_eq!(
    get(&address, &format!("/api/space/{id}/points?role=everyone"))?.status,
    400
  );

  let bare = testing::run(
    &store,
    &Synthetic {
      seed: 32,
      ..Synthetic::default()
    },
  )?;
  assert_eq!(get(&address, &format!("/api/space/{}", bare.to_hex()))?.status, 404);

  Ok(())
}

#[test]
fn neighbours_are_the_nearest_rows_of_the_role_by_cosine_in_the_full_space() -> Checked {
  let (_dir, store, run, _) = one()?;
  let (_dashboard, address) = serve(&store, &options())?;
  let id = run.to_hex();

  let reply = get(&address, &format!("/api/space/{id}/neighbours?row=0&k=3&role=test"))?;
  let body = reply.json()?;
  let found: Vec<u64> = body["neighbours"]
    .as_array()
    .map_or_else(Vec::new, |list| list.iter().filter_map(|n| n["row"].as_u64()).collect());
  let cosines: Vec<f64> = body["neighbours"].as_array().map_or_else(Vec::new, |list| {
    list.iter().filter_map(|n| n["cosine"].as_f64()).collect()
  });

  assert_eq!(reply.status, 200, "{}", reply.text());
  assert_eq!(found.len(), 3);
  // Same subject, test rows only, never the query itself, nearest first.
  assert!(
    found
      .iter()
      .all(|&row| row % 2 == 0 && row != 0 && usize::try_from(row).is_ok_and(|row| row < TEST)),
    "{found:?}"
  );
  assert!(cosines.windows(2).all(|pair| pair[0] >= pair[1]), "{cosines:?}");
  assert_eq!(body["query"]["subject"], "S01");
  assert_eq!(body["basis"]["searched"], TEST - 1);

  assert_eq!(
    get(&address, &format!("/api/space/{id}/neighbours?row=0&k=0"))?.status,
    400
  );
  assert_eq!(
    get(&address, &format!("/api/space/{id}/neighbours?row=0&k=51"))?.status,
    400
  );
  assert_eq!(get(&address, &format!("/api/space/{id}/neighbours?k=3"))?.status, 400);
  assert_eq!(
    get(&address, &format!("/api/space/{id}/neighbours?row=99"))?.status,
    400
  );

  Ok(())
}

#[test]
fn the_report_is_sent_as_stored() -> Checked {
  let (_dir, store, run, report) = one()?;
  let (_dashboard, address) = serve(&store, &options())?;

  let reply = get(&address, &format!("/api/space/{}/report", run.to_hex()))?;
  let body = reply.json()?;

  assert_eq!(reply.status, 200, "{}", reply.text());
  assert_eq!(body["report"], report);
  assert_eq!(body["role"], "test");
  assert_eq!(
    get(&address, &format!("/api/space/{}/report?role=train", run.to_hex()))?.status,
    404
  );

  Ok(())
}

#[test]
fn compare_lays_a_turned_copy_over_its_original_and_serves_the_cka_the_lens_stored() -> Checked {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let (a, _) = fixture(&store, 41, false)?;
  let (b, _) = fixture(&store, 42, true)?;
  let (_dashboard, address) = serve(&store, &options())?;
  let path = format!("/api/space/compare?a={}&b={}", a.to_hex(), b.to_hex());

  let reply = get(&address, &path)?;
  assert_eq!(reply.status, 200, "{}", reply.text());
  let frame = decode(&reply.body)?;
  let Some(Column::F32(displacement)) = frame.column("displacement") else {
    return Err("no displacement column".into());
  };

  assert_eq!(frame.header["shared"], TEST);
  assert!(displacement.iter().all(|&d| d < 1e-4), "{displacement:?}");
  assert_eq!(
    frame.header["matched_by"],
    format!("unit of readings {}", Key::from_bytes([7; 32]))
  );
  assert_eq!(frame.header["procrustes"]["reflected"], false);
  assert!(
    frame.header["cka"]["command"]
      .as_str()
      .is_some_and(|command| command.starts_with("the lens compare")),
    "with no stored comparison the reply says how to make one: {}",
    frame.header["cka"]
  );
  assert_eq!(frame.header["cka"]["job"]["kind"], "lens_compare");

  // A comparison `the lens compare` stored, pinned b before a: found either way round.
  let stored = serde_json::json!({
    "schema": the_lens::compare::COMPARE_SCHEMA, "a": Key::from_bytes([1; 32]), "b": Key::from_bytes([2; 32]),
    "a_labels": Key::from_bytes([3; 32]), "b_labels": Key::from_bytes([4; 32]), "readings": Key::from_bytes([7; 32]),
    "role": "test", "value": 0.97, "chance": 0.21, "p_permutation": 0.05, "permutations": 19, "rows": TEST,
    "shared": TEST, "basis": "fixture", "caption": "fixture",
  });
  let recipe = Recipe::new("lens.compare", Producer::built_in("fixture", "1"));
  let (comparison, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    Ok(vec![write_file(
      dir,
      "compare.json",
      &serde_json::to_vec(&stored).map_err(std::io::Error::other)?,
    )?])
  })?;
  store.pin(&the_lens::pins::compare_pin(&b, &a, Some("test")), &comparison.key())?;

  let frame = decode(&get(&address, &path)?.body)?;

  assert_eq!(frame.header["cka"]["key"], serde_json::json!(comparison.key()));
  assert_eq!(frame.header["cka"]["comparison"]["value"], 0.97);
  assert_eq!(frame.header["cka"]["comparison"]["chance"], 0.21);

  let same = get(
    &address,
    &format!("/api/space/compare?a={}&b={}", a.to_hex(), a.to_hex()),
  )?;
  assert_eq!(same.status, 400);

  Ok(())
}

#[test]
fn compare_refuses_two_runs_whose_rows_index_different_readings_and_names_both() -> Checked {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let (a, _) = fixture_on(&store, 43, Shape::Plain, 7)?;
  let (b, _) = fixture_on(&store, 44, Shape::Plain, 8)?;
  let (_dashboard, address) = serve(&store, &options())?;

  let reply = get(
    &address,
    &format!("/api/space/compare?a={}&b={}", a.to_hex(), b.to_hex()),
  )?;

  assert_eq!(reply.status, 400, "{}", reply.text());
  assert!(
    reply.text().contains(&Key::from_bytes([8; 32]).to_string()),
    "{}",
    reply.text()
  );

  Ok(())
}

#[test]
fn a_mirrored_picture_is_laid_over_its_original_and_said_to_be_reflected() -> Checked {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let (a, _) = fixture(&store, 45, false)?;
  let (b, _) = fixture_mirrored(&store, 46)?;
  let (_dashboard, address) = serve(&store, &options())?;

  let reply = get(
    &address,
    &format!("/api/space/compare?a={}&b={}", a.to_hex(), b.to_hex()),
  )?;
  assert_eq!(reply.status, 200, "{}", reply.text());
  let frame = decode(&reply.body)?;
  let Some(Column::F32(displacement)) = frame.column("displacement") else {
    return Err("no displacement column".into());
  };

  assert_eq!(frame.header["procrustes"]["reflected"], true);
  assert!(displacement.iter().all(|&d| d < 1e-4), "{displacement:?}");

  Ok(())
}

#[test]
fn the_index_names_every_run_the_lens_has_pinned_and_no_other() -> Checked {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let (a, _) = fixture(&store, 51, false)?;
  let (b, _) = fixture(&store, 52, false)?;
  let bare = testing::run(
    &store,
    &Synthetic {
      seed: 53,
      ..Synthetic::default()
    },
  )?;
  let (_dashboard, address) = serve(&store, &options())?;

  let reply = get(&address, "/api/space")?;
  let body = reply.json()?;

  assert_eq!(reply.status, 200, "{}", reply.text());

  let mut expected = vec![a.to_hex(), b.to_hex()];
  expected.sort();
  assert_eq!(body["runs"], serde_json::json!(expected));
  assert!(
    !reply.text().contains(&bare.to_hex()),
    "a run without a lens pin is left out"
  );

  Ok(())
}
