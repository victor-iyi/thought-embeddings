//! A peek into an artifact's file shows an array's type, shape, first rows and summary, or a text file's head, and
//! reads only a path the manifest lists; the store listing pages its artifacts by kind, largest first.

use the_store::{Determinism, NpyWriter, Producer, Recipe, Store};

use crate::support::{Checked, Failure, get, options, serve};

/// A store holding one artifact with an array (with one NaN) and a JSON file; its key.
fn stored() -> Result<(tempfile::TempDir, Store, String), Failure> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let recipe = Recipe::new("test.peeked", Producer::built_in("test", "1"));
  let mut values: Vec<f32> = (0..200_u16).map(f32::from).collect();
  values[7] = f32::NAN;

  let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    std::fs::write(dir.join("note.json"), r#"{"what": "a note"}"#)?;
    NpyWriter::write_array(dir, "values.npy", &[50, 4], &values)?;

    Ok(())
  })?;

  Ok((root, store, artifact.key().to_hex()))
}

#[test]
fn an_array_peek_shows_its_head_summary_and_histogram() -> Checked {
  let (_root, store, key) = stored()?;
  let (_dashboard, address) = serve(&store, &options())?;

  let peek = get(&address, &format!("/api/artifacts/{key}/peek?path=values.npy"))?.json()?;

  assert_eq!(peek["kind"], "npy");
  assert_eq!(
    (peek["dtype"].as_str(), peek["shape"].clone()),
    (Some("<f4"), serde_json::json!([50, 4]))
  );
  assert_eq!(
    peek["rows"][1],
    serde_json::json!([4.0, 5.0, 6.0, null]),
    "NaN is sent as null"
  );
  assert_eq!(peek["rows"].as_array().map(Vec::len), Some(16));
  assert_eq!(
    (peek["summary"]["min"].as_f64(), peek["summary"]["max"].as_f64()),
    (Some(0.0), Some(199.0))
  );
  assert_eq!(peek["summary"]["nan"], 1);

  let counts = peek["histogram"]["counts"].as_array().ok_or("counts")?;
  let total: u64 = counts.iter().filter_map(serde_json::Value::as_u64).sum();

  assert_eq!((counts.len(), total), (64, 199));

  let text = get(&address, &format!("/api/artifacts/{key}/peek?path=note.json"))?.json()?;

  assert_eq!(
    (text["kind"].as_str(), text["text"].as_str()),
    (Some("text"), Some(r#"{"what": "a note"}"#))
  );

  Ok(())
}

#[test]
fn a_peek_reads_only_what_the_manifest_lists() -> Checked {
  let (_root, store, key) = stored()?;
  let (_dashboard, address) = serve(&store, &options())?;

  for (path, status) in [
    (format!("/api/artifacts/{key}/peek?path=../../pins"), 404),
    (format!("/api/artifacts/{key}/peek?path=manifest.json"), 404),
    (format!("/api/artifacts/{key}/peek"), 400),
    ("/api/artifacts/ffff/peek?path=values.npy".to_owned(), 404),
  ] {
    let reply = get(&address, &path)?;

    assert_eq!(reply.status, status, "{path}: {}", reply.text());
  }

  Ok(())
}

#[test]
fn the_store_listing_pages_one_kind_largest_first() -> Checked {
  let (_root, store, _) = stored()?;

  for n in 0..3_u8 {
    let recipe = Recipe::new("test.sized", Producer::built_in("test", "1")).params(&n)?;
    store.get_or_create(&recipe, Determinism::Exact, |dir| {
      Ok(std::fs::write(dir.join("x.bin"), vec![0_u8; 10 * usize::from(n + 1)])?)
    })?;
  }

  let (_dashboard, address) = serve(&store, &options())?;
  let page = get(&address, "/api/store?kind=test.sized&size=2&page=0")?.json()?;
  let sizes: Vec<u64> = page["page"]["artifacts"]
    .as_array()
    .ok_or("a page")?
    .iter()
    .filter_map(|a| a["bytes"].as_u64())
    .collect();

  assert_eq!((page["page"]["matching"].as_u64(), sizes), (Some(3), vec![30, 20]));

  let next = get(&address, "/api/store?kind=test.sized&size=2&page=1")?.json()?;

  assert_eq!(next["page"]["artifacts"][0]["bytes"], 10);
  assert_eq!(get(&address, "/api/store?size=0")?.status, 400);

  Ok(())
}
