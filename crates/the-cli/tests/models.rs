//! The `the models` tree in a demo workspace (the tiny BERT `tiny-bert`), with `--json` and a failure path for each
//! action. `pin` and `fetch` are never run against the network: they are checked where they refuse, and where the
//! files are already in the store so that nothing is asked.

mod common;

use std::ffi::OsStr;
use std::path::PathBuf;

use common::{TestResult, demo, in_demo, json_in, refused_in, run_in, text};
use serde_json::Value;

#[expect(
  unused_imports,
  reason = "the module is empty for now; naming it proves its feature is on"
)]
use the_hub::testing as _;
#[expect(
  unused_imports,
  reason = "the module is empty for now; naming it proves its feature is on"
)]
use the_runs::testing as _;

#[test]
fn the_helpers_this_binary_needs_resolve() {
  // Naming one item of each helper proves that the crate's dev-dependencies list it.
  let _ = std::hint::black_box(tempfile::tempdir);
  let _ = std::hint::black_box(proptest::prelude::any::<u8>());
  let _ = std::hint::black_box(the::testing::scratch_workspace);
  let _ = std::hint::black_box(the_view::testing::tempdir);
}

/// The folder of the tiny BERT's three files, which the-text's own tests load.
fn bert_files() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../the-text/tests/fixtures/bert")
}

#[test]
fn ls_and_show_say_what_the_registry_holds_and_the_store_has() -> TestResult {
  let (_dir, made) = demo()?;

  let rows = json_in(&made, &["models", "ls"])?;
  let rows = rows.as_array().ok_or("the rows")?;

  assert_eq!(rows.len(), 1, "the demo registry has one model: {rows:?}");
  assert_eq!(rows[0]["name"], "tiny-bert");
  assert_eq!(rows[0]["status"], "candidate");
  assert_eq!(rows[0]["role"], "text-encoder");
  assert_eq!(rows[0]["license"], "MIT");
  assert_eq!(rows[0]["fetched"], true);
  assert_eq!(rows[0]["files"], 3);
  assert!(
    rows[0]["bytes"].as_u64().is_some_and(|bytes| bytes > 600_000),
    "{}",
    rows[0]
  );

  let none = json_in(&made, &["models", "ls", "--status", "verified"])?;
  assert_eq!(
    none.as_array().map(Vec::len),
    Some(0),
    "no demo model is verified: {none}"
  );

  let shown = json_in(&made, &["models", "show", "tiny-bert"])?;
  let files = shown["state"]["files"].as_array().ok_or("the files")?;

  assert_eq!(shown["entry"]["name"], "tiny-bert");
  assert_eq!(files.len(), 3);
  assert!(
    files
      .iter()
      .all(|file| file["present"] == true && file["key"].is_string()),
    "{files:?}"
  );

  let output = run_in(&made, &["models", "show", "tiny-bert"])?;
  let out = text(&output.stdout);

  assert!(output.status.success(), "{}", text(&output.stderr));
  assert!(
    out.contains("tokenizer.json") && out.contains("every file is in the store"),
    "{out}"
  );

  Ok(())
}

#[test]
fn an_unknown_model_or_status_is_refused_with_the_name() -> TestResult {
  let (_dir, made) = demo()?;

  for args in [
    ["models", "show", "no-such-model"],
    ["models", "verify", "no-such-model"],
  ] {
    let stderr = refused_in(&made, &args, 1)?;
    assert!(stderr.contains("no-such-model"), "{args:?}: {stderr}");
  }

  let stderr = refused_in(&made, &["models", "ls", "--status", "fine"], 2)?;
  assert!(stderr.contains("candidate") && stderr.contains("verified"), "{stderr}");

  Ok(())
}

#[test]
fn verify_hashes_the_stored_files_again_and_names_what_is_missing() -> TestResult {
  let (dir, made) = demo()?;

  let verified = json_in(&made, &["models", "verify", "tiny-bert"])?;
  assert_eq!(verified["name"], "tiny-bert");
  assert_eq!(verified["files"].as_array().map(Vec::len), Some(3));

  // A store that holds none of the model's files is refused with the fetch command, never asked to download.
  let empty = dir.path().join("empty-store");
  let output = run_in(
    &made,
    &[
      "--store",
      empty.to_str().ok_or("a path")?,
      "models",
      "verify",
      "tiny-bert",
    ],
  )?;
  let stderr = text(&output.stderr);

  assert_eq!(output.status.code(), Some(1), "{stderr}");
  assert!(stderr.contains("the models fetch tiny-bert"), "{stderr}");

  Ok(())
}

#[test]
fn add_imports_the_files_of_a_folder_under_the_same_keys() -> TestResult {
  let (dir, made) = demo()?;
  let second = dir.path().join("second-store");
  let second = second.to_str().ok_or("a path")?;
  let folder = bert_files();
  let folder = folder.to_str().ok_or("a path")?;

  let before = json_in(&made, &["--store", second, "models", "ls"])?;
  assert_eq!(
    before[0]["fetched"], false,
    "the second store holds none of the files: {before}"
  );

  let added = json_in(
    &made,
    &["--store", second, "models", "add", "tiny-bert", "--from", folder],
  )?;
  let keys = |document: &Value| -> Vec<Value> {
    document["files"]
      .as_array()
      .map_or_default(|files| files.iter().map(|file| file["key"].clone()).collect())
  };
  let first = json_in(&made, &["models", "show", "tiny-bert"])?;

  assert_eq!(
    keys(&added),
    keys(&first["state"]),
    "the same files make the same keys in either store"
  );

  let after = json_in(&made, &["--store", second, "models", "ls"])?;
  assert_eq!(after[0]["fetched"], true);

  // A store that holds none of the files cannot take them from a folder that is not there.
  let third = dir.path().join("third-store");
  let third = third.to_str().ok_or("a path")?;
  let stderr = refused_in(
    &made,
    &[
      "--store",
      third,
      "models",
      "add",
      "tiny-bert",
      "--from",
      "/nowhere/at/all",
    ],
    1,
  )?;
  assert!(
    stderr.contains("model.safetensors") || stderr.contains("nowhere"),
    "{stderr}"
  );

  let stderr = refused_in(&made, &["models", "add", "tiny-bert"], 2)?;
  assert!(stderr.contains("--from") && stderr.contains("--glove"), "{stderr}");

  Ok(())
}

#[test]
fn add_converts_a_glove_file_into_a_static_table_once() -> TestResult {
  let (_dir, made) = demo()?;
  let glove = bert_files().join("../reference/glove.txt");
  let glove = glove.to_str().ok_or("a path")?;

  let args = ["models", "add", "glove-tiny", "--glove", glove, "--license", "MIT"];
  let first = json_in(&made, &args)?;
  let again = json_in(&made, &args)?;

  assert_eq!(first["outcome"], "created");
  assert_eq!(again["outcome"], "hit", "the same file is a store hit");
  assert_eq!(first["key"], again["key"]);

  let stderr = refused_in(&made, &["models", "add", "glove-tiny", "--glove", glove], 2)?;
  assert!(stderr.contains("--license"), "{stderr}");

  Ok(())
}

#[test]
fn fetch_and_pin_exist_and_refuse_a_name_the_registry_lacks_before_any_request() -> TestResult {
  let (_dir, made) = demo()?;

  for (args, flag) in [
    (["models", "fetch", "--help"], "<MODEL>..."),
    (["models", "pin", "--help"], "--write"),
  ] {
    let output = run_in(&made, &args)?;
    assert!(output.status.success(), "{args:?}");
    assert!(
      text(&output.stdout).contains(flag),
      "{args:?}: {}",
      text(&output.stdout)
    );
  }

  // Both look the name up first; a name the registry lacks never reaches the network.
  let stderr = refused_in(&made, &["models", "fetch", "tiny-bert", "no-such-model"], 1)?;
  assert!(
    stderr.contains("nothing was downloaded") && stderr.contains("no-such-model"),
    "{stderr}"
  );

  let stderr = refused_in(&made, &["models", "pin", "no-such-model"], 1)?;
  assert!(stderr.contains("no-such-model"), "{stderr}");

  let stderr = refused_in(&made, &["models", "fetch"], 2)?;
  assert!(stderr.contains("<MODEL>"), "{stderr}");

  Ok(())
}

#[test]
fn fetch_of_a_model_whose_files_are_all_in_the_store_asks_nobody() -> TestResult {
  let (_dir, made) = demo()?;

  // Nothing listens here: a request would fail, so success shows that none was made.
  let mut command = in_demo(&made, &["--json", "models", "fetch", "tiny-bert"]);
  command.env("THE_HF_ENDPOINT", OsStr::new("http://127.0.0.1:9"));

  let output = command.output()?;
  assert!(output.status.success(), "{}", text(&output.stderr));

  let document: Value = serde_json::from_slice(&output.stdout)?;
  assert_eq!(document["models"][0]["name"], "tiny-bert");
  assert_eq!(document["models"][0]["files"].as_array().map(Vec::len), Some(3));

  Ok(())
}

#[test]
fn targets_and_pieces_are_built_once_and_found_after() -> TestResult {
  let (_dir, made) = demo()?;

  let targets = ["models", "targets", "--dataset", "demo", "--model", "tiny-bert"];
  let first = json_in(&made, &targets)?;
  let again = json_in(&made, &targets)?;

  assert_eq!(first["outcome"], "created");
  assert_eq!(again["outcome"], "hit");
  assert_eq!(first["key"], again["key"]);
  assert_eq!(first["dim"], 64, "the tiny BERT's width");
  assert_eq!(first["model"], "tiny-bert");

  // Narrowing the view to one task keeps the targets of every text of the dataset.
  let narrowed = json_in(&made, &[&targets[..], &["--tasks", "read"]].concat())?;
  assert_eq!(narrowed["key"], first["key"]);

  let pieces = ["models", "pieces", "--dataset", "demo", "--tokenizer", "tiny-bert"];
  let first = json_in(&made, &pieces)?;
  let again = json_in(&made, &pieces)?;

  assert_eq!(first["outcome"], "created");
  assert_eq!(again["outcome"], "hit");
  assert_eq!(first["key"], again["key"]);

  Ok(())
}

#[test]
fn targets_and_pieces_have_no_default_model_and_refuse_what_they_cannot_find() -> TestResult {
  let (_dir, made) = demo()?;

  let stderr = refused_in(&made, &["models", "targets", "--dataset", "demo"], 2)?;
  assert!(stderr.contains("--model"), "{stderr}");

  let stderr = refused_in(&made, &["models", "pieces", "--dataset", "demo"], 2)?;
  assert!(stderr.contains("--tokenizer"), "{stderr}");

  let stderr = refused_in(
    &made,
    &["models", "targets", "--dataset", "nope", "--model", "tiny-bert"],
    1,
  )?;
  assert!(stderr.contains("nope"), "{stderr}");

  let stderr = refused_in(&made, &["models", "targets", "--dataset", "demo", "--model", "nope"], 1)?;
  assert!(stderr.contains("nope"), "{stderr}");

  let stderr = refused_in(
    &made,
    &[
      "models",
      "targets",
      "--dataset",
      "demo",
      "--model",
      "tiny-bert",
      "--level",
      "paragraph",
    ],
    2,
  )?;
  assert!(
    ["sentence", "label", "word"].iter().all(|level| stderr.contains(level)),
    "a level that is not one names the three that are: {stderr}"
  );

  Ok(())
}

#[test]
fn parity_needs_a_reference_file_and_names_the_one_it_cannot_read() -> TestResult {
  let (dir, made) = demo()?;

  let stderr = refused_in(&made, &["models", "parity", "tiny-bert"], 2)?;
  assert!(stderr.contains("--reference"), "{stderr}");

  let missing = dir.path().join("reference.npz");
  let stderr = refused_in(
    &made,
    &[
      "models",
      "parity",
      "tiny-bert",
      "--reference",
      missing.to_str().ok_or("a path")?,
    ],
    1,
  )?;
  assert!(stderr.contains("reference.npz"), "{stderr}");

  Ok(())
}
