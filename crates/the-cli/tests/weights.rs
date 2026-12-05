//! The `the weights` tree and `the embed`, in a demo workspace with one finished run, each with `--json` and a failure
//! path: the containers, a file's header, every export format with the same digest, an import that gives that digest
//! back, and embeddings that are the ones the library stores. The `windowed` module does the same round trip for a
//! windowed run on readers of fixated words, checked by `the weights import --check`.

mod common;

#[path = "weights/windowed.rs"]
mod windowed;

use std::path::Path;

use common::{TestResult, demo, json_in, refused_in, run_in, text, the, trained};
use serde_json::Value;
use the::compute::{Compute, DeviceSpec, Settings};
use the::store::{Cancel, Store};
use the::view::Role;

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

/// `path` as text, for an argument.
fn arg(path: &Path) -> Result<&str, Box<dyn std::error::Error>> {
  path.to_str().ok_or_else(|| "a path that is not text".into())
}

#[test]
fn formats_lists_the_four_containers_and_opens_no_store() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = dir.path().join("store");

  let output = the(&store, &["--json", "weights", "formats"])?;
  assert!(output.status.success(), "{}", text(&output.stderr));

  let rows: Value = serde_json::from_slice(&output.stdout)?;
  let rows = rows.as_array().ok_or("the rows")?;
  let names: Vec<&str> = rows.iter().filter_map(|row| row["name"].as_str()).collect();

  assert_eq!(names, ["bpk", "safetensors", "torch", "onnx"]);
  assert_eq!(rows[3]["read"], false, "an ONNX graph is never read back as a module");
  assert_eq!(rows[2]["namings"], serde_json::json!(["torch"]));
  assert_eq!(rows[1]["namings"], serde_json::json!(["burn", "torch"]));
  assert!(!store.exists(), "the table needs no store");

  let output = the(&store, &["weights", "formats"])?;
  assert!(text(&output.stdout).contains("safetensors"), "{}", text(&output.stdout));

  Ok(())
}

#[test]
fn an_export_the_container_cannot_hold_is_refused_before_a_store_is_opened() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = dir.path().join("store");
  let out = dir.path().join("weights");

  for (extra, said) in [
    (&["--format", "torch", "--naming", "burn"][..], "PyTorch names only"),
    (&["--format", "bpk", "--naming", "torch"], "Burn names only"),
    (&["--format", "onnx", "--state"], "no optimiser state"),
    (&["--format", "torch", "--state"], "optimiser"),
  ] {
    let args = [
      &["weights", "export", "0123456789ab"][..],
      extra,
      &["--out", arg(&out)?],
    ]
    .concat();
    let output = the(&store, &args)?;
    let stderr = text(&output.stderr);

    assert_eq!(output.status.code(), Some(1), "{extra:?}: {stderr}");
    assert!(stderr.contains(said), "{extra:?}: {stderr}");
  }

  assert!(!store.exists() && !out.exists(), "a refused request touches nothing");

  let output = the(&store, &["weights", "export", "0123456789ab", "--out", arg(&out)?])?;
  assert_eq!(
    output.status.code(),
    Some(2),
    "--format is required: {}",
    text(&output.stderr)
  );

  Ok(())
}

#[test]
fn inspect_reads_a_header_and_refuses_what_is_not_a_weight_file() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = dir.path().join("store");

  let missing = the(&store, &["weights", "inspect", arg(&dir.path().join("nope.pt"))?])?;
  assert_eq!(missing.status.code(), Some(1));
  assert!(text(&missing.stderr).contains("nope.pt"), "{}", text(&missing.stderr));

  let note = dir.path().join("note.txt");
  std::fs::write(
    &note,
    "not a weight file at all, but long enough to have a header to read",
  )?;

  let refused = the(&store, &["weights", "inspect", arg(&note)?])?;
  assert_eq!(refused.status.code(), Some(1));
  assert!(text(&refused.stderr).contains("note.txt"), "{}", text(&refused.stderr));
  assert!(!store.exists(), "inspect needs no store");

  Ok(())
}

#[test]
fn every_container_holds_the_same_weights_and_says_so_in_its_digest() -> TestResult {
  let (dir, made) = demo()?;
  let run = trained(&made, "S1")?;
  let out = dir.path().join("out");
  std::fs::create_dir(&out)?;

  let mut digests = Vec::new();

  for (format, naming, file) in [
    ("bpk", "burn", "m.bpk"),
    ("safetensors", "burn", "m.safetensors"),
    ("safetensors", "torch", "t.safetensors"),
    ("torch", "torch", "m.pt"),
  ] {
    let path = out.join(file);
    let exported = json_in(
      &made,
      &[
        "weights",
        "export",
        &run,
        "--format",
        format,
        "--naming",
        naming,
        "--out",
        arg(&path)?,
      ],
    )?;

    assert_eq!(exported["run"], run.as_str());
    assert_eq!(exported["format"], format);
    assert_eq!(exported["naming"], naming);
    assert_eq!(exported["weights"], "selected");
    assert!(exported["bytes"].as_u64().is_some_and(|bytes| bytes > 0), "{exported}");
    assert!(
      out.join(format!("{file}.export.json")).exists(),
      "the card goes beside the file"
    );

    let inspected = json_in(&made, &["weights", "inspect", arg(&path)?])?;
    assert_eq!(inspected["format"], format, "{file}");

    digests.push(exported["digest"].clone());
  }

  assert!(
    digests.windows(2).all(|pair| pair[0] == pair[1]),
    "one digest in every container: {digests:?}"
  );

  let safetensors = json_in(&made, &["weights", "inspect", arg(&out.join("m.safetensors"))?])?;
  assert_eq!(safetensors["metadata"]["the.run"], run.as_str());
  assert!(
    safetensors["tensors"]
      .as_array()
      .is_some_and(|tensors| !tensors.is_empty())
  );

  // The bytes depend on the weights and the options alone.
  let again = out.join("again.safetensors");
  json_in(
    &made,
    &[
      "weights",
      "export",
      &run,
      "--format",
      "safetensors",
      "--out",
      arg(&again)?,
    ],
  )?;
  assert_eq!(std::fs::read(&again)?, std::fs::read(out.join("m.safetensors"))?);

  Ok(())
}

#[test]
fn an_onnx_export_is_a_graph_over_the_encoder_and_a_second_name_is_refused() -> TestResult {
  let (dir, made) = demo()?;
  let run = trained(&made, "S1")?;
  let graph = dir.path().join("encoder.onnx");

  let exported = json_in(
    &made,
    &["weights", "export", &run, "--format", "onnx", "--out", arg(&graph)?],
  )?;
  assert_eq!(exported["format"], "onnx");

  let inspected = json_in(&made, &["weights", "inspect", arg(&graph)?])?;

  assert_eq!(inspected["format"], "onnx");
  assert_eq!(inspected["graph"]["opset"], 20);
  assert_eq!(inspected["graph"]["outputs"][0]["name"], "embeddings");

  // A name that is not a run, and a run that is planned but not finished, have nothing to export.
  json_in(
    &made,
    &[
      "train",
      "plan",
      "demo",
      "--dataset",
      "demo",
      "--arms",
      "base",
      "--seeds",
      "1",
    ],
  )?;

  let stderr = refused_in(
    &made,
    &[
      "weights",
      "export",
      "nope",
      "--format",
      "bpk",
      "--out",
      arg(&dir.path().join("x"))?,
    ],
    1,
  )?;
  assert!(stderr.contains("no run is known as"), "{stderr}");

  let stderr = refused_in(
    &made,
    &[
      "weights",
      "export",
      "demo/base/demo/loso/S5/1",
      "--format",
      "bpk",
      "--out",
      arg(&dir.path().join("y"))?,
    ],
    1,
  )?;
  assert!(stderr.contains("is not finished"), "{stderr}");

  Ok(())
}

#[test]
fn the_optimiser_state_rides_along_only_when_the_run_kept_a_last_state() -> TestResult {
  let (dir, made) = demo()?;
  let kept = trained(&made, "S1")?;
  let out = dir.path().join("out");
  std::fs::create_dir(&out)?;

  let exported = json_in(
    &made,
    &[
      "weights",
      "export",
      &kept,
      "--format",
      "bpk",
      "--state",
      "--out",
      arg(&out.join("last.bpk"))?,
    ],
  )?;

  assert_eq!(
    exported["weights"], "last",
    "the moments belong to the last state's weights"
  );
  assert!(
    out.join("last.optim.bpk").exists(),
    "the optimiser's record sits beside the weights"
  );

  let in_file = out.join("last.safetensors");
  json_in(
    &made,
    &[
      "weights",
      "export",
      &kept,
      "--format",
      "safetensors",
      "--state",
      "--out",
      arg(&in_file)?,
    ],
  )?;

  let inspected = json_in(&made, &["weights", "inspect", arg(&in_file)?])?;
  let tensors = inspected["tensors"].as_array().ok_or("the tensors")?;

  assert!(
    tensors
      .iter()
      .any(|tensor| tensor["name"].as_str().is_some_and(|name| name.starts_with("optim/")))
  );

  // A run that kept only its best state has no moments to export.
  let plain = json_in(
    &made,
    &[
      "train",
      "run",
      "demo",
      "--dataset",
      "demo",
      "--held-out",
      "S2",
      "--seed",
      "1",
    ],
  )?;
  let plain = plain["run"].as_str().ok_or("a key")?.to_owned();
  let stderr = refused_in(
    &made,
    &[
      "weights",
      "export",
      &plain,
      "--format",
      "bpk",
      "--state",
      "--out",
      arg(&out.join("none.bpk"))?,
    ],
    1,
  )?;

  assert!(stderr.contains("kept no last state"), "{stderr}");
  assert!(
    !out.join("none.bpk").exists(),
    "nothing is written for a refused export"
  );

  Ok(())
}

#[test]
fn an_import_gives_the_exported_weights_back_with_the_same_digest() -> TestResult {
  let (dir, made) = demo()?;
  let run = trained(&made, "S1")?;
  let recipe = made.root.join("experiments/recipes/demo.toml");
  let recipe = arg(&recipe)?;

  for (format, naming, file, from) in [
    ("safetensors", "burn", "m.safetensors", "safetensors"),
    ("safetensors", "torch", "t.safetensors", "safetensors"),
    ("torch", "torch", "m.pt", "torch"),
  ] {
    let path = dir.path().join(file);
    let exported = json_in(
      &made,
      &[
        "weights",
        "export",
        &run,
        "--format",
        format,
        "--naming",
        naming,
        "--out",
        arg(&path)?,
      ],
    )?;

    let again = dir.path().join(format!("{file}.bpk"));
    let imported = json_in(
      &made,
      &[
        "weights",
        "import",
        arg(&path)?,
        "--from",
        from,
        "--model",
        "encoder",
        "--recipe",
        recipe,
        "--dataset",
        "demo",
        "--out",
        arg(&again)?,
      ],
    )?;

    assert_eq!(
      imported["digest"], exported["digest"],
      "{file}: the same weights come back"
    );
    assert_eq!(imported["missing"], serde_json::json!([]), "{file}");
    assert_eq!(imported["unused"], serde_json::json!([]), "{file}");
    assert!(
      imported["applied"].as_u64().is_some_and(|count| count > 0),
      "{file}: {imported}"
    );

    let inspected = json_in(&made, &["weights", "inspect", arg(&again)?])?;
    assert_eq!(inspected["format"], "bpk");
  }

  Ok(())
}

#[test]
fn an_import_that_does_not_fit_the_recipe_the_file_or_the_flags_is_refused() -> TestResult {
  let (dir, made) = demo()?;
  let run = trained(&made, "S1")?;
  let recipe = made.root.join("experiments/recipes/demo.toml");
  let recipe = arg(&recipe)?;
  let file = dir.path().join("m.safetensors");

  json_in(
    &made,
    &[
      "weights",
      "export",
      &run,
      "--format",
      "safetensors",
      "--out",
      arg(&file)?,
    ],
  )?;

  let import = |extra: &[&str]| -> Result<String, Box<dyn std::error::Error>> {
    let base = [
      "weights",
      "import",
      arg(&file)?,
      "--recipe",
      recipe,
      "--dataset",
      "demo",
    ];

    refused_in(&made, &[&base[..], extra].concat(), 1)
  };

  // A safetensors file is not the container `--from torch` names.
  let stderr = import(&["--from", "torch", "--model", "encoder"])?;
  assert!(
    stderr.contains("is a safetensors file, not the torch file `--from torch` names")
      && stderr.contains("hint: `the weights inspect"),
    "{stderr}"
  );

  let stderr = import(&["--from", "safetensors", "--model", "windowed"])?;
  assert!(
    stderr.contains("the recipe builds the encoder model, not the windowed one"),
    "{stderr}"
  );

  let stderr = refused_in(
    &made,
    &[
      "weights",
      "import",
      arg(&file)?,
      "--from",
      "safetensors",
      "--model",
      "encoder",
      "--recipe",
      "nope.toml",
      "--dataset",
      "demo",
    ],
    1,
  )?;
  assert!(stderr.contains("nope.toml"), "{stderr}");

  let stderr = refused_in(
    &made,
    &[
      "weights",
      "import",
      arg(&file)?,
      "--from",
      "safetensors",
      "--model",
      "encoder",
      "--recipe",
      recipe,
      "--dataset",
      "nope",
    ],
    1,
  )?;
  assert!(stderr.contains("nope"), "{stderr}");

  let stderr = refused_in(
    &made,
    &["weights", "import", arg(&file)?, "--from", "onnx", "--model", "encoder"],
    2,
  )?;
  assert!(
    stderr.contains("torch") && stderr.contains("safetensors"),
    "the two containers `--from` takes: {stderr}"
  );

  Ok(())
}

#[test]
fn embed_writes_the_rows_the_library_stores_in_the_columns_verdict_reads() -> TestResult {
  let (dir, made) = demo()?;
  let run = trained(&made, "S1")?;
  let npz = dir.path().join("test.npz");

  let printed = json_in(&made, &["embed", &run, "--role", "test", "--out", arg(&npz)?])?;

  assert_eq!(printed["run"], run.as_str());
  assert_eq!(printed["dim"], 64, "the tiny BERT's width");
  assert_eq!(printed["roles"], serde_json::json!({ "test": printed["rows"] }));

  let read = the::verdict::NpzReadings::open(&npz)?;
  let rows = usize::try_from(printed["rows"].as_u64().ok_or("the rows")?)?;

  assert!(rows > 0);
  assert_eq!((read.embeddings.len(), read.embeddings.dim()), (rows, 64));
  assert_eq!(read.readings.len(), rows);

  let columns = read.readings.columns();
  assert_eq!(
    columns.subjects,
    ["S1"],
    "the test role is the held-out subject's readings"
  );
  assert!(
    columns.stimulus.iter().any(|&id| id != 0),
    "the readings name their texts"
  );

  // The rows are the ones the store holds for the run, to the bit.
  let store = Store::open(&made.store)?;
  let key = run.parse()?;
  let finished = the::train::find_finished(&store, &key)?.ok_or("the run is finished")?;
  let tuning = tempfile::tempdir()?;
  let compute = Compute::resolve(Some(DeviceSpec::FLEX), &Settings::in_dir(tuning.path()))?;
  let stored = the::train::embed(&store, &finished, &[Role::Test], &compute, &Cancel::default())?;

  assert_eq!(stored.units.len(), rows);

  let widened: Vec<f64> = stored.vectors.iter().map(|&value| f64::from(value)).collect();
  assert_eq!(read.embeddings.as_slice(), widened.as_slice());

  Ok(())
}

#[test]
fn embed_counts_every_role_by_default_and_refuses_what_it_cannot_embed() -> TestResult {
  let (_dir, made) = demo()?;
  let run = trained(&made, "S1")?;

  let all = json_in(&made, &["embed", &run])?;
  let roles = all["roles"].as_object().ok_or("the roles")?;

  assert!(
    ["train", "validation", "test"]
      .iter()
      .all(|role| roles.contains_key(*role)),
    "{all}"
  );

  let total: u64 = roles.values().filter_map(Value::as_u64).sum();
  assert_eq!(all["rows"].as_u64(), Some(total));

  let output = run_in(&made, &["embed", &run, "--role", "test"])?;
  assert!(
    text(&output.stdout).contains("embeddings of width 64"),
    "{}",
    text(&output.stdout)
  );

  let stderr = refused_in(&made, &["embed", "nope"], 1)?;
  assert!(stderr.contains("no run is known as"), "{stderr}");

  json_in(
    &made,
    &[
      "train",
      "plan",
      "demo",
      "--dataset",
      "demo",
      "--arms",
      "base",
      "--seeds",
      "1",
    ],
  )?;

  let stderr = refused_in(&made, &["embed", "demo/base/demo/loso/S5/1"], 1)?;
  assert!(stderr.contains("is not finished"), "{stderr}");

  let stderr = refused_in(&made, &["embed", &run, "--role", "everyone"], 2)?;
  assert!(stderr.contains("validation"), "{stderr}");

  Ok(())
}

/// `the weights import WEIGHTS --check REFERENCE` on the fold holding out S1 (split with seed 1) and any `extra`
/// arguments, run to its end.
fn checked(
  made: &the::testing::DemoWorkspace,
  weights: &Path,
  reference: &Path,
  json: bool,
  extra: &[&str],
) -> Result<std::process::Output, Box<dyn std::error::Error>> {
  let recipe = made.root.join("experiments/recipes/demo.toml");
  let mut args = vec![
    "weights",
    "import",
    arg(weights)?,
    "--from",
    "safetensors",
    "--model",
    "encoder",
  ];

  if json {
    args.insert(0, "--json");
  }

  args.extend([
    "--recipe",
    arg(&recipe)?,
    "--dataset",
    "demo",
    "--check",
    arg(reference)?,
  ]);
  args.extend(["--held-out", "S1", "--seed", "1"]);
  args.extend(extra);

  Ok(run_in(made, &args)?)
}

#[test]
fn an_imported_model_embeds_the_fold_to_the_rows_a_run_wrote_and_a_changed_vector_names_its_unit() -> TestResult {
  let (dir, made) = demo()?;
  let run = trained(&made, "S1")?;
  let reference = dir.path().join("reference.npz");
  let weights = dir.path().join("m.safetensors");

  let printed = json_in(&made, &["embed", &run, "--out", arg(&reference)?])?;
  let rows = printed["rows"].as_u64().ok_or("the rows")?;

  json_in(
    &made,
    &[
      "weights",
      "export",
      &run,
      "--format",
      "safetensors",
      "--out",
      arg(&weights)?,
    ],
  )?;

  // The weights come back through the file, so the model embeds what the run's own model embedded.
  let clean = checked(&made, &weights, &reference, true, &[])?;
  assert!(clean.status.success(), "{}", text(&clean.stderr));

  let report: Value = serde_json::from_slice(&clean.stdout)?;
  let check = &report["check"];

  assert_eq!(check["compared"].as_u64(), Some(rows), "{report}");
  assert_eq!(check["missing_in_reference"], 0);
  assert_eq!(check["missing_in_model"], 0);
  assert_eq!(check["within_tolerance"], true);
  assert_eq!(check["differing"], serde_json::json!([]));
  // Export, import and embed run on one device here, so the round trip reproduces every value exactly.
  assert_eq!(check["largest"].as_f64(), Some(0.0), "{check}");
  assert_eq!(check["tolerance"], 1e-4);

  let said = text(&checked(&made, &weights, &reference, false, &[])?.stdout);

  assert!(
    said.contains(&format!(
      "{rows} unit(s) compared, 0 missing in the reference, 0 missing in the model"
    )),
    "{said}"
  );
  assert!(said.contains("(tolerance 1e-4): within tolerance"), "{said}");

  // One vector of the reference moves by far more than the tolerance.
  let mut changed = the::verdict::NpzReadings::open(&reference)?;
  let dim = changed.embeddings.dim();
  let mut values = changed.embeddings.as_slice().to_vec();

  values[3 * dim] += 0.5;
  changed.embeddings = the::verdict::Embeddings::new(values, dim)?;

  let tampered = dir.path().join("tampered.npz");
  changed.write(&tampered)?;

  let failed = checked(&made, &weights, &tampered, true, &[])?;
  assert_eq!(failed.status.code(), Some(1), "{}", text(&failed.stderr));

  let report: Value = serde_json::from_slice(&failed.stdout)?;
  let check = &report["check"];
  let differing = check["differing"].as_array().ok_or("the units")?;

  assert_eq!(check["within_tolerance"], false);
  assert_eq!(differing.len(), 1, "only the changed vector: {check}");
  assert_eq!(differing[0]["subject"], changed.readings.subject_name(3));
  assert_eq!(differing[0]["content_id"], changed.readings.stimulus(3));
  assert!(differing[0]["largest"].as_f64().is_some_and(|largest| largest > 0.4));

  let said = text(&checked(&made, &weights, &tampered, false, &[])?.stdout);

  assert!(said.contains("NOT within tolerance"), "{said}");
  assert!(said.contains("differs: unit "), "{said}");

  Ok(())
}

#[test]
fn a_check_splits_the_fold_over_the_tasks_the_reference_names() -> TestResult {
  let (dir, made) = demo()?;
  let recipe = made.root.join("experiments/recipes/demo.toml");
  let reference = dir.path().join("reference.npz");
  let weights = dir.path().join("m.safetensors");

  // A run on one of the dataset's two tasks: its fold, and the transforms fitted on it, hold no reading of the other.
  let trained = json_in(
    &made,
    &[
      "train",
      "run",
      "--recipe",
      arg(&recipe)?,
      "--scratch",
      "--dataset",
      "demo",
      "--held-out",
      "S1",
      "--seed",
      "1",
      "--tasks",
      "read",
    ],
  )?;
  let run = trained["run"].as_str().ok_or("the run's key")?;

  json_in(&made, &["embed", run, "--out", arg(&reference)?])?;
  json_in(
    &made,
    &[
      "weights",
      "export",
      run,
      "--format",
      "safetensors",
      "--out",
      arg(&weights)?,
    ],
  )?;

  // With no `--tasks` the check reads the run's one task from the reference and reproduces every value.
  let clean = checked(&made, &weights, &reference, true, &[])?;
  assert!(clean.status.success(), "{}", text(&clean.stderr));

  let report: Value = serde_json::from_slice(&clean.stdout)?;
  let check = &report["check"];

  assert_eq!(check["tasks"], serde_json::json!(["read"]), "{report}");
  assert_eq!(check["tasks_from"], "reference");
  assert_eq!(check["missing_in_reference"], 0, "{check}");
  assert_eq!(check["largest"].as_f64(), Some(0.0), "{check}");

  let said = text(&checked(&made, &weights, &reference, false, &[])?.stdout);
  assert!(
    said.contains("on the fold holding out S1 over tasks read (from the reference):"),
    "{said}"
  );

  // The run's own task named with `--tasks` reproduces it the same way.
  let named = checked(&made, &weights, &reference, true, &["--tasks", "read"])?;
  assert!(named.status.success(), "{}", text(&named.stderr));

  let report: Value = serde_json::from_slice(&named.stdout)?;
  assert_eq!(report["check"]["tasks_from"], "flag", "{report}");
  assert_eq!(report["check"]["largest"].as_f64(), Some(0.0), "{report}");

  // A reference of the held-out subject alone carries only that subject's tasks, so they are not taken on trust.
  let test_only = dir.path().join("test.npz");
  json_in(&made, &["embed", run, "--role", "test", "--out", arg(&test_only)?])?;

  let refused = checked(&made, &weights, &test_only, false, &[])?;
  assert_eq!(refused.status.code(), Some(1), "{}", text(&refused.stdout));
  assert!(text(&refused.stderr).contains("--tasks"), "{}", text(&refused.stderr));

  // Naming both tasks builds a fold the run never had: its extra readings are counted and the check fails.
  let widened = checked(&made, &weights, &reference, true, &["--tasks", "listen,read"])?;
  assert_eq!(widened.status.code(), Some(1), "{}", text(&widened.stderr));

  let report: Value = serde_json::from_slice(&widened.stdout)?;
  let check = &report["check"];

  assert_eq!(check["tasks"], serde_json::json!(["listen", "read"]), "{report}");
  assert!(
    check["missing_in_reference"].as_u64().is_some_and(|extra| extra > 0),
    "{check}"
  );
  assert_eq!(check["within_tolerance"], false);

  Ok(())
}

#[test]
fn a_check_names_a_reference_it_cannot_read_and_needs_the_fold_it_was_made_on() -> TestResult {
  let (dir, made) = demo()?;
  let run = trained(&made, "S1")?;
  let recipe = made.root.join("experiments/recipes/demo.toml");
  let file = dir.path().join("m.safetensors");

  json_in(
    &made,
    &[
      "weights",
      "export",
      &run,
      "--format",
      "safetensors",
      "--out",
      arg(&file)?,
    ],
  )?;

  let check = |extra: &[&str], code: i32| -> Result<String, Box<dyn std::error::Error>> {
    let base = [
      "weights",
      "import",
      arg(&file)?,
      "--from",
      "safetensors",
      "--model",
      "encoder",
      "--recipe",
      arg(&recipe)?,
      "--dataset",
      "demo",
      "--check",
      "missing.npz",
    ];

    refused_in(&made, &[&base[..], extra].concat(), code)
  };

  let stderr = check(&["--held-out", "S1"], 1)?;
  assert!(
    stderr.contains("missing.npz"),
    "a reference that is not there is named: {stderr}"
  );

  let stderr = check(&[], 2)?;
  assert!(stderr.contains("--held-out"), "--check needs the fold: {stderr}");

  Ok(())
}
