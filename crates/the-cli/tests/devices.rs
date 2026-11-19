//! The `the devices` tree: the list as text and `--json`, the warm-up in a demo workspace, and its failure paths.

mod common;

use common::{TestResult, demo, json_in, refused_in, text, the};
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

#[test]
fn ls_lists_the_devices_of_every_compiled_in_backend_as_json() -> TestResult {
  let dir = tempfile::tempdir()?;
  let output = the(dir.path(), &["--json", "devices", "ls"])?;
  assert!(output.status.success(), "{}", text(&output.stderr));

  let document: Value = serde_json::from_slice(&output.stdout)?;
  let built = document["built"].as_array().ok_or("the built backends")?;
  let devices = document["devices"].as_array().ok_or("the devices")?;

  assert!(
    built.iter().any(|name| name == "flex"),
    "Flex is always built: {built:?}"
  );
  assert!(!devices.is_empty(), "a build with a backend lists a device");

  for device in devices {
    let id = device["id"].as_str().ok_or("a device's id")?;
    let backend = device["backend"].as_str().ok_or("a device's backend")?;

    assert!(id.starts_with(backend), "the id {id} names its backend {backend}");
    assert_eq!(
      device["fingerprint"].as_str().map(str::len),
      Some(64),
      "a BLAKE3 fingerprint"
    );
  }

  Ok(())
}

#[test]
fn ls_prints_a_table_that_names_each_device() -> TestResult {
  let dir = tempfile::tempdir()?;
  let output = the(dir.path(), &["devices", "ls"])?;
  assert!(output.status.success(), "{}", text(&output.stderr));

  let out = text(&output.stdout);

  assert!(out.starts_with("backends compiled in: "), "{out}");
  assert!(out.contains("flex:0"), "{out}");
  assert!(!out.contains('\u{1b}'), "--color never prints no escape codes");

  Ok(())
}

#[test]
fn there_is_no_precision_check_subcommand() -> TestResult {
  let dir = tempfile::tempdir()?;
  let output = the(dir.path(), &["devices", "check"])?;

  assert_eq!(output.status.code(), Some(2), "{}", text(&output.stderr));
  assert!(
    text(&output.stderr).contains("unrecognized subcommand 'check'"),
    "{}",
    text(&output.stderr)
  );

  Ok(())
}

#[test]
fn warm_runs_one_pass_per_distinct_shape_of_each_distinct_recipe() -> TestResult {
  let (_dir, made) = demo()?;

  let document = json_in(
    &made,
    &["devices", "warm", "demo", "--dataset", "demo", "--device", "flex:0"],
  )?;
  let runs = document["runs"].as_array().ok_or("the reports")?;

  assert_eq!(document["device"], "flex:0");
  assert_eq!(
    runs.len(),
    2,
    "the demo's two arms are two distinct recipes: {document}"
  );

  for report in runs {
    let shapes = report["shapes"].as_array().ok_or("the shapes")?;

    assert_eq!(report["count"].as_u64(), Some(shapes.len() as u64), "{report}");
    assert!(
      report["steps"]
        .as_u64()
        .is_some_and(|steps| steps >= report["count"].as_u64().unwrap_or(u64::MAX))
    );
    assert!(
      shapes
        .iter()
        .all(|shape| shape["first_ms"].as_f64().is_some_and(|ms| ms >= 0.0)),
      "{report}"
    );
  }

  // Nothing of a run is stored: warming leaves every planned run pending.
  let listed = json_in(&made, &["runs", "ls", "--state", "finished"])?;
  assert_eq!(listed.as_array().map(Vec::len), Some(0), "{listed}");

  Ok(())
}

#[test]
fn warm_refuses_an_unknown_experiment_a_missing_dataset_and_an_unknown_device() -> TestResult {
  let (_dir, made) = demo()?;

  let stderr = refused_in(&made, &["devices", "warm", "nope", "--dataset", "demo"], 1)?;
  assert!(stderr.contains("nope"), "{stderr}");

  let stderr = refused_in(&made, &["devices", "warm", "demo"], 2)?;
  assert!(stderr.contains("--dataset"), "{stderr}");

  let stderr = refused_in(
    &made,
    &["devices", "warm", "demo", "--dataset", "demo", "--device", "cuda:7"],
    1,
  )?;
  assert!(stderr.contains("cuda"), "{stderr}");

  Ok(())
}
