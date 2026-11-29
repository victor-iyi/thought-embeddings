//! `the obtain`: the parser's refusals, names refused before any request, a model and a dataset that are already
//! in the store (so nobody is asked), and the uploads a tiered run leaves on its tier when the command exits.

mod common;

use std::ffi::OsStr;
use std::fs;

use common::{TestResult, demo, in_demo, refused_in, results_file, text, the_with};
use serde_json::Value;
use the::store::Store;

/// The variables that send a request anywhere but nowhere: a dataset or model that is not asked for stays unasked.
const NOWHERE: [(&str, &str); 3] = [
  ("THE_HF_ENDPOINT", "http://127.0.0.1:9"),
  ("HTTPS_PROXY", "http://127.0.0.1:9"),
  ("HTTP_PROXY", "http://127.0.0.1:9"),
];

#[test]
fn obtain_with_nothing_named_is_refused_by_the_parser() -> TestResult {
  let (_dir, made) = demo()?;

  // `refused_in` also checks that nothing reached stdout.
  let stderr = refused_in(&made, &["obtain"], 2)?;

  assert!(
    stderr.contains("--dataset"),
    "the refusal names what is missing: {stderr}"
  );

  let flags = refused_in(&made, &["obtain", "--no-build"], 2)?;

  assert!(flags.contains("--model"), "{flags}");

  Ok(())
}

#[test]
fn obtain_refuses_an_unknown_dataset_or_model_before_any_request() -> TestResult {
  let (_dir, made) = demo()?;
  let before = Store::open(&made.store)?.status()?.artifacts;

  for args in [
    &["obtain", "--dataset", "no-such-dataset"][..],
    &["obtain", "--model", "no-such-model"][..],
    // One good name beside a bad one: nothing may start for the good one.
    &["obtain", "--model", "tiny-bert,no-such-model"][..],
  ] {
    let stderr = refused_in(&made, args, 1)?;

    assert!(stderr.contains("no-such-"), "{args:?} names what it refused: {stderr}");
  }

  assert_eq!(
    Store::open(&made.store)?.status()?.artifacts,
    before,
    "a refused name leaves no object behind"
  );

  Ok(())
}

#[test]
fn obtain_of_a_model_already_in_the_store_asks_nobody() -> TestResult {
  let (_dir, made) = demo()?;

  // Nothing listens here: a request would fail, so success shows that none was made.
  let mut command = in_demo(&made, &["--json", "obtain", "--model", "tiny-bert"]);
  command.env("THE_HF_ENDPOINT", OsStr::new("http://127.0.0.1:9"));

  let output = command.output()?;
  assert!(output.status.success(), "{}", text(&output.stderr));

  let document: Value = serde_json::from_slice(&output.stdout)?;

  assert_eq!(document["datasets"].as_array().map(Vec::len), Some(0));
  assert_eq!(document["models"][0]["name"], "tiny-bert");
  assert_eq!(document["models"][0]["files"].as_array().map(Vec::len), Some(3));

  let plain = in_demo(&made, &["obtain", "--model", "tiny-bert"]).output()?;

  assert!(
    text(&plain.stdout).contains("tiny-bert: every file is in the store"),
    "{}",
    text(&plain.stdout)
  );

  Ok(())
}

#[test]
fn obtain_help_names_every_flag() -> TestResult {
  let (_dir, made) = demo()?;
  let output = in_demo(&made, &["obtain", "--help"]).output()?;
  let help = text(&output.stdout);

  assert!(output.status.success(), "{}", text(&output.stderr));

  for flag in [
    "--dataset",
    "--model",
    "--no-build",
    "--jobs",
    "--downloads",
    "--refresh",
  ] {
    assert!(help.contains(flag), "{flag} is missing from:\n{help}");
  }

  Ok(())
}

/// A work folder with a zuco1 source of one unit under `zuco1`, and the store folder beside it.
fn corpus() -> Result<(tempfile::TempDir, std::path::PathBuf, std::path::PathBuf), std::io::Error> {
  let work = tempfile::tempdir()?;
  let (source, store) = (work.path().join("zuco1"), work.path().join("store"));

  fs::create_dir(&source)?;
  fs::write(source.join("resultsZAA_NR.mat"), results_file("A sentence."))?;

  Ok((work, source, store))
}

#[test]
fn obtain_of_a_built_fixture_dataset_makes_no_request() -> TestResult {
  let (work, source, store) = corpus()?;
  let source = source.to_str().ok_or("utf-8")?;

  let built = the_with(&store, &["ingest", "build", "--source", source], &[])?;
  assert!(built.status.success(), "{}", text(&built.stderr));

  // The pinned source index names every file present at its size, so the project is not listed; and should it be,
  // every route out of the process is refused.
  let mut env: Vec<(&str, &OsStr)> = NOWHERE.iter().map(|&(name, value)| (name, OsStr::new(value))).collect();
  env.push(("THE_DATA", work.path().as_os_str()));

  let obtained = the_with(&store, &["--json", "obtain", "--dataset", "zuco1"], &env)?;
  assert!(obtained.status.success(), "{}", text(&obtained.stderr));

  let document: Value = serde_json::from_slice(&obtained.stdout)?;
  let dataset = &document["datasets"][0];

  assert_eq!(dataset["dataset"], "zuco1");
  assert_eq!(dataset["fetch"]["downloaded"], 0, "nothing was downloaded: {dataset}");
  assert_eq!(dataset["fetch"]["transferred"], 0);
  assert_eq!(dataset["build"]["nothing_done"], true);
  assert!(dataset["build"]["fetch"].is_null(), "the fetch sits beside the build");

  Ok(())
}

#[test]
fn artifacts_made_with_a_remote_are_on_the_tier_when_the_command_exits() -> TestResult {
  let (work, source, store) = corpus()?;
  let remote = work.path().join("tier");
  fs::create_dir(&remote)?;

  let (source, remote) = (source.to_str().ok_or("utf-8")?, remote.to_str().ok_or("utf-8")?);

  let built = the_with(
    &store,
    &["--remote", remote, "ingest", "build", "--source", source],
    &[],
  )?;
  assert!(built.status.success(), "{}", text(&built.stderr));
  assert!(Store::open(&store)?.status()?.artifacts > 0, "the build made artifacts");

  // The command has exited: whatever it queued was flushed. A push that finds nothing to send proves it.
  let pushed = the_with(&store, &["--json", "--remote", remote, "store", "push"], &[])?;
  assert!(pushed.status.success(), "{}", text(&pushed.stderr));

  let document: Value = serde_json::from_slice(&pushed.stdout)?;

  assert_eq!(
    document["uploaded"], 0,
    "every object was already on the tier: {document}"
  );

  Ok(())
}

#[test]
fn a_missing_run_is_reported_before_the_device() -> TestResult {
  let (_dir, made) = demo()?;
  let missing = "0".repeat(64);

  // A device that cannot open would fail too, but the run lookup runs beside the device and its error is the one
  // reported. (A name that is no device at all is refused by the flag itself, before anything runs.)
  let stderr = refused_in(&made, &["embed", &missing, "--device", "cuda:7"], 1)?;

  assert!(
    stderr.contains("not finished") || stderr.contains("no run"),
    "the read's error, not the device's: {stderr}"
  );
  assert!(!stderr.contains("cuda:7"), "{stderr}");

  Ok(())
}
