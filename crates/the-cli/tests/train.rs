//! The `the train` tree end to end, in a demo workspace: the plain binary as a child process whose working directory
//! is the workspace, with the real text provider on `tiny-bert`, and real signals.
//!
//! - `plan --json` prints the keys the library computes for the same catalogue and store, and refuses what it must.
//! - `run` requires `--scratch` for a recipe file and refuses it for a catalogue name; a run prints one JSON document.
//! - The `run ID` line is printed once the run opens by that id, never before.
//! - SIGINT exits 130 after "state at update N kept", and the same command continues and finishes, whether it came
//!   before the first state was sealed or after; `kill -9` then the
//!   same command continues from the last state and never reads as superseded; `the runs rm --apply` on a stopped run,
//!   then the same command, finds the run's segments and finishes.
//! - `the runs pause`, `resume` and `stop` on a live run: a stopped trainer exits 3.
//! - `the train resume` on a run started with `--no-eval` and interrupted after its first seal finishes it without a
//!   held-out report: the start's `--no-eval` is recorded in the run's states.
//! - `worker --plan KEY` on a second store that shares a tier trains the plan another store published.
//! - `matrix` twice: the second launch is all hits; a recipe file is refused.
//!
//! Every wait has a deadline, and a child that outlives one is killed.
//!
//! # Examples
//!
//! ```text
//! cargo test -p the-cli --test train train_resume
//! ```
#![cfg(unix)]

mod common;

use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

use common::{ISOLATED_ENV, TestResult, binary, text};
use serde_json::Value;
use the::hub::Registry;
use the::store::{Cancel, DirTier, Key, Store};
use the::testing::{DemoWorkspace, demo_workspace};
use the::text::Provider;
use the::train::{Catalog, PlanOptions};

/// How long any one wait (a log line, a pin, an exit) may take before the test gives up.
const PATIENCE: Duration = Duration::from_secs(240);

// An interrupt that lands after this line and before the first update stops the run with nothing new kept; a test
// that expects a state to be kept also waits for the first seal.
/// The line the lifecycle logs once an attempt has joined its chain: what an interrupt waits for first.
const STARTED: &str = "train run started";

// The demo recipe trains its 12 updates in well under a second here; 100 epochs are 400 updates, a few seconds, so a
// signal sent once the run has started lands mid-run. A state every second gives the kill test a seal to wait for.
/// A scratch run of the demo recipe long enough to be interrupted, with a state every second and no evaluation.
const LONG: [&str; 14] = [
  "train",
  "run",
  "--recipe",
  "experiments/recipes/demo.toml",
  "--scratch",
  "--dataset",
  "demo",
  "--held-out",
  "S1",
  "--set",
  "budget.epochs=100",
  "--checkpoint-secs",
  "1",
  "--no-eval",
];

/// A demo workspace in a fresh folder, which goes with the returned directory.
fn demo() -> Result<(tempfile::TempDir, DemoWorkspace), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let made = demo_workspace(&dir.path().join("demo"))?;

  Ok((dir, made))
}

/// `the --color never -q <args>` in a cleaned environment, run from inside the demo workspace.
fn command(made: &DemoWorkspace, args: &[&str]) -> Command {
  let mut command = binary();
  command
    .current_dir(&made.root)
    .args(["--color", "never", "-q"])
    .args(args);

  command
}

/// Runs [`command`] to its end.
fn the(made: &DemoWorkspace, args: &[&str]) -> std::io::Result<Output> {
  command(made, args).output()
}

/// Runs [`command`] with `--json` and reads its one document, failing with its stderr when it did not succeed.
fn json(made: &DemoWorkspace, args: &[&str]) -> Result<Value, Box<dyn std::error::Error>> {
  let output = the(made, &[&["--json"], args].concat())?;
  assert!(output.status.success(), "{args:?}: {}", text(&output.stderr));

  Ok(serde_json::from_slice(&output.stdout)?)
}

/// Starts [`command`] with `--log-json log`, stdout dropped and stderr piped.
fn spawn(made: &DemoWorkspace, log: &Path, args: &[&str]) -> std::io::Result<Child> {
  command(made, args)
    .arg("--log-json")
    .arg(log)
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::piped())
    .spawn()
}

/// Sends `child` the signal `kill` names `flag` (`-INT`, `-KILL`).
fn signal(child: &Child, flag: &str) -> TestResult {
  let sent = Command::new("kill").args([flag, &child.id().to_string()]).status()?;
  assert!(sent.success(), "kill {flag}");

  Ok(())
}

/// Waits until `ready` holds, failing (and killing `child`) if it exits first or [`PATIENCE`] runs out.
fn wait_for(
  child: &mut Child,
  what: &str,
  mut ready: impl FnMut() -> Result<bool, Box<dyn std::error::Error>>,
) -> TestResult {
  let started = Instant::now();

  while !ready()? {
    if let Some(status) = child.try_wait()? {
      let (_, stderr) = finish(child)?;
      return Err(format!("the binary exited ({status:?}) before {what}: {stderr}").into());
    }

    if started.elapsed() > PATIENCE {
      child.kill()?;
      return Err(format!("the binary never reached {what}").into());
    }

    std::thread::sleep(Duration::from_millis(5));
  }

  Ok(())
}

/// Waits for `child` to exit and returns its exit code with its stderr, killing it and failing after [`PATIENCE`].
fn finish(child: &mut Child) -> Result<(Option<i32>, String), Box<dyn std::error::Error>> {
  let started = Instant::now();

  let status = loop {
    if let Some(status) = child.try_wait()? {
      break status;
    }

    if started.elapsed() > PATIENCE {
      child.kill()?;
      return Err("the binary did not exit".into());
    }

    std::thread::sleep(Duration::from_millis(10));
  };

  let mut stderr = String::new();

  if let Some(mut pipe) = child.stderr.take() {
    std::io::Read::read_to_string(&mut pipe, &mut stderr)?;
  }

  Ok((status.code(), stderr))
}

/// The events of the JSON log at `log` whose message is `message`.
fn logged(log: &Path, message: &str) -> Vec<Value> {
  std::fs::read_to_string(log).map_or_default(|events| {
    events
      .lines()
      .filter_map(|line| serde_json::from_str::<Value>(line).ok())
      .filter(|event| event["message"] == message)
      .collect()
  })
}

/// Whether the demo store holds a run's head pin: a segment has been sealed.
fn sealed(made: &DemoWorkspace) -> Result<bool, Box<dyn std::error::Error>> {
  Ok(
    Store::open(&made.store)?
      .pins()?
      .iter()
      .any(|(name, _)| name.starts_with("run.") && name.split('.').next_back() == Some("head")),
  )
}

/// The key of the first run of the demo store listed in `state`, if there is one.
fn listed(made: &DemoWorkspace, state: &str) -> Result<Option<String>, Box<dyn std::error::Error>> {
  let runs = json(made, &["runs", "ls", "--state", state])?;

  Ok(
    runs
      .as_array()
      .and_then(|runs| runs.first())
      .and_then(|run| run["key"].as_str())
      .map(str::to_owned),
  )
}

#[test]
fn the_new_variables_are_removed_from_every_child_environment() {
  for name in ["THE_DEVICE", "THE_HF_TOKEN", "THE_HF_ENDPOINT", "THE_DASH_BIND"] {
    assert!(ISOLATED_ENV.contains(&name), "{name} is isolated");
  }
}

#[test]
fn train_help_lists_every_action() -> TestResult {
  let output = binary().args(["train", "--help"]).output()?;
  assert!(output.status.success(), "{}", text(&output.stderr));

  let help = text(&output.stdout);

  for action in ["plan", "run", "matrix", "worker", "resume"] {
    assert!(help.contains(action), "{action}: {help}");
  }

  Ok(())
}

#[test]
fn plan_json_prints_the_keys_the_library_computes_for_the_same_catalogue_and_store() -> TestResult {
  let (_dir, made) = demo()?;
  let printed = json(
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

  let store = Store::open(&made.store)?;
  let catalog = Catalog::load(&made.root)?;
  let provider = Provider::new(Registry::load(&made.root)?);
  let options = PlanOptions {
    arms: Some(vec!["base".to_owned()]),
    seeds: Some(vec![1]),
    ..PlanOptions::default()
  };
  let plan = the::train::plan(&store, &catalog, "demo", "demo", &options, &provider, &Cancel::new())?;

  let rows = printed["runs"].as_array().ok_or("the runs")?;
  let keys: Vec<&str> = rows.iter().filter_map(|run| run["key"].as_str()).collect();
  let expected: Vec<String> = plan.runs.iter().map(|run| run.key.to_hex()).collect();

  assert_eq!(printed["key"], plan.key.to_hex());
  assert_eq!(keys, expected);
  assert!(!keys.is_empty(), "a fold per subject");
  assert!(
    rows.iter().all(|run| run["state"] == "pending"),
    "nothing trains: {printed}"
  );

  Ok(())
}

#[test]
fn plan_refuses_an_unknown_experiment_and_push_inputs_without_a_tier() -> TestResult {
  let (_dir, made) = demo()?;

  let unknown = the(&made, &["train", "plan", "nope", "--dataset", "demo"])?;
  assert_eq!(unknown.status.code(), Some(1));
  assert!(text(&unknown.stderr).contains("nope"), "{}", text(&unknown.stderr));

  let pushed = the(&made, &["train", "plan", "demo", "--dataset", "demo", "--push-inputs"])?;
  assert_eq!(pushed.status.code(), Some(1));
  assert!(text(&pushed.stderr).contains("--remote"), "{}", text(&pushed.stderr));

  Ok(())
}

#[test]
fn a_recipe_file_runs_only_with_scratch_and_a_catalogue_name_refuses_it() -> TestResult {
  let (_dir, made) = demo()?;

  let file = the(
    &made,
    &[
      "train",
      "run",
      "--recipe",
      "experiments/recipes/demo.toml",
      "--dataset",
      "demo",
      "--held-out",
      "S1",
    ],
  )?;
  assert_eq!(file.status.code(), Some(1));
  assert!(text(&file.stderr).contains("--scratch"), "{}", text(&file.stderr));

  let named = the(
    &made,
    &[
      "train",
      "run",
      "demo",
      "--scratch",
      "--dataset",
      "demo",
      "--held-out",
      "S1",
    ],
  )?;
  assert_eq!(named.status.code(), Some(1));
  assert!(text(&named.stderr).contains("not scratch"), "{}", text(&named.stderr));

  let keyed = the(
    &made,
    &[
      "train",
      "run",
      "demo",
      "--dataset",
      "demo",
      "--held-out",
      "S1",
      "--set",
      "loss.band=2",
    ],
  )?;
  assert_eq!(keyed.status.code(), Some(1), "a catalogue run changes only exec");
  assert!(text(&keyed.stderr).contains("exec"), "{}", text(&keyed.stderr));

  assert!(
    !Store::open(&made.store)?
      .pins()?
      .iter()
      .any(|(name, _)| name.starts_with("run.")),
    "nothing ran"
  );

  Ok(())
}

#[test]
fn a_scratch_run_prints_one_json_document_and_a_second_call_is_a_hit() -> TestResult {
  let (_dir, made) = demo()?;
  let args = [
    "train",
    "run",
    "--recipe",
    "experiments/recipes/demo.toml",
    "--scratch",
    "--dataset",
    "demo",
    "--held-out",
    "S2",
    "--no-eval",
  ];

  let first = json(&made, &args)?;
  assert_eq!(first["outcome"], "finished", "{first}");
  assert!(
    first["name"].as_str().is_some_and(|name| name.starts_with("scratch/")),
    "{first}"
  );

  let second = json(&made, &args)?;
  assert_eq!(second["outcome"], "hit", "{second}");
  assert_eq!(second["run"], first["run"]);

  let runs = json(&made, &["runs", "ls", "--scratch"])?;
  assert_eq!(runs[0]["scratch"], true, "its card says scratch: {runs}");

  Ok(())
}

#[test]
fn sigint_exits_130_after_keeping_the_state_and_the_same_command_continues_and_finishes() -> TestResult {
  let (dir, made) = demo()?;
  let log = dir.path().join("first.jsonl");

  let mut child = spawn(&made, &log, &LONG)?;
  wait_for(&mut child, STARTED, || Ok(!logged(&log, STARTED).is_empty()))?;
  wait_for(&mut child, "its first seal", || sealed(&made))?;
  signal(&child, "-INT")?;

  let (code, stderr) = finish(&mut child)?;

  assert_eq!(code, Some(130), "{stderr}");
  assert!(
    stderr.contains("interrupted: state at update") && stderr.contains("kept; run the same command to continue"),
    "{stderr}"
  );

  let again = the(&made, &LONG)?;
  let stderr = text(&again.stderr);

  assert!(again.status.success(), "{stderr}");
  assert!(stderr.contains("segment(s) of this run in the store"), "{stderr}");
  assert!(listed(&made, "finished")?.is_some(), "the run finished");

  Ok(())
}

#[test]
fn the_run_line_names_a_run_that_opens_by_that_id_the_moment_it_is_printed() -> TestResult {
  let (dir, made) = demo()?;
  let log = dir.path().join("named.jsonl");

  let mut child = spawn(&made, &log, &LONG)?;
  let mut stderr = BufReader::new(child.stderr.take().ok_or("the child has no stderr")?);
  let mut line = String::new();

  while !line.starts_with("run ") {
    line.clear();

    if stderr.read_line(&mut line)? == 0 {
      child.kill()?;
      return Err("the binary closed stderr before it named the run".into());
    }
  }

  // Held still the moment the line is read, the child cannot open the run after it named it: the open sees the store
  // as the line left it, with no retry.
  signal(&child, "-STOP")?;
  let id = line
    .split_whitespace()
    .nth(1)
    .ok_or("the line names no run")?
    .to_owned();
  let opened = the::runs::open(&Store::open(&made.store)?, &id).map(|_| ());
  signal(&child, "-CONT")?;
  signal(&child, "-INT")?;

  let (code, _) = finish(&mut child)?;
  let mut rest = String::new();
  stderr.read_to_string(&mut rest)?;

  assert!(opened.is_ok(), "`{}` did not open: {opened:?}", line.trim_end());
  assert_eq!(code, Some(130), "{rest}");

  Ok(())
}

#[test]
fn sigint_before_the_first_seal_exits_130_and_the_same_command_still_finishes() -> TestResult {
  let (dir, made) = demo()?;
  let log = dir.path().join("early.jsonl");

  let mut child = spawn(&made, &log, &LONG)?;
  wait_for(&mut child, STARTED, || Ok(!logged(&log, STARTED).is_empty()))?;
  signal(&child, "-INT")?;

  let (code, stderr) = finish(&mut child)?;

  assert_eq!(code, Some(130), "{stderr}");

  // The signal may land while the run prepares or after its first update: either way the line says what was kept.
  if sealed(&made)? {
    assert!(stderr.contains("interrupted: state at update"), "{stderr}");
  } else {
    assert!(
      stderr.contains("interrupted before the first update: nothing was kept; run the same command to start it"),
      "{stderr}"
    );
    assert!(!stderr.contains("kept; run the same command to continue"), "{stderr}");
  }

  let again = the(&made, &LONG)?;

  assert!(again.status.success(), "{}", text(&again.stderr));
  assert!(listed(&made, "finished")?.is_some(), "the run finished");

  Ok(())
}

#[test]
fn kill_9_between_two_seals_then_the_same_command_continues_from_the_last_state_and_is_never_superseded() -> TestResult
{
  let (dir, made) = demo()?;
  let log = dir.path().join("killed.jsonl");

  let mut child = spawn(&made, &log, &LONG)?;
  wait_for(&mut child, "its first seal", || sealed(&made))?;
  signal(&child, "-KILL")?;

  let (code, _) = finish(&mut child)?;
  assert_eq!(code, None, "a signal ended it");

  let resumed = dir.path().join("resumed.jsonl");
  let again = command(&made, &LONG).arg("--log-json").arg(&resumed).output()?;
  let stderr = text(&again.stderr);

  assert!(again.status.success(), "{stderr}");
  assert!(stderr.contains("segment(s) of this run in the store"), "{stderr}");
  assert!(!stderr.contains("superseded"), "{stderr}");

  let started = logged(&resumed, STARTED);
  let restored = started.first().map_or_default(|event| event["restored"].to_string());

  assert!(restored.contains("Some"), "the attempt restored a state: {started:?}");
  assert!(listed(&made, "finished")?.is_some(), "the run finished");

  Ok(())
}

#[test]
fn runs_rm_on_a_stopped_scratch_run_then_the_same_command_finds_its_segments_and_finishes() -> TestResult {
  let (dir, made) = demo()?;
  let log = dir.path().join("stopped.jsonl");

  let mut child = spawn(&made, &log, &LONG)?;
  wait_for(&mut child, STARTED, || Ok(!logged(&log, STARTED).is_empty()))?;
  wait_for(&mut child, "its first seal", || sealed(&made))?;
  signal(&child, "-INT")?;

  let (code, stderr) = finish(&mut child)?;
  assert_eq!(code, Some(130), "{stderr}");

  let run = listed(&made, "stopped")?.ok_or("the run is listed stopped")?;
  let removed = json(&made, &["runs", "rm", &run, "--apply"])?;

  assert_eq!(removed["applied"], true);
  assert!(
    removed["pins"].as_array().is_some_and(|pins| !pins.is_empty()),
    "{removed}"
  );
  assert!(listed(&made, "stopped")?.is_none(), "the run is forgotten");

  let again = the(&made, &LONG)?;
  let stderr = text(&again.stderr);

  assert_eq!(again.status.code(), Some(0), "{stderr}");
  assert!(stderr.contains("segment(s) of this run in the store"), "{stderr}");
  assert_eq!(listed(&made, "finished")?, Some(run));

  Ok(())
}

// The library's own tests cover a run started with the evaluation, and `--no-eval` given to the resume itself; what
// is new here is the command line's part: `--no-eval` at the start reaches the run's states and the resume reads it.
#[test]
fn train_resume_of_a_run_started_with_no_eval_does_not_evaluate_it() -> TestResult {
  let (dir, made) = demo()?;
  let log = dir.path().join("started.jsonl");

  assert!(LONG.contains(&"--no-eval"), "the run starts with `--no-eval`");

  let mut child = spawn(&made, &log, &LONG)?;
  wait_for(&mut child, STARTED, || Ok(!logged(&log, STARTED).is_empty()))?;
  wait_for(&mut child, "its first seal", || sealed(&made))?;
  signal(&child, "-INT")?;

  let (code, stderr) = finish(&mut child)?;
  assert_eq!(code, Some(130), "{stderr}");

  let run = listed(&made, "stopped")?.ok_or("the run is listed stopped")?;
  let resumed = json(&made, &["train", "resume", &run])?;

  assert_eq!(resumed["outcome"], "finished", "{resumed}");
  assert!(resumed["report"].is_null(), "no held-out report: {resumed}");

  Ok(())
}

#[test]
fn pause_then_resume_a_live_run_and_a_stop_exits_the_trainer_with_3() -> TestResult {
  let (dir, made) = demo()?;
  let log = dir.path().join("steered.jsonl");

  // Long enough that it is still training when the three requests have been answered.
  let mut steered = LONG.to_vec();
  steered[10] = "budget.epochs=2000";

  let mut child = spawn(&made, &log, &steered)?;
  let mut run = None;

  wait_for(&mut child, "a running run in the listing", || {
    run = listed(&made, "running")?;
    Ok(run.is_some())
  })?;

  let run = run.ok_or("a running run")?;

  let paused = json(&made, &["runs", "pause", &run])?;
  assert_eq!(paused["state"], "paused", "{paused}");

  let resumed = json(&made, &["runs", "resume", &run])?;
  assert_eq!(resumed["state"], "running", "{resumed}");

  let stopped = json(&made, &["runs", "stop", &run])?;
  let (code, stderr) = finish(&mut child)?;

  assert_eq!(code, Some(3), "{stopped}: {stderr}");
  assert!(stderr.contains("stopped by a request"), "{stderr}");

  let refused = the(&made, &["runs", "pause", &run])?;
  assert_eq!(refused.status.code(), Some(1), "no trainer holds it now");

  Ok(())
}

#[test]
fn a_worker_on_a_second_store_that_shares_a_tier_trains_the_plan_the_first_published() -> TestResult {
  let (dir, made) = demo()?;
  let tier = dir.path().join("tier");
  std::fs::create_dir(&tier)?;

  let tier_arg = tier.to_str().ok_or("utf-8")?;
  let planned = json(
    &made,
    &[
      "--remote",
      tier_arg,
      "train",
      "plan",
      "demo",
      "--dataset",
      "demo",
      "--arms",
      "base",
      "--seeds",
      "1",
      "--folds",
      "S1",
      "--push-inputs",
    ],
  )?;

  assert_eq!(planned["pushed"], true, "{planned}");

  let plan = planned["key"].as_str().ok_or("the plan's key")?;
  let run: Key = planned["runs"][0]["key"].as_str().ok_or("the run's key")?.parse()?;

  let second = dir.path().join("second");
  let worked = json(
    &made,
    &[
      "--store",
      second.to_str().ok_or("utf-8")?,
      "--remote",
      tier_arg,
      "train",
      "worker",
      "--plan",
      plan,
    ],
  )?;

  assert_eq!(
    worked["outcome"]["finished"].as_array().map(Vec::len),
    Some(1),
    "{worked}"
  );
  assert!(
    Store::open(&second)?.contains(&run),
    "the second store holds the record"
  );

  let first = Store::open(&made.store)?.with_remote(DirTier::open(&tier)?);
  assert!(
    first.manifest(&run)?.is_some(),
    "the planner finds it finished on the tier"
  );

  Ok(())
}

#[test]
fn a_matrix_launched_twice_trains_once_and_the_second_launch_is_all_hits() -> TestResult {
  let (_dir, made) = demo()?;
  let planned = json(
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

  let folds: Vec<&str> = planned["runs"]
    .as_array()
    .ok_or("the runs")?
    .iter()
    .filter_map(|run| run["held_out"].as_str())
    .take(2)
    .collect();
  let folds = folds.join(",");
  let args = [
    "train",
    "matrix",
    "demo",
    "--dataset",
    "demo",
    "--arms",
    "base",
    "--folds",
    &folds,
    "--seeds",
    "1",
  ];

  let first = json(&made, &args)?;
  assert_eq!(first["hits"].as_array().map(Vec::len), Some(0), "{first}");
  assert_eq!(first["workers"][0]["code"], 0, "{first}");
  assert!(
    first["runs"]
      .as_array()
      .is_some_and(|runs| runs.len() == 2 && runs.iter().all(|run| run["state"] == "finished")),
    "{first}"
  );

  let second = json(&made, &args)?;
  assert_eq!(second["hits"].as_array().map(Vec::len), Some(2), "{second}");
  assert_eq!(second["workers"].as_array().map(Vec::len), Some(0), "no worker started");

  // The workers do not evaluate, so the plan has no report yet: a summary needs a gallery named.
  let plan = second["plan"].as_str().ok_or("the plan's key")?;
  let unnamed = the(&made, &["runs", "summary", "--plan", plan])?;
  assert_eq!(unnamed.status.code(), Some(1));
  assert!(text(&unnamed.stderr).contains("--label"), "{}", text(&unnamed.stderr));

  let summary = json(&made, &["runs", "summary", "--plan", plan, "--label", "text"])?;
  assert_eq!(
    summary["groups"].as_array().map(Vec::len),
    Some(1),
    "one arm, one seed: {summary}"
  );

  Ok(())
}

#[test]
fn a_matrix_given_store_and_remote_folders_trains_in_that_store() -> TestResult {
  let (dir, made) = demo()?;
  let tier = dir.path().join("tier");
  std::fs::create_dir(&tier)?;

  // A copy of the demo store, so the dataset is built there and only the place the runs land in tells the stores apart.
  let elsewhere = dir.path().join("elsewhere");
  let copied = Command::new("cp").arg("-R").arg(&made.store).arg(&elsewhere).status()?;
  assert!(copied.success(), "cp -R");

  let matrix = [
    "--store",
    elsewhere.to_str().ok_or("utf-8")?,
    "--remote",
    tier.to_str().ok_or("utf-8")?,
    "train",
    "matrix",
    "demo",
    "--dataset",
    "demo",
    "--arms",
    "base",
    "--folds",
    "S1",
    "--seeds",
    "1",
  ];

  let printed = json(&made, &matrix)?;

  assert_eq!(printed["workers"][0]["code"], 0, "{printed}");
  assert!(
    printed["runs"]
      .as_array()
      .is_some_and(|runs| runs.len() == 1 && runs[0]["state"] == "finished"),
    "{printed}"
  );

  let run: Key = printed["runs"][0]["key"].as_str().ok_or("the run's key")?.parse()?;

  assert!(
    Store::open(&elsewhere)?.contains(&run),
    "the run trained in the named store"
  );
  assert!(
    !Store::open(&made.store)?.contains(&run),
    "the workspace's own store was not used"
  );

  // A store that holds nothing reads the record through the named tier alone: the workers pushed to that folder.
  let empty = Store::open(dir.path().join("empty"))?.with_remote(DirTier::open(&tier)?);
  assert!(empty.get(&run)?.is_some(), "the run's record is on the named tier");
  assert!(
    Store::open(&made.store)?
      .pins()?
      .iter()
      .all(|(name, _)| !name.starts_with("run.")),
    "no run of the workspace's own store"
  );

  Ok(())
}

#[test]
fn a_matrix_refuses_a_recipe_file() -> TestResult {
  let (_dir, made) = demo()?;
  let output = the(
    &made,
    &[
      "train",
      "matrix",
      "--recipe",
      "experiments/recipes/demo.toml",
      "--dataset",
      "demo",
    ],
  )?;

  assert_eq!(output.status.code(), Some(1));
  assert!(
    text(&output.stderr).contains("catalogue experiments only"),
    "{}",
    text(&output.stderr)
  );
  assert!(
    !Store::open(&made.store)?
      .pins()?
      .iter()
      .any(|(name, _)| name.starts_with("plan.")),
    "nothing was planned"
  );

  Ok(())
}
