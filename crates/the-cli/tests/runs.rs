//! The `the runs` tree on a synthetic store (`the_runs::testing`): every action that only reads or forgets runs, each
//! with `--json` and a failure path. Pause, resume and stop need a live trainer; `tests/train.rs` sends them to one.

mod common;

use std::path::Path;

use common::{TestResult, demo, json_in, run_in, text, the};
use serde_json::Value;
use the::runs::testing::{self, Ending, Synthetic};
use the::store::{Key, Store};

/// Runs `the --json <args>` on the store at `root` and reads its one document, failing with its stderr otherwise.
fn json(root: &Path, args: &[&str]) -> Result<Value, Box<dyn std::error::Error>> {
  let output = the(root, &[&["--json"], args].concat())?;
  assert!(output.status.success(), "{args:?}: {}", text(&output.stderr));

  Ok(serde_json::from_slice(&output.stdout)?)
}

/// A store holding a finished run, a stopped scratch run and a failed run; their keys in that order.
fn three_runs(root: &Path) -> Result<[Key; 3], Box<dyn std::error::Error>> {
  let store = Store::open(root)?;

  let finished = testing::run(&store, &Synthetic::default())?;
  let stopped = testing::run(
    &store,
    &Synthetic {
      held_out: "S02".to_owned(),
      scratch: true,
      ending: Ending::Stopped,
      ..Synthetic::default()
    },
  )?;
  let failed = testing::run(
    &store,
    &Synthetic {
      held_out: "S03".to_owned(),
      ending: Ending::Failed,
      ..Synthetic::default()
    },
  )?;

  Ok([finished, stopped, failed])
}

/// The listed runs' values of `field`, in listing order.
fn column<'a>(runs: &'a Value, field: &str) -> Vec<&'a Value> {
  runs
    .as_array()
    .map_or_default(|runs| runs.iter().map(|run| &run[field]).collect())
}

#[test]
fn ls_lists_every_run_with_its_attempt_and_filters_by_state_and_scratch() -> TestResult {
  let dir = tempfile::tempdir()?;
  let [finished, stopped, failed] = three_runs(dir.path())?;

  let all = json(dir.path(), &["runs", "ls"])?;
  let mut keys: Vec<String> = column(&all, "key")
    .iter()
    .filter_map(|key| key.as_str().map(str::to_owned))
    .collect();
  keys.sort();

  let mut expected = vec![finished.to_hex(), stopped.to_hex(), failed.to_hex()];
  expected.sort();

  assert_eq!(keys, expected);
  assert!(
    column(&all, "attempt").iter().all(|attempt| attempt.as_u64().is_some()),
    "{all}"
  );

  let only = json(dir.path(), &["runs", "ls", "--state", "stopped"])?;
  assert_eq!(column(&only, "key"), [&Value::from(stopped.to_hex())]);
  assert!(
    only[0]["attempt"].as_u64().is_some_and(|attempt| attempt >= 1),
    "{only}"
  );

  let scratch = json(dir.path(), &["runs", "ls", "--scratch"])?;
  assert_eq!(column(&scratch, "key"), [&Value::from(stopped.to_hex())]);

  // The table gives the attempt a column of its own; a finished run has none to show.
  let table = text(&the(dir.path(), &["runs", "ls"])?.stdout);
  let header = table.lines().next().ok_or("a header")?;
  assert!(header.contains("attempt"), "{table}");

  let finished_row = table
    .lines()
    .find(|line| line.contains(&the::runs::pins::id(&finished).to_string()))
    .ok_or("the finished run's row")?;
  assert!(
    finished_row.starts_with("finished") && finished_row.contains(" - "),
    "{finished_row}"
  );

  Ok(())
}

#[test]
fn ls_and_show_refuse_a_plan_or_a_run_the_store_does_not_know() -> TestResult {
  let dir = tempfile::tempdir()?;
  three_runs(dir.path())?;

  for args in [["runs", "ls", "--plan", "nope"], ["runs", "show", "nope", "--json"]] {
    let output = the(dir.path(), &args)?;

    assert_eq!(output.status.code(), Some(1), "{args:?}");
    assert!(
      output.stdout.is_empty(),
      "{args:?}: no document that reads as an empty answer"
    );
    assert!(text(&output.stderr).contains("nope"), "{}", text(&output.stderr));
  }

  Ok(())
}

#[test]
fn a_plan_is_listed_in_plan_order_by_its_pin_name_and_verified_run_by_run() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let specs: Vec<Synthetic> = ["S01", "S02"]
    .into_iter()
    .map(|held_out| Synthetic {
      held_out: held_out.to_owned(),
      ..Synthetic::default()
    })
    .collect();
  let plan = testing::plan(&store, &specs)?;
  let keys: Vec<Value> = specs
    .iter()
    .map(|spec| testing::key(spec).map(|key| Value::from(key.to_hex())))
    .collect::<Result<_, _>>()?;

  let listed = json(dir.path(), &["runs", "ls", "--plan", "demo.demo.loso"])?;
  assert_eq!(column(&listed, "key"), keys.iter().collect::<Vec<_>>());

  let by_key = json(dir.path(), &["runs", "ls", "--plan", &plan.to_hex()[..12]])?;
  assert_eq!(by_key, listed, "a prefix of the plan's key names it too");

  let verified = json(dir.path(), &["runs", "verify", "--plan", "demo.demo.loso"])?;
  assert_eq!(verified.as_array().map(Vec::len), Some(2));
  assert!(
    column(&verified, "clean")
      .iter()
      .all(|clean| **clean == Value::Bool(true)),
    "{verified}"
  );

  Ok(())
}

#[test]
fn verifying_a_plan_none_of_whose_runs_has_started_is_an_error_not_a_clean_pass() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let plan = testing::plan(&store, &[Synthetic::default()])?;

  // The same plan, but naming a run that was never written: every run of it is still pending.
  let mut file = the::runs::plan::read(&store, &plan)?;
  let never = Synthetic {
    held_out: "S09".to_owned(),
    ..Synthetic::default()
  };

  for planned in &mut file.runs {
    planned.key = testing::key(&never)?;
  }

  the::runs::plan::publish(&store, &file)?;

  let output = the(dir.path(), &["runs", "verify", "--plan", "demo.demo.loso"])?;

  assert_eq!(output.status.code(), Some(1));
  assert!(
    text(&output.stderr).contains("nothing to verify"),
    "{}",
    text(&output.stderr)
  );
  assert_eq!(text(&output.stdout), "");

  Ok(())
}

#[test]
fn a_state_or_a_kind_that_does_not_exist_is_refused_with_the_valid_names() -> TestResult {
  let dir = tempfile::tempdir()?;
  let [finished, ..] = three_runs(dir.path())?;
  let id = finished.to_hex();

  for (args, valid) in [
    (vec!["runs", "ls", "--state", "runing"], "running"),
    (vec!["runs", "events", &id, "--kinds", "scores"], "scalars"),
    (vec!["runs", "events", &id, "--kinds", "score,nope"], "score"),
  ] {
    let output = the(dir.path(), &args)?;

    assert_eq!(output.status.code(), Some(2), "{args:?}");
    assert!(output.stdout.is_empty(), "{args:?}");
    assert!(
      text(&output.stderr).contains(valid),
      "{args:?}: {}",
      text(&output.stderr)
    );
  }

  Ok(())
}

#[test]
fn a_run_that_cannot_resume_is_refused_with_detach_as_without_it() -> TestResult {
  let dir = tempfile::tempdir()?;
  let [finished, ..] = three_runs(dir.path())?;

  for flags in [&["train", "resume"][..], &["train", "resume", "--detach"][..]] {
    let mut args = flags.to_vec();
    let id = finished.to_hex();
    args.insert(2, &id);

    let output = the(dir.path(), &args)?;

    assert_eq!(output.status.code(), Some(1), "{args:?}");
    assert!(output.stdout.is_empty(), "{args:?}: nothing says it started");
    assert!(
      text(&output.stderr).contains("finished"),
      "{args:?}: {}",
      text(&output.stderr)
    );
  }

  Ok(())
}

#[test]
fn a_summary_names_after_its_table_every_cell_it_could_not_score_with_the_reason() -> TestResult {
  let (_dir, made) = demo()?;
  let plan = json_in(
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
  let key = plan["key"].as_str().ok_or("the plan's key")?;
  let folds: Vec<&str> = plan["runs"]
    .as_array()
    .ok_or("the runs")?
    .iter()
    .filter_map(|run| run["held_out"].as_str())
    .collect();

  assert!(folds.len() > 1, "a plan of several folds, none of them trained: {plan}");

  // Nothing is trained, so no cell has a report: the table is empty and every cell is named after it.
  let args = ["runs", "summary", "--plan", key, "--label", "cross_reader"];
  let printed = text(&run_in(&made, &args)?.stdout);
  let table = printed.find("0 fold(s) scored").ok_or_else(|| printed.clone())?;
  let listed = printed.find("not scored:").ok_or_else(|| printed.clone())?;

  assert!(table < listed, "the cells follow the table: {printed}");

  for held_out in &folds {
    let line = printed
      .lines()
      .find(|line| line.starts_with("  arm ") && line.contains(&format!("held out {held_out}:")))
      .ok_or_else(|| printed.clone())?;

    assert!(line.contains("not finished"), "each cell says why: {line}");
  }

  let document = json_in(&made, &args)?;
  let unscored = document["unscored"].as_array().ok_or("the list")?;

  assert_eq!(unscored.len(), folds.len(), "{document}");
  assert_eq!(unscored[0]["arm"], "base");
  assert_eq!(unscored[0]["held_out"], folds[0]);
  assert!(
    unscored[0]["reason"]
      .as_str()
      .is_some_and(|reason| reason.contains("not finished"))
  );
  assert_eq!(
    document["groups"][0]["missing"][0]["why"]["kind"], "no_report",
    "the library's own part of the document stays, typed: {document}"
  );

  Ok(())
}

#[test]
fn show_events_verify_diff_and_export_read_a_finished_run() -> TestResult {
  let dir = tempfile::tempdir()?;
  let [finished, stopped, _] = three_runs(dir.path())?;
  let id = the::runs::pins::id(&finished).to_string();

  let shown = json(dir.path(), &["runs", "show", &id])?;
  assert_eq!(shown["summary"]["key"], finished.to_hex());
  assert_eq!(shown["summary"]["state"], "finished");
  assert!(
    shown["links"].as_array().is_some_and(|links| !links.is_empty()),
    "{shown}"
  );

  let events = json(dir.path(), &["runs", "events", &id])?;
  let lines = events.as_array().ok_or("the events")?;
  assert!(!lines.is_empty(), "a finished run has events");
  assert!(
    lines
      .windows(2)
      .all(|pair| pair[0]["line"]["seq"].as_u64() < pair[1]["line"]["seq"].as_u64())
  );

  let scores = json(dir.path(), &["runs", "events", &id, "--kinds", "score"])?;
  let scores = scores.as_array().ok_or("the score events")?;
  assert!(!scores.is_empty() && scores.len() < lines.len());
  assert!(scores.iter().all(|line| line["line"]["k"] == "score"), "{scores:?}");

  let verified = json(dir.path(), &["runs", "verify", &id])?;
  assert_eq!(verified[0]["clean"], true, "{verified}");
  assert_eq!(verified[0]["record"], finished.to_hex());

  let differences = json(dir.path(), &["runs", "diff", &id, &stopped.to_hex()])?;
  let paths: Vec<&str> = differences
    .as_array()
    .ok_or("the differences")?
    .iter()
    .filter_map(|difference| difference["path"].as_str())
    .collect();
  assert!(paths.contains(&"/scratch"), "{paths:?}");

  let same = json(dir.path(), &["runs", "diff", &id, &id])?;
  assert_eq!(same, Value::Array(Vec::new()), "a run does not differ from itself");

  let out = dir.path().join("run.csv");
  let exported = json(
    dir.path(),
    &[
      "runs",
      "export",
      &id,
      "--format",
      "csv",
      "--out",
      out.to_str().ok_or("utf-8")?,
    ],
  )?;
  assert_eq!(exported["format"], "csv");
  assert!(std::fs::metadata(&out)?.len() > 0, "the file is written");

  let wrong = the(dir.path(), &["runs", "export", &id, "--format", "xlsx", "--out", "x"])?;
  assert_eq!(wrong.status.code(), Some(2), "an unknown format is a usage error");

  Ok(())
}

#[test]
fn a_request_to_a_run_no_trainer_holds_fails_and_changes_nothing() -> TestResult {
  let dir = tempfile::tempdir()?;
  let [_, stopped, _] = three_runs(dir.path())?;
  let before = json(dir.path(), &["runs", "ls", "--state", "stopped"])?;

  for request in ["pause", "resume", "stop", "seal"] {
    let output = the(dir.path(), &["runs", request, &stopped.to_hex(), "--wait", "1"])?;

    assert_eq!(output.status.code(), Some(1), "{request}");
    assert!(output.stdout.is_empty(), "{request}");
  }

  assert_eq!(json(dir.path(), &["runs", "ls", "--state", "stopped"])?, before);

  Ok(())
}

#[test]
fn pin_unpin_and_rm_keep_and_forget_a_run_and_rm_reports_before_it_applies() -> TestResult {
  let dir = tempfile::tempdir()?;
  let [finished, stopped, _] = three_runs(dir.path())?;
  let store = Store::open(dir.path())?;

  let pinned = json(dir.path(), &["runs", "pin", &finished.to_hex(), "--as", "best"])?;
  assert_eq!(pinned["pin"], "keep.best");
  assert_eq!(store.pinned("keep.best")?, Some(finished));

  let unpinned = json(dir.path(), &["runs", "unpin", "best"])?;
  assert_eq!(unpinned["cleared"], true);
  assert_eq!(store.pinned("keep.best")?, None);
  assert_eq!(json(dir.path(), &["runs", "unpin", "best"])?["cleared"], false);

  let pins_before = the::runs::pins::of_run(&store, &stopped)?;
  assert!(!pins_before.is_empty(), "a stopped run holds pins");

  let reported = json(dir.path(), &["runs", "rm", &stopped.to_hex()])?;
  assert_eq!(reported["applied"], false);
  assert_eq!(reported["pins"].as_array().map(Vec::len), Some(pins_before.len()));
  assert_eq!(
    the::runs::pins::of_run(&store, &stopped)?,
    pins_before,
    "a report changes nothing"
  );

  let applied = json(dir.path(), &["runs", "rm", &stopped.to_hex(), "--apply"])?;
  assert_eq!(applied["applied"], true);
  assert!(
    the::runs::pins::of_run(&store, &stopped)?.is_empty(),
    "the pins are cleared"
  );
  assert!(
    !the::runs::live::folder(&store, &stopped)?.exists(),
    "the live folder is removed"
  );

  let missing = the(dir.path(), &["runs", "rm", "--plan", "nope"])?;
  assert_eq!(missing.status.code(), Some(1));

  Ok(())
}

#[test]
fn prune_names_scratch_runs_reports_without_apply_and_forgets_them_with_it() -> TestResult {
  let dir = tempfile::tempdir()?;
  let [finished, stopped, _] = three_runs(dir.path())?;
  let store = Store::open(dir.path())?;

  let reported = json(dir.path(), &["runs", "prune", "--scratch", "--local"])?;
  assert_eq!(reported["applied"], false);
  assert_eq!(column(&reported["runs"], "run"), [&Value::from(stopped.to_hex())]);
  assert!(reported["collectable"].is_null(), "nothing was applied");
  assert!(
    !the::runs::pins::of_run(&store, &stopped)?.is_empty(),
    "a report changes no pin"
  );

  let applied = json(dir.path(), &["runs", "prune", "--scratch", "--apply"])?;
  assert_eq!(applied["applied"], true);
  assert!(
    applied["collectable"].is_object(),
    "what a collection would free: {applied}"
  );
  assert!(
    the::runs::pins::of_run(&store, &stopped)?.is_empty(),
    "a pruned run holds no pin"
  );
  assert!(
    !the::runs::pins::of_run(&store, &finished)?.is_empty(),
    "a catalogue run is kept"
  );

  let wrong = the(dir.path(), &["runs", "prune", "--older-than", "7w"])?;
  assert_eq!(
    wrong.status.code(),
    Some(2),
    "an age with no known unit is a usage error"
  );

  Ok(())
}
