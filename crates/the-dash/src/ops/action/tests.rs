use std::path::Path;

use the_store::Store;

use super::{Action, Body, Context, Kind, Planned};
use crate::ops::Name;
use crate::ops::host::{Catalogue, Dataset, Experiment};

/// `text` as a name.
fn name(text: &str) -> Name {
  text.parse().unwrap()
}

/// `texts` as names.
fn names(texts: &[&str]) -> Vec<Name> {
  texts.iter().copied().map(name).collect()
}

/// The demo workspace's catalogue: one experiment on one built dataset of two subjects, and a dataset not built.
fn catalogue() -> Catalogue {
  Catalogue {
    experiments: vec![Experiment {
      name: name("demo"),
      arms: names(&["base", "band2"]),
      datasets: names(&["demo"]),
      protocols: names(&["loso"]),
      seeds: vec![1, 2],
    }],
    datasets: vec![
      Dataset {
        id: name("demo"),
        built: true,
        subjects: names(&["S1", "S2"]),
      },
      Dataset {
        id: name("other"),
        built: false,
        subjects: Vec::new(),
      },
    ],
  }
}

/// `json`'s action, planned against `catalogue` and the fixture registry, with the backends `flex` and `metal`.
fn plan(store: &Store, catalogue: Option<&Catalogue>, remote: Option<&Path>, json: &str) -> Result<Planned, String> {
  let registry = the_hub::testing::registry();
  let backends = ["flex".to_owned(), "metal".to_owned()];
  let body: Body = serde_json::from_str(&format!(r#"{{"action": {json}}}"#)).map_err(|error| error.to_string())?;

  body.action.plan(&Context {
    store,
    catalogue,
    registry: Some(&registry),
    backends: &backends,
    remote,
  })
}

#[test]
fn every_kind_turns_into_its_command_with_no_value_read_as_a_flag() -> Result<(), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let tier = tempfile::tempdir()?;
  let tier_path = tier.path().display().to_string();
  let catalogue = catalogue();

  let cases = [
    (
      r#"{"kind": "train_run", "experiment": "demo", "dataset": "demo", "held_out": "S2", "seed": 1,
          "device": "metal:0", "feed": "resident", "checkpoint_secs": 60, "set": ["exec.slots=2"], "no_eval": true}"#
        .to_owned(),
      vec![
        "train",
        "run",
        "demo",
        "--dataset",
        "demo",
        "--held-out",
        "S2",
        "--seed",
        "1",
        "--device",
        "metal:0",
        "--feed",
        "resident",
        "--checkpoint-secs",
        "60",
        "--set=exec.slots=2",
        "--no-eval",
      ],
    ),
    (
      r#"{"kind": "train_matrix", "experiment": "demo", "dataset": "demo", "devices": ["flex", "flex"]}"#.to_owned(),
      vec!["train", "matrix", "demo", "--dataset", "demo", "--devices=flex,flex"],
    ),
    (
      r#"{"kind": "train_matrix", "experiment": "demo", "dataset": "demo", "arms": ["band2"], "folds": ["S1", "S2"],
          "seeds": [2]}"#
        .to_owned(),
      "train matrix demo --dataset demo --arms=band2 --folds=S1,S2 --seeds=2"
        .split(' ')
        .collect(),
    ),
    (
      r#"{"kind": "runs_verify", "plan": "plan.demo.demo.loso"}"#.to_owned(),
      vec!["runs", "verify", "--plan", "plan.demo.demo.loso"],
    ),
    (
      r#"{"kind": "runs_summary", "plan": "plan.demo.demo.loso"}"#.to_owned(),
      vec!["runs", "summary", "--plan", "plan.demo.demo.loso"],
    ),
    (
      r#"{"kind": "verdict_floors", "dataset": "demo"}"#.to_owned(),
      vec!["verdict", "floors", "--dataset", "demo"],
    ),
    (
      r#"{"kind": "verdict_floors", "dataset": "demo", "fold": 1}"#.to_owned(),
      vec!["verdict", "floors", "--dataset", "demo", "--fold", "1"],
    ),
    (
      r#"{"kind": "devices_warm", "experiment": "demo", "dataset": "demo"}"#.to_owned(),
      vec!["devices", "warm", "demo", "--dataset", "demo"],
    ),
    (
      format!(r#"{{"kind": "store_push", "remote": "{tier_path}"}}"#),
      vec!["--remote", &tier_path, "store", "push"],
    ),
    (r#"{"kind": "store_status"}"#.to_owned(), vec!["store", "status"]),
    (
      r#"{"kind": "models_fetch", "models": ["tiny-encoder", "candidate-encoder"]}"#.to_owned(),
      vec!["models", "fetch", "tiny-encoder", "candidate-encoder"],
    ),
    (
      r#"{"kind": "models_verify", "model": "tiny-encoder"}"#.to_owned(),
      vec!["models", "verify", "tiny-encoder"],
    ),
    (
      r#"{"kind": "models_pin", "model": "tiny-encoder"}"#.to_owned(),
      vec!["models", "pin", "tiny-encoder"],
    ),
    (
      r#"{"kind": "models_targets", "dataset": "demo", "model": "tiny-encoder"}"#.to_owned(),
      vec!["models", "targets", "--dataset", "demo", "--model", "tiny-encoder"],
    ),
    (
      r#"{"kind": "ingest_build", "dataset": "other", "fetch": true}"#.to_owned(),
      vec!["ingest", "build", "--dataset", "other", "--fetch"],
    ),
    (
      r#"{"kind": "ingest_verify", "dataset": "other"}"#.to_owned(),
      vec!["ingest", "verify", "--dataset", "other"],
    ),
  ];

  for (json, args) in cases {
    let planned = plan(&store, Some(&catalogue), None, &json)?;

    assert_eq!(planned.args, args, "{json}");
    assert_ne!(planned.label, "", "{json}");
  }

  Ok(())
}

#[test]
fn a_run_with_no_arm_or_seed_is_labelled_with_the_catalogue_s_first() -> Result<(), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let catalogue = catalogue();

  let train = plan(
    &store,
    Some(&catalogue),
    None,
    r#"{"kind": "train_run", "experiment": "demo", "dataset": "demo", "held_out": "S2"}"#,
  )?;

  assert_eq!(train.kind, Kind::TrainRun);
  assert_eq!(
    train.label, "Train demo/base on demo, held out S2, seed 1",
    "the catalogue's first arm and seed"
  );

  Ok(())
}

#[test]
fn names_the_workspace_does_not_know_and_values_that_read_as_flags_are_refused()
-> Result<(), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let catalogue = catalogue();

  for (json, says) in [
    (
      r#"{"kind": "train_run", "experiment": "other", "dataset": "demo", "held_out": "S2"}"#,
      "no experiment",
    ),
    (
      r#"{"kind": "train_run", "experiment": "demo", "dataset": "other", "held_out": "S2"}"#,
      "planned on demo",
    ),
    (
      r#"{"kind": "train_run", "experiment": "demo", "dataset": "demo", "held_out": "S9"}"#,
      "no subject `S9`",
    ),
    (
      r#"{"kind": "train_run", "experiment": "demo", "dataset": "demo", "held_out": "S2", "arm": "x"}"#,
      "no arm",
    ),
    (
      r#"{"kind": "train_run", "experiment": "demo", "dataset": "demo", "held_out": "--scratch"}"#,
      "leading `-`",
    ),
    (
      r#"{"kind": "train_run", "experiment": "demo", "dataset": "demo", "held_out": "S2", "device": "cuda:0"}"#,
      "not compiled",
    ),
    (
      r#"{"kind": "train_run", "experiment": "demo", "dataset": "demo", "held_out": "S2", "set": ["--x"]}"#,
      "PATH=VALUE",
    ),
    (
      r#"{"kind": "train_run", "experiment": "demo", "dataset": "demo", "held_out": "S2", "checkpoint_secs": 0}"#,
      "at least 1",
    ),
    (
      r#"{"kind": "train_matrix", "experiment": "demo", "dataset": "demo", "arms": ["x"]}"#,
      "no arm",
    ),
    (
      r#"{"kind": "train_matrix", "experiment": "demo", "dataset": "demo", "folds": ["S9"]}"#,
      "no subject `S9`",
    ),
    (
      r#"{"kind": "train_run", "experiment": "demo", "dataset": "demo", "held_out": "S2", "seed": 7}"#,
      "no seed 7",
    ),
    (
      r#"{"kind": "train_matrix", "experiment": "demo", "dataset": "demo", "seeds": [7]}"#,
      "no seed 7",
    ),
    (r#"{"kind": "ingest_build", "dataset": "nope"}"#, "no dataset"),
    (r#"{"kind": "models_verify", "model": "nope"}"#, "no model"),
    (r#"{"kind": "models_fetch", "models": []}"#, "from 1 to"),
    (r#"{"kind": "runs_verify"}"#, "one of the two"),
    (r#"{"kind": "runs_verify", "run": "nothing"}"#, "nothing"),
    (r#"{"kind": "store_push"}"#, "no remote tier is configured"),
    (r#"{"kind": "store_push", "remote": "relative/dir"}"#, "absolute path"),
    (
      r#"{"kind": "store_status", "remote": "/no/such/folder/here"}"#,
      "no existing folder",
    ),
    (
      r#"{"kind": "verdict_floors", "dataset": "demo", "fold": 2}"#,
      "no fold 2",
    ),
    (
      r#"{"kind": "train_run", "experiment": "demo", "dataset": "demo", "held_out": "S2", "bogus": 1}"#,
      "unknown field `bogus`",
    ),
    (
      r#"{"kind": "verdict_floors", "dataset": "demo", "loso": true}"#,
      "unknown field `loso`",
    ),
    (r#"{"kind": "store_push", "remote": "/"}"#, "holds it"),
  ] {
    let refused = plan(&store, Some(&catalogue), None, json).err().ok_or(json)?;

    assert!(refused.contains(says), "{json}: {refused}");
  }

  let unchecked = plan(
    &store,
    None,
    None,
    r#"{"kind": "train_run", "experiment": "other", "dataset": "any", "held_out": "S9"}"#,
  )?;

  assert_eq!(
    unchecked.args[2], "other",
    "with no catalogue, names are left to the command's own checks"
  );
  assert!(
    plan(&store, None, None, r#"{"kind": "store_push", "remote": "-x"}"#).is_err(),
    "a flag is refused all the same"
  );

  Ok(())
}

#[test]
fn a_status_with_no_tier_named_uses_the_configured_one() -> Result<(), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let tier = tempfile::tempdir()?;

  let planned = plan(&store, None, Some(tier.path()), r#"{"kind": "store_status"}"#)?;

  assert_eq!(
    planned.args[..2],
    ["--remote".to_owned(), tier.path().display().to_string()]
  );
  assert!(
    serde_json::from_str::<Action>(r#"{"kind": "delete_everything"}"#).is_err(),
    "no kind outside the closed set"
  );

  Ok(())
}

#[test]
fn a_push_goes_only_to_the_configured_tier_an_empty_folder_or_a_tier_made_before()
-> Result<(), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let push = |remote: &Path| {
    plan(
      &store,
      None,
      None,
      &format!(r#"{{"kind": "store_push", "remote": "{}"}}"#, remote.display()),
    )
  };

  let empty = tempfile::tempdir()?;
  let planned = push(empty.path())?;
  assert_eq!(
    planned.target.as_deref(),
    Some(empty.path()),
    "an empty folder is a new tier"
  );

  let earlier = tempfile::tempdir()?;
  the_store::DirTier::open(earlier.path())?;
  std::fs::write(earlier.path().join("objects").join("x"), b"x")?;
  assert!(push(earlier.path()).is_ok(), "a tier a push made before");

  // A folder with an `objects/` but no marker (a git folder's look) is not a tier.
  let lookalike = tempfile::tempdir()?;
  std::fs::create_dir(lookalike.path().join("objects"))?;
  let refused = push(lookalike.path())
    .err()
    .ok_or("a folder that only looks like a tier")?;
  assert!(refused.contains("holds other files"), "{refused}");

  let other = tempfile::tempdir()?;
  std::fs::write(other.path().join("notes.txt"), b"mine")?;
  let refused = push(other.path()).err().ok_or("a folder of other files")?;
  assert!(refused.contains("holds other files"), "{refused}");

  for inside in [root.path().to_path_buf(), root.path().join("inside")] {
    std::fs::create_dir_all(&inside)?;
    let refused = push(&inside).err().ok_or("the store")?;
    assert!(refused.contains("the store"), "{}: {refused}", inside.display());
  }

  let configured = tempfile::tempdir()?;
  std::fs::write(configured.path().join("anything"), b"x")?;
  let planned = plan(
    &store,
    None,
    Some(configured.path()),
    &format!(
      r#"{{"kind": "store_push", "remote": "{}"}}"#,
      configured.path().display()
    ),
  )?;
  assert_eq!(
    planned.target.as_deref(),
    Some(configured.path()),
    "the configured tier, whatever it holds"
  );

  Ok(())
}

#[test]
fn a_push_never_goes_into_a_git_folder_nor_the_workspace_outside_its_res() -> Result<(), Box<dyn std::error::Error>> {
  let workspace = tempfile::tempdir()?;
  let at = |path: &str| -> std::io::Result<std::path::PathBuf> {
    let folder = workspace.path().join(path);
    std::fs::create_dir_all(&folder)?;

    Ok(folder)
  };
  std::fs::write(at("experiments")?.join("catalog.toml"), b"")?;
  let store = Store::open(at("res/store")?)?;
  let push = |remote: &Path| {
    plan(
      &store,
      None,
      None,
      &format!(r#"{{"kind": "store_push", "remote": "{}"}}"#, remote.display()),
    )
  };

  for (folder, why) in [
    (".git", "inside a git folder"),
    (".git/empty", "inside a git folder"),
    ("res/clone/.git/tier", "inside a git folder"),
    ("crates", "outside its `res/`"),
    ("docs/empty", "outside its `res/`"),
  ] {
    let refused = push(&at(folder)?).err().ok_or(folder)?;
    assert!(refused.contains(why), "{folder}: {refused}");
  }

  let elsewhere = tempfile::tempdir()?;
  let git = elsewhere.path().join("repository").join(".git");
  std::fs::create_dir_all(git.join("objects"))?;
  assert!(
    push(&git)
      .err()
      .is_some_and(|refused| refused.contains("inside a git folder"))
  );

  assert!(push(&at("res/tier")?).is_ok(), "an empty folder under `res/`");

  Ok(())
}

#[test]
fn a_tier_made_before_markers_is_read_but_not_pushed_to_and_the_refusal_says_how_to_adopt_it()
-> Result<(), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let action = |kind: &str, remote: &Path| {
    plan(
      &store,
      None,
      None,
      &format!(r#"{{"kind": "{kind}", "remote": "{}"}}"#, remote.display()),
    )
  };

  let old = tempfile::tempdir()?;
  std::fs::create_dir(old.path().join("objects"))?;
  std::fs::create_dir(old.path().join("claims"))?;

  let refused = action("store_push", old.path())
    .err()
    .ok_or("a push to an unmarked tier")?;
  assert!(
    refused.contains("configuring it as the remote") && refused.contains("--remote DIR store push"),
    "{refused}"
  );
  assert!(action("store_status", old.path()).is_ok(), "a status only reads");

  let notes = tempfile::tempdir()?;
  std::fs::write(notes.path().join("notes.txt"), b"mine")?;
  assert!(
    action("store_status", notes.path()).is_err(),
    "a folder of other files is no tier to read either"
  );

  let repository = tempfile::tempdir()?;
  let git = repository.path().join(".git");
  std::fs::create_dir_all(git.join("objects"))?;
  assert!(
    action("store_status", &git)
      .err()
      .is_some_and(|refused| refused.contains("inside a git folder")),
    "the refusals that guard a folder hold for a status too"
  );

  Ok(())
}

#[test]
fn a_lens_run_names_the_run_by_its_key_and_reads_the_test_rows_by_principal_components_unless_asked()
-> Result<(), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = the_runs::testing::run(&store, &the_runs::testing::Synthetic::default())?;
  let hex = run.to_hex();
  let prefix = &hex[..12];

  let planned = plan(
    &store,
    None,
    None,
    &format!(r#"{{"kind": "lens_run", "run": "{prefix}"}}"#),
  )?;

  assert_eq!(planned.kind, Kind::LensRun);
  assert_eq!(planned.args, ["lens", &hex, "--role", "test", "--method", "pca"]);
  assert!(planned.label.contains("test rows, pca"), "{}", planned.label);

  let asked = plan(
    &store,
    None,
    None,
    &format!(r#"{{"kind": "lens_run", "run": "{hex}", "role": "validation", "method": "umap"}}"#),
  )?;

  assert_eq!(asked.args, ["lens", &hex, "--role", "validation", "--method", "umap"]);

  for (json, says) in [
    (r#"{"kind": "lens_run", "run": "nothing"}"#.to_owned(), "nothing"),
    (
      format!(r#"{{"kind": "lens_run", "run": "{hex}", "method": "tsne"}}"#),
      "unknown variant `tsne`",
    ),
    (
      format!(r#"{{"kind": "lens_run", "run": "{hex}", "role": "held_out"}}"#),
      "unknown variant `held_out`",
    ),
    (r#"{"kind": "lens_run", "run": "--print"}"#.to_owned(), "leading `-`"),
  ] {
    let refused = plan(&store, None, None, &json).err().ok_or_else(|| json.clone())?;

    assert!(refused.contains(says), "{json}: {refused}");
  }

  Ok(())
}

#[test]
fn a_lens_compare_names_two_different_runs_by_their_keys_and_reads_the_test_rows_unless_asked()
-> Result<(), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let a = the_runs::testing::run(&store, &the_runs::testing::Synthetic::default())?;
  let b = the_runs::testing::run(
    &store,
    &the_runs::testing::Synthetic {
      seed: 2,
      ..the_runs::testing::Synthetic::default()
    },
  )?;
  let (a_hex, b_hex) = (a.to_hex(), b.to_hex());

  let planned = plan(
    &store,
    None,
    None,
    &format!(r#"{{"kind": "lens_compare", "a": "{a_hex}", "b": "{b_hex}"}}"#),
  )?;

  assert_eq!(planned.kind, Kind::LensCompare);
  assert_eq!(planned.args, ["lens", "compare", &a_hex, &b_hex, "--role", "test"]);

  let itself = format!(r#"{{"kind": "lens_compare", "a": "{a_hex}", "b": "{a_hex}"}}"#);
  let refused = plan(&store, None, None, &itself).err().ok_or("a run with itself")?;

  assert!(refused.contains("two different runs"), "{refused}");

  Ok(())
}

/// A failed run the store holds a state of is resumed; one that failed before its first state is started again from
/// its open record, as the same catalogue run on the same device; a scratch one is left to the resume's refusal.
#[test]
fn a_run_with_no_state_is_started_again_from_its_open_record() -> Result<(), Box<dyn std::error::Error>> {
  use the_runs::pins::Pin;
  use the_runs::testing::{Ending, Synthetic};

  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let failed = Synthetic {
    ending: Ending::Failed,
    ..Synthetic::default()
  };
  let run = the_runs::testing::run(&store, &failed)?;

  assert_eq!(
    super::resume_or_restart(&store, run).kind,
    Kind::TrainResume,
    "it holds a state"
  );

  store.unpin(&Pin::Last.name(&run))?;
  let restarted = super::resume_or_restart(&store, run);

  assert_eq!((restarted.kind, restarted.run), (Kind::TrainRun, Some(run)));
  assert_eq!(
    restarted.args.join(" "),
    "train run demo --dataset demo --held-out S01 --arm base --seed 1 --protocol loso --device synthetic:0"
  );

  let scratch = the_runs::testing::run(
    &store,
    &Synthetic {
      scratch: true,
      seed: 2,
      ..failed
    },
  )?;
  store.unpin(&Pin::Last.name(&scratch))?;

  assert_eq!(super::resume_or_restart(&store, scratch).kind, Kind::TrainResume);

  Ok(())
}
