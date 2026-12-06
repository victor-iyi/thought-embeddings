//! A snapshot holds the same JSON as the API, names no external URL (in the page or in any module it carries),
//! carries no control token, holds only the runs it was asked for, and is published as a `runs.export` artifact keyed
//! by its answers, so a repeat of the same answers is the stored file.

mod support;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use serde_json::Value;
use support::{Checked, Failure, get, host, options, serve};
use the_dash::error::DashError;
use the_dash::http::DashOptions;
use the_dash::snapshot::{FILE, KIND, Selection, SnapshotError, snapshot};
use the_runs::testing::{self, Synthetic};
use the_store::{Cancel, Store};

/// The seed the selected runs share; no other test of this binary uses it.
const SEED: u64 = 2600;

/// The seed of the one plan snapshot three tests read, kept apart from the runs the other tests make.
const SHARED_SEED: u64 = 2700;

/// A plan of two arms over two folds, all finished with reports, and one finished run of another experiment that no
/// selection names.
fn fixture(store: &Store) -> Result<(Vec<Synthetic>, Synthetic), Failure> {
  fixture_of(store, SEED)
}

/// [`fixture`] with its runs on `seed`.
fn fixture_of(store: &Store, seed: u64) -> Result<(Vec<Synthetic>, Synthetic), Failure> {
  let mut specs = Vec::new();

  for arm in ["base", "wide"] {
    for (held_out, validation) in [("S01", "S02"), ("S02", "S01")] {
      specs.push(Synthetic {
        arm: arm.to_owned(),
        held_out: held_out.to_owned(),
        validation: vec![validation.to_owned()],
        train: vec!["S03".to_owned(), "S04".to_owned()],
        seed,
        ..Synthetic::default()
      });
    }
  }

  testing::plan(store, &specs)?;

  let other = Synthetic {
    experiment: "other".to_owned(),
    seed: seed + 1,
    ..Synthetic::default()
  };
  testing::run(store, &other)?;

  Ok((specs, other))
}

/// The options a snapshot is made with and the live server it is compared to: the fixture registry, control off.
fn quiet() -> DashOptions {
  DashOptions {
    control: false,
    ..options()
  }
}

/// The JSON block of the answers in a snapshot's text.
fn data_of(html: &str) -> Result<Value, Failure> {
  let opening = "<script type=\"application/json\" id=\"the-snapshot\">";
  let start = html.find(opening).ok_or("the answers block")? + opening.len();
  let end = html[start..].find("</script>").ok_or("the block ends")? + start;

  Ok(serde_json::from_str(&html[start..end])?)
}

/// Whether `part` is one of the elements of `whole`.
fn among(part: &Value, whole: &Value) -> bool {
  whole.as_array().is_some_and(|items| items.contains(part))
}

/// Releases every run lock the fixture's synthetic runs hold.
fn release(specs: &[Synthetic], other: &Synthetic) -> Checked {
  for spec in specs.iter().chain(std::iter::once(other)) {
    testing::release(&testing::key(spec)?);
  }

  Ok(())
}

/// Makes a snapshot of `selection` into `dir`, returning what it made and the file's text.
fn made(store: &Store, selection: &Selection, dir: &Path) -> Result<(the_dash::Snapshot, String), Failure> {
  let out = dir.join("snapshot.html");
  let made = snapshot(store, host(), &quiet(), selection, &out, &Cancel::new())?;

  Ok((made, std::fs::read_to_string(&out)?))
}

/// One snapshot of the whole plan: its store, what was made, and the file's text.
///
/// # Examples
///
/// Shown in use by `a_snapshot_holds_the_same_json_as_the_api`, through [`shared_plan`].
struct Planned {
  /// The store's folder.
  root: tempfile::TempDir,
  /// What the snapshot made.
  made: the_dash::Snapshot,
  /// The file's text.
  html: String,
}

/// A fresh store holding the fixture of [`SHARED_SEED`], and a snapshot of its plan.
///
/// # Examples
///
/// Shown in use by [`shared_plan`], which builds the one the tests share.
fn planned() -> Result<Planned, Failure> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  fixture_of(&store, SHARED_SEED)?;
  let (made, html) = made(&store, &Selection::Plan("plan.demo.demo.loso".to_owned()), root.path())?;

  Ok(Planned { root, made, html })
}

/// The plan snapshot, built once for the tests that run together and dropped, folder and all, with the last of them.
///
/// # Examples
///
/// Shown in use by `a_snapshot_names_no_external_url`.
fn shared_plan() -> Result<Arc<Planned>, Failure> {
  // Weak, so the folder goes with the last test: a static that owned it would never be dropped and would leave a
  // store behind on every run.
  static SHARED: Mutex<Weak<Planned>> = Mutex::new(Weak::new());

  let mut held = SHARED.lock().unwrap_or_else(PoisonError::into_inner);

  if let Some(found) = held.upgrade() {
    return Ok(found);
  }

  let built = Arc::new(planned()?);
  *held = Arc::downgrade(&built);

  Ok(built)
}

/// Each module the snapshot's import map carries, by its name, decoded from its data address.
fn modules_of(html: &str) -> Result<BTreeMap<String, String>, Failure> {
  let opening = "<script type=\"importmap\">";
  let start = html.find(opening).ok_or("the import map")? + opening.len();
  let end = html[start..].find("</script>").ok_or("it ends")? + start;
  let map: Value = serde_json::from_str(&html[start..end])?;
  let prefix = "data:text/javascript;base64,";

  map["imports"]
    .as_object()
    .ok_or("imports")?
    .iter()
    .map(|(name, address)| {
      let encoded = address
        .as_str()
        .and_then(|text| text.strip_prefix(prefix))
        .ok_or("a data address")?;

      Ok((name.clone(), String::from_utf8(base64_decode(encoded)?)?))
    })
    .collect()
}

/// The bytes of standard base64 text with padding.
fn base64_decode(text: &str) -> Result<Vec<u8>, Failure> {
  let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  let mut out = Vec::with_capacity(text.len() / 4 * 3);
  let (mut bits, mut held) = (0_u32, 0_u32);

  for byte in text.bytes().filter(|byte| *byte != b'=') {
    let value = alphabet.iter().position(|letter| *letter == byte).ok_or("not base64")?;
    bits = (bits << 6) | u32::try_from(value)?;
    held += 6;

    if held >= 8 {
      held -= 8;
      out.push(u8::try_from((bits >> held) & 0xff)?);
    }
  }

  Ok(out)
}

#[test]
fn a_snapshot_holds_the_same_json_as_the_api() -> Checked {
  let planned = shared_plan()?;
  let store = Store::open(planned.root.path())?;
  let (made, html) = (&planned.made, &planned.html);
  let data = data_of(html)?;
  let answers = data["answers"].as_array().ok_or("answers")?;
  let (dashboard, address) = serve(&store, &quiet())?;

  assert_eq!(answers.len(), made.answers);
  assert_eq!(made.runs.len(), 4, "the plan's four runs");

  for answer in answers {
    let path = answer["path"].as_str().ok_or("path")?;
    let live = get(&address, &format!("/api/{path}"))?;

    assert_eq!(
      u64::from(live.status),
      answer["status"].as_u64().ok_or("status")?,
      "{path}"
    );

    let (body, asked) = (&answer["body"], live.json()?);

    match path {
      // The three lists a snapshot cuts down to its selection: what stays is the API's own element, unchanged.
      "runs" => {
        for row in body["runs"].as_array().ok_or("rows")? {
          assert!(
            among(row, &asked["runs"]),
            "a run row of the snapshot is the API's: {row}"
          );
        }
      }
      "now" => {
        for list in ["live", "just_finished", "attention", "matrices"] {
          for item in body[list].as_array().ok_or("list")? {
            assert!(among(item, &asked[list]), "{list} holds the API's own element: {item}");
          }
        }
      }
      "library" => {
        assert_eq!(body["parts"], asked["parts"]);
        assert_eq!(body["models"], asked["models"]);
        assert_eq!(body["plans"], asked["plans"], "the one plan the snapshot is of");
      }
      _ => assert_eq!(body, &asked, "{path}"),
    }
  }

  // What the pages ask of a run, of the plan and of the store is in it.
  let paths: BTreeSet<&str> = answers.iter().filter_map(|answer| answer["path"].as_str()).collect();
  let key = made.runs[0].as_str();

  for wanted in [
    "meta".to_owned(),
    "models".to_owned(),
    format!("runs/{key}"),
    format!("runs/{key}/report"),
    format!("runs/{key}/cards"),
    format!("runs/{key}/lineage"),
    format!("runs/{key}/verify"),
    format!("runs/{key}/system?px=900"),
    format!("runs/{key}/series?names=loss/total&x=units&px=900"),
    format!("runs/{key}/events?kinds=score,selection,state"),
  ] {
    assert!(
      paths.contains(wanted.as_str()),
      "the snapshot holds `{wanted}`; it holds {paths:?}"
    );
  }

  // `runs`, `now` and `library` are each kept once, cut to the selection; the requests that resolved it are not kept.
  assert!(
    !paths.iter().any(|path| path.starts_with("runs?")),
    "no listing the pages never ask for is kept: {paths:?}"
  );

  assert!(
    paths
      .iter()
      .any(|path| path.starts_with("matrix?plan=") && path.contains("&metric=mrr&role=validation")),
    "the plan's matrix is there for each metric and role"
  );

  assert!(
    paths.iter().any(|path| path.starts_with("artifacts/")),
    "every provenance chip opens an artifact the snapshot holds"
  );

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_snapshot_holds_only_the_runs_it_was_asked_for() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (specs, other) = fixture(&store)?;
  let first = testing::key(&specs[0])?.to_hex();
  let second = testing::key(&specs[3])?.to_hex();

  // One by full key, one by the short id the pages use.
  let (made, html) = made(
    &store,
    &Selection::Runs(vec![first.clone(), second[..16].to_owned()]),
    root.path(),
  )?;
  let data = data_of(&html)?;

  assert_eq!(made.runs, [first, second], "the keys, in the order named");

  let outside = testing::key(&other)?.to_hex();
  let answers = data["answers"].as_array().ok_or("answers")?;

  for answer in answers {
    let path = answer["path"].as_str().ok_or("path")?;

    assert!(
      !path.contains(&outside),
      "no answer is about a run outside the selection: {path}"
    );
  }

  let runs = answers.iter().find(|answer| answer["path"] == "runs").ok_or("runs")?;

  assert_eq!(runs["body"]["runs"].as_array().ok_or("rows")?.len(), 2);
  assert!(
    !html.contains(&outside),
    "the other run's key is nowhere in the document"
  );

  let now = answers.iter().find(|answer| answer["path"] == "now").ok_or("now")?;
  let counted: u64 = now["body"]["counts"]
    .as_object()
    .ok_or("counts")?
    .values()
    .filter_map(Value::as_u64)
    .sum();

  assert_eq!(counted, 2, "the counts are of the selected runs");

  release(&specs, &other)
}

#[test]
fn a_snapshot_names_no_external_url() -> Checked {
  let html = &shared_plan()?.html;

  // The fixture registry names the Hub's address; the data block writes it escaped, and the page still holds none.
  assert!(!html.contains("://"), "the document names no address");
  assert!(!html.contains("<link"), "no stylesheet is fetched");
  assert!(!html.contains(" src="), "no script is fetched");
  assert!(!html.contains("href=\"http"), "no link leaves the file");
  assert!(
    !html.contains("__THE_CONTROL_TOKEN__"),
    "no placeholder is left for a token"
  );
  assert!(
    html.contains("<meta name=\"the-control\" content=\"\">"),
    "the control token is empty"
  );

  // The modules are carried base64-encoded, so each is decoded and read for an address of its own.
  let modules = modules_of(html)?;

  assert!(modules.len() > 20, "the modules decode: {}", modules.len());
  for (name, source) in &modules {
    assert!(!source.contains("://"), "{name} names no address");
  }

  // The one place a stream is made is the api module's `open`, which returns before making one in a snapshot.
  let makers: Vec<&String> = modules
    .iter()
    .filter(|(_, source)| source.contains("new EventSource("))
    .map(|(name, _)| name)
    .collect();
  assert_eq!(makers, ["the-snapshot/api.js"], "only the api module makes a stream");

  let api = &modules["the-snapshot/api.js"];
  let open = api.find("  open() {").ok_or("Stream.open")?;
  let guard = api[open..]
    .find("if (inlined()) {")
    .ok_or("the snapshot's switch in open")?
    + open;
  let made_at = api[open..].find("new EventSource(").ok_or("the stream")? + open;
  let early = api[guard..made_at].find("return;").ok_or("the switch returns")?;

  assert!(
    guard < made_at && guard + early < made_at,
    "in a snapshot, `open` returns before it makes a stream"
  );

  // The address is in the data all the same, read back unchanged.
  let models = data_of(html)?["answers"]
    .as_array()
    .and_then(|answers| answers.iter().find(|answer| answer["path"] == "models"))
    .map(|answer| answer["body"].to_string())
    .ok_or("the models answer")?;

  assert!(
    models.contains("https://"),
    "the registry's endpoint reads back as written"
  );

  Ok(())
}

#[test]
fn every_module_of_the_page_is_in_the_snapshot() -> Checked {
  let html = &shared_plan()?.html;

  let opening = "<script type=\"importmap\">";
  let start = html.find(opening).ok_or("the import map")? + opening.len();
  let end = html[start..].find("</script>").ok_or("it ends")? + start;
  let map: Value = serde_json::from_str(&html[start..end])?;
  let held: BTreeSet<&str> = map["imports"]
    .as_object()
    .ok_or("imports")?
    .keys()
    .map(String::as_str)
    .collect();
  let wanted: Vec<String> = the_dash::assets::FILES
    .iter()
    .filter(|(path, _)| {
      Path::new(path).extension().is_some_and(|extension| extension == "js") && !path.starts_with("vendor/")
    })
    .map(|(path, _)| format!("the-snapshot/{path}"))
    .collect();

  assert!(wanted.len() > 20, "the page has its modules: {}", wanted.len());

  for name in &wanted {
    assert!(held.contains(name.as_str()), "the import map names {name}");
  }

  assert_eq!(held.len(), wanted.len(), "and nothing else");
  assert!(
    html.contains("import 'the-snapshot/app.js'"),
    "the page starts from its entry module"
  );

  Ok(())
}

#[test]
fn every_stylesheet_of_the_page_is_inlined_in_its_order() -> Checked {
  let html = &shared_plan()?.html;
  let index = std::str::from_utf8(the_dash::assets::INDEX_HTML)?;
  let linked = the_dash::assets::stylesheets(index, "assets/");

  assert!(linked.len() > 2, "the page links its layers: {linked:?}");
  assert!(!html.contains("<link rel=\"stylesheet\""), "no stylesheet is fetched");

  let mut after = 0;

  for path in &linked {
    let bytes = the_dash::assets::FILES
      .iter()
      .find(|(name, _)| name == path)
      .map(|(_, bytes)| *bytes)
      .ok_or_else(|| format!("{path} is embedded"))?;
    let css = std::str::from_utf8(bytes)?;

    // The first rule's selector: what follows the file's opening comments, up to its first `{`.
    let mut body = css.trim_start();

    while let Some(rest) = body.strip_prefix("/*") {
      body = rest.split_once("*/").map_or("", |(_, after)| after).trim_start();
    }

    let first_rule = body
      .find('{')
      .map(|end| &body[..=end])
      .ok_or_else(|| format!("{path} has a rule"))?;
    assert!(
      html.contains(first_rule),
      "{path}'s first rule `{first_rule}` is in the page"
    );

    let at = html[after..]
      .find(&format!("<style>{css}</style>"))
      .ok_or_else(|| format!("{path} is inlined whole, after the stylesheet before it"))?;
    after += at + css.len();

    // A stylesheet that imported another or named an address would make a request of its own.
    assert!(!css.contains("@import"), "{path} imports nothing");
    assert!(
      css.match_indices("url(").all(|(at, _)| css[at + 4..].starts_with('#')),
      "{path} names no file, only fragments of the page"
    );
  }

  Ok(())
}

#[test]
fn a_snapshot_is_published_as_a_runs_export_artifact() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (specs, other) = fixture(&store)?;
  let (first, html) = made(
    &store,
    &Selection::Runs(vec![testing::key(&specs[0])?.to_hex()]),
    root.path(),
  )?;

  assert!(first.created);
  assert_eq!(first.bytes, html.len() as u64);

  let artifact = store.get(&first.key)?.ok_or("the artifact")?;

  assert_eq!(artifact.manifest.recipe.kind, KIND);
  assert_eq!(
    std::fs::read_to_string(artifact.path(FILE)?)?,
    html,
    "the artifact holds the file written"
  );

  // The same answers again: the stored file, not a second artifact.
  let again = root.path().join("again");
  std::fs::create_dir(&again)?;
  let (repeat, repeated) = made(
    &store,
    &Selection::Runs(vec![testing::key(&specs[0])?.to_hex()]),
    &again,
  )?;

  assert_eq!(
    repeat.key, first.key,
    "keyed by the answers, not the time they were read"
  );
  assert!(!repeat.created, "nothing new is published");
  assert_eq!(repeated, html, "the file handed out is the stored one");
  assert_eq!(repeat.bytes, first.bytes);

  release(&specs, &other)
}

#[test]
fn a_selection_that_names_nothing_is_refused() -> Checked {
  // A store with no runs and no plan: whatever a selection names, it names nothing here.
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let out = root.path().join("never.html");

  for selection in [
    Selection::Runs(Vec::new()),
    Selection::Runs(vec!["no-such-run".to_owned()]),
    Selection::Plan("no-such-plan".to_owned()),
  ] {
    let refused = snapshot(&store, host(), &quiet(), &selection, &out, &Cancel::new());

    assert!(
      matches!(
        refused,
        Err(DashError::Snapshot(SnapshotError::Empty | SnapshotError::Unknown(_)))
      ),
      "{selection:?} is refused, got {refused:?}"
    );
  }

  assert!(!out.exists(), "nothing is written for a refused selection");
  assert_eq!(store.status()?.artifacts, 0, "nothing is published");

  Ok(())
}

#[test]
fn a_cancelled_snapshot_writes_nothing() -> Checked {
  // Cancelled before its first question, so the store need hold nothing: the cancel is seen before the selection is.
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let out = root.path().join("never.html");
  let cancel = Cancel::new();

  cancel.cancel();

  let refused = snapshot(
    &store,
    host(),
    &quiet(),
    &Selection::Plan("plan.demo.demo.loso".to_owned()),
    &out,
    &cancel,
  );

  assert!(matches!(refused, Err(DashError::Cancelled)), "{refused:?}");
  assert!(!out.exists());
  assert_eq!(store.status()?.artifacts, 0, "nothing is published");

  Ok(())
}
