//! A windowed run on positioned readers of fixated words, trained, embedded, exported and imported by the binary,
//! comes back through `the weights import --check` with every value equal.

use std::fmt::Write as _;
use std::path::Path;

use serde_json::Value;
use the::store::Store;
use the::train::recipe::Recipe;
use the::view::View;

use super::arg;
use super::common::{TestResult, demo, json_in, refused_in, run_in, text};

/// The experiment the test adds to its scratch workspace's catalogue.
const EXPERIMENT: &str = "windowed-demo";

/// The demo recipe as a TOML table, its epochs one per fixated word.
fn fixation_recipe(root: &Path) -> Result<toml::Table, Box<dyn std::error::Error>> {
  let mut recipe: toml::Table = std::fs::read_to_string(root.join("experiments/recipes/demo.toml"))?.parse()?;
  let view = recipe
    .get_mut("view")
    .and_then(toml::Value::as_table_mut)
    .ok_or("the demo recipe has a view")?;

  view.insert("kind".to_owned(), toml::Value::from("fixation"));

  Ok(recipe)
}

/// Writes `recipes/windowed.toml` beside the demo recipe (the demo recipe on fixated words, training the windowed
/// model over the channels of the dataset `reading`) and schedules [`EXPERIMENT`] on it in the catalogue.
fn add_windowed_experiment(root: &Path, store: &Store) -> Result<(), Box<dyn std::error::Error>> {
  let mut recipe = fixation_recipe(root)?;

  // The channel count the model is tied to, read from the frame the run will build.
  let parsed = Recipe::parse(&toml::to_string(&recipe)?)?;
  let view = View::open(store, "reading")?;
  let channels = view
    .frame(&view.epochs(&parsed.epoch("eeg")?)?, &parsed.signal())?
    .channels()
    .len();
  let model: toml::Table = format!(
    "kind = \"windowed\"\nchannels = {channels}\nwindow = 40\ndegree = 2\nmixer_heads = 4\nfilters = 8\nkernel = 5\n\
     conformer_heads = 4\nconformer_layers = 1\nwords = {{ width = 16, heads = 4, layers = 1 }}\n\
     head = {{ kind = \"plain\", hidden = 20 }}\ndropout = 0.1\n"
  )
  .parse()?;

  recipe.insert("model".to_owned(), toml::Value::Table(model));
  std::fs::write(
    root.join("experiments/recipes/windowed.toml"),
    toml::to_string(&recipe)?,
  )?;

  let catalog = root.join("experiments/catalog.toml");
  let mut text = std::fs::read_to_string(&catalog)?;

  write!(
    text,
    r#"
[[experiment]]
name = "{EXPERIMENT}"
honours = "Nobody: the windowed model on synthetic readers of fixated words"
role = "arm"
status = "unmeasured"
change = "The demo recipe on fixated words with the windowed model at tiny sizes"
recipe = "recipes/windowed.toml"
requires = ["neural.fixation", "text.sentence", "montage.positions", "subjects.multi", "stimuli.shared"]
protocols = ["loso"]
datasets = ["reading"]
tasks = {{ reading = ["read"] }}
seeds = [1]

  [[experiment.arm]]
  name = "base"
"#
  )?;
  std::fs::write(&catalog, text)?;

  Ok(())
}

/// `the --json weights import` of `path` from `from` as the windowed model of `recipe` on `reading`, checked against
/// `reference` on the fold of `R01` and seed 1; it must exit 0.
fn imported_with_check(
  made: &the::testing::DemoWorkspace,
  path: &Path,
  from: &str,
  recipe: &Path,
  reference: &Path,
) -> Result<Value, Box<dyn std::error::Error>> {
  let output = run_in(
    made,
    &[
      "--json",
      "weights",
      "import",
      arg(path)?,
      "--from",
      from,
      "--model",
      "windowed",
      "--recipe",
      arg(recipe)?,
      "--dataset",
      "reading",
      "--check",
      arg(reference)?,
      "--held-out",
      "R01",
      "--seed",
      "1",
    ],
  )?;
  assert!(output.status.success(), "{}: {}", path.display(), text(&output.stderr));

  Ok(serde_json::from_slice(&output.stdout)?)
}

#[test]
fn a_windowed_run_exported_in_every_container_imports_with_check_to_its_own_rows() -> TestResult {
  let (dir, made) = demo()?;
  let store = Store::open(&made.store)?;
  the::view::testing::cap_reading_cohort(&store, "reading", 1)?;
  add_windowed_experiment(&made.root, &store)?;

  let trained = json_in(
    &made,
    &[
      "train",
      "run",
      EXPERIMENT,
      "--dataset",
      "reading",
      "--held-out",
      "R01",
      "--seed",
      "1",
      "--set",
      "exec.checkpoint.keep=last",
    ],
  )?;
  let run = trained["run"].as_str().ok_or("the run's key")?.to_owned();
  let reference = dir.path().join("reference.npz");
  let embedded = json_in(&made, &["embed", &run, "--out", arg(&reference)?])?;
  let rows = embedded["rows"].as_u64().ok_or("the rows")?;
  let recipe = made.root.join("experiments/recipes/windowed.toml");

  // An ONNX graph holds the thought encoder only: refused, and nothing is written.
  let onnx = dir.path().join("m.onnx");
  let stderr = refused_in(
    &made,
    &["weights", "export", &run, "--format", "onnx", "--out", arg(&onnx)?],
    1,
  )?;
  println!("onnx: {stderr}");

  assert!(stderr.contains("windowed"), "{stderr}");
  assert!(!onnx.exists(), "a refused export writes nothing");

  let mut digest = None;

  for (format, naming, file, from) in [
    ("bpk", "burn", "m.bpk", None),
    ("safetensors", "burn", "m.safetensors", Some("safetensors")),
    ("safetensors", "torch", "t.safetensors", Some("safetensors")),
    ("torch", "torch", "m.pt", Some("torch")),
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

    assert_eq!(exported["run"], run.as_str());
    assert_eq!(
      *digest.get_or_insert_with(|| exported["digest"].clone()),
      exported["digest"],
      "{file}"
    );

    let Some(from) = from else {
      continue;
    };
    let imported = imported_with_check(&made, &path, from, &recipe, &reference)?;
    let check = &imported["check"];
    println!("{file}: largest difference {}", check["largest"]);

    assert_eq!(
      imported["digest"], exported["digest"],
      "{file}: the run's weights come back"
    );
    assert_eq!(imported["missing"], serde_json::json!([]), "{file}");
    assert_eq!(imported["unused"], serde_json::json!([]), "{file}");
    assert_eq!(check["compared"].as_u64(), Some(rows), "{file}: {imported}");
    assert_eq!(check["missing_in_reference"], 0, "{file}");
    assert_eq!(check["missing_in_model"], 0, "{file}");
    assert_eq!(check["differing"], serde_json::json!([]), "{file}");
    // Export, import and embed run on one device here, so every value comes back exactly.
    assert_eq!(check["largest"].as_f64(), Some(0.0), "{file}: {check}");
  }

  Ok(())
}
