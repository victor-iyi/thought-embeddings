//! The demo workspace: a small workspace of synthetic data in which `the train`, `the runs` and `the models` work
//! with no download. Its catalogue and recipes, the tiny text encoder's registry entry and its three files are the
//! fixtures the training and text crates test with, embedded here; the datasets are the view crate's synthetic ones.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use the_hub::source::SourceFile;
use the_hub::{HubError, Registry};
use the_ir::IrError;
use the_store::{RES_DIR, Store, StoreError, WORKSPACE_MARKER};

/// The demo catalogue, as the training crate's tests read it.
const CATALOG: &str = include_str!("../../../the-train/tests/fixtures/demo/catalog.toml");

/// The demo experiment's recipe.
const DEMO_RECIPE: &str = include_str!("../../../the-train/tests/fixtures/demo/recipes/demo.toml");

/// The trials experiment's recipe.
const TRIALS_RECIPE: &str = include_str!("../../../the-train/tests/fixtures/demo/recipes/demo-trials.toml");

/// The tiny text encoder's registry entry, without its file lines.
const ENTRY: &str = include_str!("../../../the-text/tests/fixtures/bert/entry.toml");

/// The tiny text encoder's three files, by the name the registry gives each.
const MODEL_FILES: [(&str, &[u8]); 3] = [
  (
    "model.safetensors",
    include_bytes!("../../../the-text/tests/fixtures/bert/model.safetensors"),
  ),
  (
    "config.json",
    include_bytes!("../../../the-text/tests/fixtures/bert/config.json"),
  ),
  (
    "tokenizer.json",
    include_bytes!("../../../the-text/tests/fixtures/bert/tokenizer.json"),
  ),
];

/// The registry's schema the demo's registry is written at.
const REGISTRY_SCHEMA: u32 = 1;

/// A small workspace in which `the train`, `the runs` and `the models` work on synthetic data, with no download.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DemoWorkspace {
  /// The workspace's root.
  pub root: PathBuf,
  /// Its store: `<root>/res/store`.
  pub store: PathBuf,
  /// The text encoder its recipes name: `tiny-bert`.
  pub model: &'static str,
  /// The experiment on readers: `demo`.
  pub experiment: &'static str,
  /// The dataset of readers: `demo`.
  pub dataset: &'static str,
  /// The experiment on cued trials, and its dataset: `demo-trials`.
  pub trials: &'static str,
}

/// The errors of [`demo_workspace`].
///
/// # Examples
///
/// ```
/// use the::testing::DemoError;
///
/// let error = DemoError::Io { path: "demo/datasets".into(), source: std::io::Error::other("disk full") };
/// assert_eq!(error.to_string(), "cannot write demo/datasets");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum DemoError {
  /// A file or folder of the workspace could not be written.
  #[error("cannot write {path}")]
  Io {
    /// The file or folder.
    path: PathBuf,
    /// Why.
    source: std::io::Error,
  },

  /// The store failed.
  #[error(transparent)]
  Store(#[from] StoreError),

  /// A synthetic dataset could not be built.
  #[error(transparent)]
  Ir(#[from] IrError),

  /// The model registry or its files were refused.
  #[error(transparent)]
  Hub(#[from] HubError),
}

/// An I/O error at `path`.
fn io(path: &Path) -> impl FnOnce(std::io::Error) -> DemoError + '_ {
  move |source| DemoError::Io {
    path: path.to_path_buf(),
    source,
  }
}

/// Writes `bytes` to `path`, its folder made first, unless the file already holds them.
///
/// # Errors
///
/// [`DemoError::Io`] if the folder or the file cannot be written.
fn write(path: &Path, bytes: &[u8]) -> Result<(), DemoError> {
  if std::fs::read(path).is_ok_and(|held| held == bytes) {
    return Ok(());
  }

  if let Some(folder) = path.parent() {
    std::fs::create_dir_all(folder).map_err(io(folder))?;
  }

  std::fs::write(path, bytes).map_err(io(path))
}

/// The registry's text: the schema, the entry, then one `[[model.file]]` table per file as `files` measured it.
fn registry_text(files: &[SourceFile]) -> String {
  let mut text = format!("schema = {REGISTRY_SCHEMA}\n\n{ENTRY}");

  for file in files {
    // Writing into a `String` cannot fail.
    let _ = write!(
      text,
      "\n  [[model.file]]\n  path = \"{}\"\n  bytes = {}\n  sha256 = \"{}\"\n",
      file.path,
      file.bytes,
      file.sha256_text()
    );
  }

  text
}

/// Writes the demo workspace at `root` and returns what it holds.
///
/// It does five things and nothing else: writes `experiments/catalog.toml` and the two recipes under
/// `experiments/recipes/`, so `root` is a workspace; writes `models/registry.toml` with the one entry `tiny-bert`, its
/// three files measured from their bytes; opens the store at `res/store`; builds the synthetic readers as the dataset
/// `demo` and the cued trials as `demo-trials`; and adds the model's three files to the store, as `the models add`
/// does. The commands then work from inside `root`: the catalogue and the registry are those of the workspace that
/// encloses the working directory.
///
/// Called again on the same folder it changes nothing: every file holds the same bytes and every artifact is a store
/// hit. It reads no environment variable and writes nothing outside `root`.
///
/// # Errors
///
/// [`DemoError::Io`] for a file or folder that cannot be written, and the errors of the store, of building the
/// datasets and of the model registry.
///
/// # Examples
///
/// ```
/// let root = tempfile::tempdir()?;
/// let demo = the::testing::demo_workspace(root.path())?;
///
/// assert_eq!((demo.experiment, demo.dataset, demo.model), ("demo", "demo", "tiny-bert"));
/// assert!(demo.root.join("experiments/catalog.toml").is_file());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn demo_workspace(root: &Path) -> Result<DemoWorkspace, DemoError> {
  let experiments = root.join(WORKSPACE_MARKER);
  let recipes = experiments.parent().unwrap_or(root).join("recipes");

  write(&experiments, CATALOG.as_bytes())?;
  write(&recipes.join("demo.toml"), DEMO_RECIPE.as_bytes())?;
  write(&recipes.join("demo-trials.toml"), TRIALS_RECIPE.as_bytes())?;

  // The model's files wait in a folder inside the workspace while they are measured and added, and go with it.
  let res = root.join(RES_DIR);
  std::fs::create_dir_all(&res).map_err(io(&res))?;
  let staged = tempfile::tempdir_in(&res).map_err(io(&res))?;

  for (name, bytes) in MODEL_FILES {
    write(&staged.path().join(name), bytes)?;
  }

  let files = MODEL_FILES
    .iter()
    .map(|(name, _)| SourceFile::measure(staged.path(), name, &the_store::Cancel::new()))
    .collect::<Result<Vec<_>, _>>()?;
  let registry_path = root.join("models").join("registry.toml");
  let text = registry_text(&files);

  write(&registry_path, text.as_bytes())?;

  let store_root = res.join("store");
  let store = Store::open(&store_root)?;

  the_view::testing::cap_readers(&store, "demo")?;
  the_view::testing::cap_trial_cohort(&store, "demo-trials")?;

  let registry = Registry::parse(&text, &registry_path)?;
  the_hub::add(
    &store,
    registry.get("tiny-bert")?,
    staged.path(),
    &the_store::Cancel::new(),
  )?;

  Ok(DemoWorkspace {
    root: root.to_path_buf(),
    store: store_root,
    model: "tiny-bert",
    experiment: "demo",
    dataset: "demo",
    trials: "demo-trials",
  })
}
