//! Runtime set-up: `BURN_DEVICE` and a stray `burn.toml` change nothing, nothing is written outside the tuning folder,
//! a `burn.toml` cannot turn on Burn's own log, a second `init` with other settings is refused, and the tuning report
//! says what the folder holds, with the digest a run records.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use burn::tensor::Tensor;
use the_compute::runtime::tuning_dir;
use the_compute::{BUILT, Backend, Compute, ComputeError, DeviceSpec, Settings, init, tuning_report};
use the_store::{Cancel, Store};

/// The variable that marks a child process and names its work folder.
const CHILD: &str = "THE_COMPUTE_RUNTIME_CHILD";

/// The first child's test, run by exact name.
const HOSTILE: &str = "a_hostile_environment_changes_nothing";

/// The second child's test, run by exact name.
const LOGGING: &str = "a_stray_burn_toml_cannot_turn_on_burns_log";

/// The file a child writes into the store once every check passed, so the parent knows it really ran.
const DONE: &str = "child-done";

/// Stray configuration files a careless working directory might hold, each asking for something `init` must ignore.
const STRAY: [(&str, &str); 3] = [
  (
    "burn.toml",
    "[cubecl.autotune]\nlevel = \"full\"\n\n[cubecl.environment]\nname = \"stray\"\npath = \"local\"\n",
  ),
  (
    "sub/burn.toml",
    "[cubecl.environment]\npath = \"local\"\n\n[cubecl.compilation]\ncache = false\n",
  ),
  (
    "sub/cubecl.toml",
    "[environment]\nname = \"stray\"\npath = \"local\"\n\n[autotune]\nlevel = \"full\"\n",
  ),
];

/// A `burn.toml` that asks Burn itself for its autodiff log, in a file beside the working directory.
const STRAY_LOG: [(&str, &str); 1] = [(
  "sub/burn.toml",
  "[autodiff.logger]\nlevel = \"full\"\nfile = \"burn-autodiff.log\"\n",
)];

/// Every regular file under `dir`, recursively.
fn files_under(dir: &Path) -> Vec<PathBuf> {
  let mut found = Vec::new();
  let mut pending = vec![dir.to_path_buf()];

  while let Some(dir) = pending.pop() {
    for entry in fs::read_dir(&dir).expect("a readable folder").flatten() {
      let path = entry.path();

      if path.is_dir() {
        pending.push(path);
      } else {
        found.push(path);
      }
    }
  }

  found
}

#[test]
fn a_hostile_environment_changes_nothing() {
  match the_store::env_var(CHILD) {
    Some(work) => in_the_child(Path::new(&work)),
    None => spawn_the_child(HOSTILE, &STRAY),
  }
}

#[test]
fn a_stray_burn_toml_cannot_turn_on_burns_log() {
  match the_store::env_var(CHILD) {
    Some(work) => in_the_logging_child(Path::new(&work)),
    None => spawn_the_child(LOGGING, &STRAY_LOG),
  }
}

/// Runs `test` again in a child process with `BURN_DEVICE=cuda`, CubeCL variables and the `stray` configuration
/// files, from a subdirectory; then checks the child wrote nothing outside the store.
fn spawn_the_child(test: &str, stray: &[(&str, &str)]) {
  let work = tempfile::tempdir().expect("a temporary folder");

  for (name, text) in stray {
    let path = work.path().join(name);
    fs::create_dir_all(path.parent().expect("a parent")).expect("a folder");
    fs::write(path, text).expect("a stray file");
  }

  let status = Command::new(std::env::current_exe().expect("the test binary"))
    .args(["--exact", test, "--test-threads", "1"])
    .current_dir(work.path().join("sub"))
    .env(CHILD, work.path())
    .env("BURN_DEVICE", "cuda")
    .env("CUBECL_AUTOTUNE_LEVEL", "full")
    .env("CUBECL_ENVIRONMENT", "stray")
    .env("THE_NO_DOTENV", "1")
    .env_remove("THE_DEVICE")
    .env_remove("THE_STORE")
    .status()
    .expect("the child starts");

  assert!(status.success(), "the child failed");

  let store = work.path().join("store");
  assert!(store.join(DONE).is_file(), "the child ran its checks to the end");

  let planted: Vec<PathBuf> = stray.iter().map(|(name, _)| work.path().join(name)).collect();
  let outside: Vec<PathBuf> = files_under(work.path())
    .into_iter()
    .filter(|path| !path.starts_with(&store) && !planted.contains(path))
    .collect();

  assert!(outside.is_empty(), "files written outside the store: {outside:?}");
}

/// The child's checks: the device comes from code, not from `BURN_DEVICE`, and work on it runs.
fn in_the_child(work: &Path) {
  let store = Store::open(work.join("store")).expect("a store");
  let settings = Settings::in_dir(store.local(the_store::Area::Compute).expect("the compute area"));

  let compute = Compute::resolve(None, &settings).expect("auto resolves");
  let backend = compute.identity().id.backend;

  assert_eq!(
    backend, BUILT[0],
    "with `THE_DEVICE` unset, `auto` takes the first built backend"
  );
  assert!(
    backend != Backend::Cuda || Backend::Cuda.is_built(),
    "`BURN_DEVICE=cuda` was obeyed"
  );

  forward_and_backward(&compute);
  compute.tuning_digest(&Cancel::new()).expect("a digest");

  if backend != Backend::Flex {
    // A GPU backend keeps tuning state as it runs: it must be in the settings' folder, not merely absent elsewhere.
    let kept = files_under(&tuning_dir(&settings));
    assert!(!kept.is_empty(), "the tuning state is under the tuning folder");
  }

  fs::write(work.join("store").join(DONE), "").expect("the marker");
}

/// The second child's checks: Burn's own log stays off, whatever a `burn.toml` asks for.
fn in_the_logging_child(work: &Path) {
  let store = Store::open(work.join("store")).expect("a store");
  let settings = Settings::in_dir(store.local(the_store::Area::Compute).expect("the compute area"));

  // Every build sets Burn's settings from code, so the file is ignored and the pass below logs nothing.
  let compute = Compute::resolve(None, &settings).expect("auto resolves");
  forward_and_backward(&compute);

  fs::write(work.join("store").join(DONE), "").expect("the marker");
}

/// Forward and backward on the device, so any runtime that reads configuration has read it.
fn forward_and_backward(compute: &Compute) {
  let x = Tensor::<2>::from_floats([[1.0, 2.0], [3.0, 4.0]], &compute.training()).require_grad();
  let loss = the_compute::ops::sum_all(x.clone() * x.clone());
  let gradients = loss.backward();
  let gradient: Vec<f32> = x
    .grad(&gradients)
    .expect("a gradient")
    .into_data()
    .try_to_vec()
    .expect("f32 data");
  assert_eq!(gradient, [2.0, 4.0, 6.0, 8.0]);

  the_compute::measure::sync(compute).expect("the device finishes");
}

#[test]
fn a_second_init_with_other_settings_is_refused() {
  let first = tempfile::tempdir().expect("a temporary folder");
  let second = tempfile::tempdir().expect("a temporary folder");
  let settings = Settings::in_dir(first.path());

  let relative = init(&Settings::in_dir("res/store/local/compute"));
  assert!(matches!(relative, Err(ComputeError::RelativePath(_))), "{relative:?}");

  init(&settings).expect("the first init");
  init(&settings).expect("the same settings again");

  let other = init(&Settings::in_dir(second.path()));
  assert!(matches!(other, Err(ComputeError::AlreadyInitialised)), "{other:?}");

  let mut balanced = settings.clone();
  balanced.autotune = the_compute::Autotune::Balanced;
  assert!(matches!(init(&balanced), Err(ComputeError::AlreadyInitialised)));

  let resolved = Compute::resolve(Some(DeviceSpec::FLEX), &Settings::in_dir(second.path()));
  assert!(
    matches!(resolved, Err(ComputeError::AlreadyInitialised)),
    "{resolved:?}"
  );

  // The digest follows the tuning files: one more file, another digest.
  let compute = Compute::resolve(Some(DeviceSpec::FLEX), &settings).expect("flex under the installed settings");
  let before = compute.tuning_digest(&Cancel::new()).expect("a digest");
  let empty = compute.tuning_report(&Cancel::new()).expect("a report");

  assert!(!empty.has_state(), "nothing is tuned yet: {empty:?}");
  assert_eq!((empty.files, empty.bytes, empty.written_unix_ms), (0, 0, None));
  assert_eq!(empty.digest, before, "the report's digest is the one a run records");

  let dir = tuning_dir(&settings);
  assert!(
    dir.starts_with(first.path()),
    "the tuning folder is inside the settings' folder"
  );
  fs::create_dir_all(dir.join("kernels")).expect("a folder");
  fs::write(dir.join("kernels/one.bin"), [1_u8, 2, 3]).expect("a tuning file");

  let after = compute.tuning_digest(&Cancel::new()).expect("a digest");
  assert_ne!(before, after);

  fs::write(dir.join("autotune.json"), b"{}").expect("a second tuning file");
  let both = compute.tuning_digest(&Cancel::new()).expect("a digest");
  let report = compute.tuning_report(&Cancel::new()).expect("a report");

  assert!(report.has_state());
  assert_eq!(report.folder, dir);
  assert_eq!((report.files, report.bytes), (2, 5));
  assert!(report.written_unix_ms.is_some_and(|ms| ms > 0), "{report:?}");
  assert_eq!(report.digest, both);
  assert_eq!(
    tuning_report(&settings, &Cancel::new()).expect("a report without a device"),
    report
  );

  let cancel = Cancel::new();
  cancel.cancel();
  assert!(matches!(
    compute.tuning_report(&cancel),
    Err(ComputeError::Store(the_store::StoreError::Cancelled))
  ));
  assert!(
    matches!(
      compute.tuning_digest(&cancel),
      Err(ComputeError::Store(the_store::StoreError::Cancelled))
    ),
    "a cancelled digest stops before it reads the files"
  );
  fs::remove_file(dir.join("autotune.json")).expect("the second file removed");
  assert_eq!(
    after,
    compute.tuning_digest(&Cancel::new()).expect("a digest"),
    "the same files, the same digest"
  );
}
