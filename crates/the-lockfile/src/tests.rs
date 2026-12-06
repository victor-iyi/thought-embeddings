//! Unit tests of closure v2 and `closures.lock`: made-up locks, small workspaces cargo resolves for real, and the
//! workspace's own file.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::closure::{LockPackage, entry, parse, render};
use super::manifests::{CLOSURES_LOCK, Entry, Locked, WRITE_COMMAND, check, lock_hash, manifests, manifests_hash};

/// A test that fails with any error it meets.
type TestResult = Result<(), Box<dyn std::error::Error>>;

const LOCK: &str = r#"
version = 4

[[package]]
name = "app"
version = "0.1.0"
dependencies = ["lib", "serde 1.0.0"]

[[package]]
name = "lib"
version = "0.1.0"
dependencies = ["itoa"]

[[package]]
name = "itoa"
version = "1.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "aa"

[[package]]
name = "serde"
version = "1.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "bb"

[[package]]
name = "serde"
version = "2.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "cc"
"#;

/// What `cargo tree` prints for `app` of [`LOCK`]: `lib` and `itoa` through it, and `serde 1`.
const APP: &str = "app v0.1.0 (/w/app)\nlib v0.1.0 (/w/lib)\nitoa v1.0.0\nserde v1.0.0\n";

/// What `cargo tree` prints for `lib` of [`LOCK`].
const LIB: &str = "lib v0.1.0 (/w/lib)\nitoa v1.0.0\n";

/// The closure of `listing` against `lock`.
fn closure_of(listing: &str, lock: &str) -> Result<Entry, String> {
  entry(listing, &parse(lock)?)
}

/// The real workspace root: two levels above this crate.
fn workspace() -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn a_closure_lists_every_package_once_and_a_workspace_package_by_name() -> TestResult {
  let listing = format!("{APP}itoa v1.0.0 (*)\n");
  let app = closure_of(&listing, LOCK)?;

  assert_eq!(app.list, ["app", "itoa 1.0.0", "lib", "serde 1.0.0"]);
  assert_eq!(app.packages, 4);
  assert_eq!(app.hash.len(), 64);

  Ok(())
}

#[test]
fn an_upgrade_re_keys_only_the_packages_that_reach_it() -> TestResult {
  let (app, lib) = (closure_of(APP, LOCK)?, closure_of(LIB, LOCK)?);
  let serde = LOCK.replace("checksum = \"bb\"", "checksum = \"bd\"");

  assert_eq!(lib, closure_of(LIB, &serde)?, "lib does not reach serde");
  assert_ne!(app.hash, closure_of(APP, &serde)?.hash, "app compiles serde 1");

  let itoa = LOCK.replace("checksum = \"aa\"", "checksum = \"ab\"");

  assert_ne!(app.hash, closure_of(APP, &itoa)?.hash, "app reaches itoa through lib");
  assert_ne!(lib.hash, closure_of(LIB, &itoa)?.hash, "lib compiles itoa");

  Ok(())
}

#[test]
fn a_workspace_version_bump_re_keys_nothing() -> TestResult {
  let bumped = LOCK.replace(
    "name = \"lib\"\nversion = \"0.1.0\"",
    "name = \"lib\"\nversion = \"0.2.0\"",
  );
  let listing = APP.replace("lib v0.1.0", "lib v0.2.0");

  assert_ne!(bumped, LOCK, "the lock was edited");
  assert_eq!(closure_of(APP, LOCK)?, closure_of(&listing, &bumped)?);

  Ok(())
}

#[test]
fn a_tree_line_resolves_by_name_version_and_source() -> TestResult {
  let lock = format!(
    "{LOCK}\n[[package]]\nname = \"serde\"\nversion = \"1.0.0\"\nsource = \"git+https://example.com/serde#ab12\"\n\n\
     [[package]]\nname = \"serde\"\nversion = \"1.0.0\"\n"
  );

  let registry = closure_of("serde v1.0.0\n", &lock)?;
  let git = closure_of("serde v1.0.0 (https://example.com/serde#ab12)\n", &lock)?;
  let path = closure_of("serde v1.0.0 (/w/serde) (*)\n", &lock)?;
  let macro_line = closure_of("serde v1.0.0 (proc-macro)\n", &lock)?;

  assert_eq!(registry.list, ["serde 1.0.0"]);
  assert_eq!(git.list, ["serde 1.0.0 (git+https://example.com/serde#ab12)"]);
  assert_eq!(path.list, ["serde"]);
  assert_eq!(macro_line, registry, "a proc-macro marker is not a source");

  Ok(())
}

#[test]
fn a_path_proc_macro_is_left_out_and_a_registry_one_is_kept() -> TestResult {
  let lock = format!(
    "{LOCK}\n[[package]]\nname = \"derive\"\nversion = \"0.1.0\"\n\n[[package]]\nname = \"serde_derive\"\n\
     version = \"1.0.0\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\nchecksum = \"dd\"\n"
  );

  let registry = "serde_derive v1.0.0 (proc-macro)\n";
  let with = closure_of(
    &format!("{APP}derive v0.1.0 (/w/derive) (proc-macro)\n{registry}"),
    &lock,
  )?;

  assert_eq!(
    with,
    closure_of(&format!("{APP}{registry}"), &lock)?,
    "the path proc-macro adds nothing"
  );
  assert_eq!(
    with.list,
    ["app", "itoa 1.0.0", "lib", "serde 1.0.0", "serde_derive 1.0.0"]
  );

  // A path package that is not a proc-macro still counts.
  let plain = closure_of(&format!("{APP}derive v0.1.0 (/w/derive)\n"), &lock)?;
  assert!(plain.list.contains(&"derive".to_owned()));

  Ok(())
}

#[test]
fn a_line_that_names_no_lock_entry_is_an_error() {
  assert!(closure_of("missing v1.0.0\n", LOCK).is_err_and(|error| error.contains("not in Cargo.lock")));
  assert!(closure_of("itoa v9.9.9\n", LOCK).is_err());

  let twice = format!("{LOCK}\n[[package]]\nname = \"itoa\"\nversion = \"1.0.0\"\nsource = \"git+https://x/i\"\n");
  assert!(closure_of("itoa v1.0.0 (/somewhere)\n", &twice).is_err_and(|error| error.contains("not in Cargo.lock")));
}

#[test]
fn a_malformed_lock_is_an_error_and_an_empty_one_has_no_packages() -> TestResult {
  assert_eq!(parse("version = 4\n")?, []);

  let message = |text: &str| parse(text).err().unwrap_or_default();
  assert!(message("[[package").starts_with("Cargo.lock is not TOML"));
  assert!(message("package = [1]").contains("not a table"));
  assert!(message("[[package]]\nname = \"x\"").contains("lacks a name or version"));

  let parsed = parse("[[package]]\nname = \"x\"\nversion = \"1\"")?;

  assert_eq!(
    parsed,
    [LockPackage {
      name: "x".to_owned(),
      version: "1".to_owned(),
      source: None,
      checksum: None,
    }]
  );

  Ok(())
}

/// Writes a workspace under a temporary root: a root manifest with `members`, and one member per `(dir, manifest)`.
fn workspace_at(members: &str, crates: &[(&str, &str)]) -> Result<tempfile::TempDir, std::io::Error> {
  let root = tempfile::tempdir()?;

  std::fs::write(
    root.path().join("Cargo.toml"),
    format!("[workspace]\nresolver = \"3\"\nmembers = {members}\n"),
  )?;

  for (dir, manifest) in crates {
    std::fs::create_dir_all(root.path().join(dir).join("src"))?;
    std::fs::write(root.path().join(dir).join("Cargo.toml"), manifest)?;
    std::fs::write(root.path().join(dir).join("src/lib.rs"), "")?;
  }

  Ok(root)
}

#[test]
fn members_are_read_from_plain_paths_and_trailing_globs() -> TestResult {
  let member = |name: &str| format!("[package]\nname = \"{name}\"\n");
  let (one, two, tool) = (member("one"), member("two"), member("tool"));

  let root = workspace_at(
    r#"["crates/*", "tools/tool"]"#,
    &[
      ("crates/one", &one),
      ("crates/two", &two),
      ("tools/tool", &tool),
      ("crates/empty-dir/sub", ""),
    ],
  )?;

  let found = manifests(root.path())?;

  assert_eq!(
    found,
    [
      root.path().join("crates/one/Cargo.toml"),
      root.path().join("crates/two/Cargo.toml"),
      root.path().join("tools/tool/Cargo.toml"),
      root.path().join("Cargo.toml"),
    ],
    "a folder under the glob without a manifest is skipped, and the root manifest comes last"
  );

  Ok(())
}

#[test]
fn an_unsupported_glob_or_a_missing_workspace_is_an_error() -> TestResult {
  let glob = workspace_at(r#"["crates/the-*"]"#, &[])?;
  assert!(manifests(glob.path()).is_err_and(|error| error.contains("unsupported member glob")));

  let unlisted = workspace_at(r#"["absent/*"]"#, &[])?;
  assert!(manifests(unlisted.path()).is_err());

  let missing = workspace_at(r#"["crates/gone"]"#, &[])?;
  let listed = manifests(missing.path())?;
  assert!(manifests_hash(missing.path(), &listed).is_err_and(|error| error.contains("crates/gone")));

  assert!(manifests(&missing.path().join("nowhere")).is_err());

  Ok(())
}

/// A workspace with `closures.lock` written for its lock and manifests as they are: one member, `view`.
fn checked_workspace() -> Result<tempfile::TempDir, Box<dyn std::error::Error>> {
  let root = workspace_at(r#"["crates/*"]"#, &[("crates/view", "[package]\nname = \"view\"\n")])?;
  let lock = "version = 4\n\n[[package]]\nname = \"view\"\nversion = \"0.1.0\"\n";

  std::fs::write(root.path().join("Cargo.lock"), lock)?;

  let listed = manifests(root.path())?;

  let locked = Locked {
    lock: lock_hash(lock.as_bytes()),
    manifests: manifests_hash(root.path(), &listed)?,
    closures: BTreeMap::from([("view".to_owned(), closure_of("view v0.1.0 (/w/view)\n", lock)?)]),
  };

  std::fs::write(root.path().join(CLOSURES_LOCK), render(&locked))?;

  Ok(root)
}

#[test]
fn a_stale_closures_lock_stops_the_build() -> TestResult {
  let root = checked_workspace()?;
  let (locked, watched) = check(root.path())?;

  assert_eq!(locked.closures.keys().collect::<Vec<_>>(), ["view"]);
  assert_eq!(watched.len(), 2, "the member's manifest and the root's");

  // A new lock under the file written for the old one.
  let lock = root.path().join("Cargo.lock");
  std::fs::write(&lock, std::fs::read_to_string(&lock)? + "\n")?;

  let error = check(root.path()).err().unwrap_or_default();
  assert!(error.contains("Cargo.lock changed"), "{error}");
  assert!(error.contains(WRITE_COMMAND), "{error}");

  // A doctored `lock` line is the same mismatch.
  let fresh = checked_workspace()?;
  let path = fresh.path().join(CLOSURES_LOCK);
  let text = std::fs::read_to_string(&path)?;
  let line = text
    .lines()
    .find(|line| line.starts_with("lock = "))
    .ok_or("no lock line")?;
  std::fs::write(&path, text.replace(line, &format!("lock = \"{}\"", "0".repeat(64))))?;

  assert!(check(fresh.path()).is_err_and(|error| error.contains("Cargo.lock changed")));

  // So is a missing file, or a damaged one.
  std::fs::remove_file(&path)?;
  assert!(check(fresh.path()).is_err_and(|error| error.contains(WRITE_COMMAND)));

  std::fs::write(&path, text.replace("packages = 1", "packages = 2"))?;
  assert!(check(fresh.path()).is_err_and(|error| error.contains("damaged")));

  // However the file is damaged, the message is one line (cargo shows the first line of a build error) and names
  // the command: what a merge conflict leaves, a `lock` line that is no hash, and no `lock` line at all.
  let conflict = format!("<<<<<<< ours\n{text}=======\n{text}>>>>>>> theirs\n");
  let no_hash = text.replace(line, "lock = \"zz\"");
  let no_line = text.replace(line, "");

  for (damaged, says) in [
    (text.replace("packages = 1", "packages = 2"), "damaged"),
    (conflict, "is not TOML: line 1"),
    (no_hash, "must be 64 hex characters"),
    (no_line, "has no string `lock`"),
  ] {
    std::fs::write(&path, damaged)?;
    let error = check(fresh.path()).err().unwrap_or_default();

    assert!(error.contains(says), "{says}: {error}");
    assert!(error.contains(WRITE_COMMAND), "{says}: {error}");
    assert_eq!(error.lines().count(), 1, "{says}: {error}");
  }

  Ok(())
}

#[test]
fn a_manifest_change_without_a_lock_change_stops_the_build() -> TestResult {
  let root = checked_workspace()?;
  let manifest = root.path().join("crates/view/Cargo.toml");

  // A feature turned on in a manifest can change a closure while the lock stays as it was.
  std::fs::write(
    &manifest,
    std::fs::read_to_string(&manifest)? + "\n[features]\nfast = []\n",
  )?;

  let error = check(root.path()).err().unwrap_or_default();
  assert!(error.contains("a workspace manifest changed"), "{error}");
  assert!(error.contains(WRITE_COMMAND), "{error}");

  // A doctored `manifests` line is the same mismatch.
  let fresh = checked_workspace()?;
  let path = fresh.path().join(CLOSURES_LOCK);
  let text = std::fs::read_to_string(&path)?;
  let line = text
    .lines()
    .find(|line| line.starts_with("manifests = "))
    .ok_or("no manifests line")?;
  std::fs::write(
    &path,
    text.replace(line, &format!("manifests = \"{}\"", "f".repeat(64))),
  )?;

  assert!(check(fresh.path()).is_err_and(|error| error.contains("a workspace manifest changed")));

  Ok(())
}

mod resolved;
