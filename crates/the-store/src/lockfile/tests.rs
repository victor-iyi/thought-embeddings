//! Unit tests of the lock parser and the closures, on a small made-up lock and on the workspace's real one.

use super::*;
use crate::testing::TestResult;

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

fn closures_of(lock: &str) -> Result<BTreeMap<String, String>, String> {
  closures(&parse(lock)?, &DevOnly::new())
}

/// The real workspace root: two levels above this crate.
fn workspace() -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn only_workspace_packages_get_a_closure() -> TestResult {
  let table = closures_of(LOCK)?;
  assert_eq!(table.keys().collect::<Vec<_>>(), ["app", "lib"]);
  assert_ne!(table["app"], table["lib"]);

  Ok(())
}

#[test]
fn an_upgrade_re_keys_only_the_packages_that_reach_it() -> TestResult {
  let before = closures_of(LOCK)?;
  let after = closures_of(&LOCK.replace("checksum = \"bb\"", "checksum = \"bd\""))?;

  assert_eq!(before["lib"], after["lib"], "lib does not depend on serde");
  assert_ne!(before["app"], after["app"], "app depends on serde 1");

  let transitive = closures_of(&LOCK.replace("checksum = \"aa\"", "checksum = \"ab\""))?;
  assert_ne!(before["app"], transitive["app"], "app reaches itoa through lib");
  assert_ne!(before["lib"], transitive["lib"], "lib depends on itoa");

  Ok(())
}

#[test]
fn naming_a_package_it_already_reaches_as_a_direct_dependency_leaves_a_closure_alone() -> TestResult {
  let before = closures_of(LOCK)?;

  // `app` reaches `itoa` through `lib`; now it also names it itself.
  let direct = LOCK.replace(
    r#"dependencies = ["lib", "serde 1.0.0"]"#,
    r#"dependencies = ["itoa", "lib", "serde 1.0.0"]"#,
  );

  assert_ne!(direct, LOCK, "the lock was edited");
  assert_eq!(closures_of(&direct)?, before, "the same packages are reached");

  // A package it did not reach before is another matter.
  let wider = LOCK.replace(
    r#"dependencies = ["itoa"]"#,
    r#"dependencies = ["itoa", "serde 2.0.0"]"#,
  );
  let after = closures_of(&wider)?;

  assert_ne!(after["lib"], before["lib"]);
  assert_ne!(after["app"], before["app"]);

  Ok(())
}

#[test]
fn an_unresolvable_dependency_is_an_error() {
  let broken = LOCK.replace("[\"itoa\"]", "[\"missing\"]");
  assert!(closures_of(&broken).is_err());

  let ambiguous = LOCK.replace("\"serde 1.0.0\"", "\"serde\"");
  assert!(closures_of(&ambiguous).is_err());
}

#[test]
fn the_real_lock_resolves_every_workspace_package() -> TestResult {
  let lock = std::fs::read_to_string(workspace().join("Cargo.lock"))?;
  let (dev_only, _) = workspace_dev_only(&workspace())?;
  let table = closures(&parse(&lock)?, &dev_only)?;

  assert!(table.contains_key("the-store"));
  assert!(table.contains_key("the-cli"));
  assert_ne!(table["the-store"], table["the-cli"]);

  Ok(())
}

#[test]
fn a_dev_only_upgrade_leaves_the_closure_alone_and_a_normal_one_does_not() -> TestResult {
  // `lib` links `itoa`; its tests alone use `serde 2`, and `app` links `serde 1`.
  let lock = LOCK.replace(
    "dependencies = [\"itoa\"]",
    "dependencies = [\"itoa\", \"serde 2.0.0\"]",
  );

  let dev_only = DevOnly::from([("lib".to_owned(), BTreeSet::from(["serde".to_owned()]))]);
  let before = closures(&parse(&lock)?, &dev_only)?;

  let dev_bump = closures(
    &parse(&lock.replace("checksum = \"cc\"", "checksum = \"cd\""))?,
    &dev_only,
  )?;

  assert_eq!(before, dev_bump, "a test-only upgrade re-keys nothing");

  let normal_bump = closures(
    &parse(&lock.replace("checksum = \"aa\"", "checksum = \"ab\""))?,
    &dev_only,
  )?;

  assert_ne!(before["lib"], normal_bump["lib"]);

  // Without the dev-only list the same bump would re-key `lib`.
  let naive = closures(&parse(&lock)?, &DevOnly::new())?;

  let naive_bump = closures(
    &parse(&lock.replace("checksum = \"cc\"", "checksum = \"cd\""))?,
    &DevOnly::new(),
  )?;

  assert_ne!(naive["lib"], naive_bump["lib"]);

  Ok(())
}

#[test]
fn dev_only_names_skip_linked_ones_and_follow_renames_and_targets() -> TestResult {
  let (name, dev) = dev_only_of(
    r#"
[package]
name = "member"

[dependencies]
serde = "1"

[build-dependencies]
cc = "1"

[dev-dependencies]
serde = "1"
cc = "1"
fast = { package = "fastrand", version = "2" }

[target.'cfg(unix)'.dev-dependencies]
rustix = "1"

[target.'cfg(unix)'.dependencies]
libc = "0.2"

[target.'cfg(windows)'.dev-dependencies]
libc = "0.2"
"#,
  )?;

  assert_eq!(name, "member");
  assert_eq!(dev.into_iter().collect::<Vec<_>>(), ["fastrand", "rustix"]);

  Ok(())
}

#[test]
fn the_real_ingest_closure_reaches_what_it_links_but_not_its_test_tools() -> TestResult {
  let packages = parse(&std::fs::read_to_string(workspace().join("Cargo.lock"))?)?;
  let (dev_only, manifests) = workspace_dev_only(&workspace())?;

  assert!(
    manifests
      .iter()
      .any(|path| path.ends_with("crates/the-ingest/Cargo.toml"))
  );

  let edges = graph(&packages, &dev_only)?;

  let root = packages
    .iter()
    .position(|package| package.name == "the-ingest")
    .ok_or("no the-ingest in the lock")?;

  let reached: BTreeSet<&str> = reach(&edges, root)
    .into_iter()
    .map(|index| packages[index].name.as_str())
    .collect();

  assert!(reached.contains("blake3") && reached.contains("the-store"));
  assert!(!reached.contains("proptest"), "a dev-dependency of the-ingest");

  assert!(
    !reached.contains("tempfile"),
    "a dev-dependency of the-ingest and the-store"
  );

  // A dataset's artifacts are keyed on its adapter crate's closure, which must not reach the engine's download or
  // progress stack: an upgrade there would otherwise re-parse every source.
  let data = packages
    .iter()
    .position(|package| package.name == "the-data")
    .ok_or("no the-data in the lock")?;

  let reached: BTreeSet<&str> = reach(&edges, data)
    .into_iter()
    .map(|index| packages[index].name.as_str())
    .collect();

  assert!(reached.contains("the-adapter") && reached.contains("flate2"));

  for engine_only in ["the-ingest", "ureq", "sha2", "tracing-indicatif", "rustls"] {
    assert!(!reached.contains(engine_only), "the-data reaches {engine_only}");
  }

  Ok(())
}

// Views and adapter artifacts are keyed on different closures. Kept disjoint beyond the IR and the store they both
// read, a view-only dependency (DSP, resampling) never re-parses a dataset, and an adapter or engine upgrade never
// recomputes a view. The set check covers dependencies not yet added, without naming them.
#[test]
fn the_real_view_closure_shares_nothing_with_the_adapters_beyond_the_ir_and_the_store() -> TestResult {
  let packages = parse(&std::fs::read_to_string(workspace().join("Cargo.lock"))?)?;
  let (dev_only, _) = workspace_dev_only(&workspace())?;
  let edges = graph(&packages, &dev_only)?;

  let reach_of = |name: &str| -> Result<BTreeSet<&str>, String> {
    let root = packages
      .iter()
      .position(|package| package.name == name)
      .ok_or(format!("no {name} in the lock"))?;

    Ok(
      reach(&edges, root)
        .into_iter()
        .map(|index| packages[index].name.as_str())
        .collect(),
    )
  };

  let (view, data) = (reach_of("the-view")?, reach_of("the-data")?);
  let shared: BTreeSet<&str> = reach_of("the-ir")?.union(&reach_of("the-store")?).copied().collect();

  assert!(view.contains("the-ir") && view.contains("the-store"));

  for upstream in ["the-data", "the-adapter", "the-ingest", "flate2", "ureq", "rustls"] {
    assert!(!view.contains(upstream), "the-view reaches {upstream}");
  }

  assert!(!data.contains("the-view"), "the-data reaches the-view");

  let view_only: BTreeSet<&str> = view.difference(&shared).copied().collect();
  let overlap: Vec<&&str> = view_only.intersection(&data).collect();

  assert!(
    overlap.is_empty(),
    "the-view and the-data both reach {overlap:?} beyond the IR and the store"
  );

  Ok(())
}

#[test]
fn a_malformed_lock_is_an_error_and_an_empty_one_has_no_packages() -> TestResult {
  assert_eq!(parse("version = 4\n")?, []);

  let message = |text: &str| parse(text).err().unwrap_or_default();
  assert!(message("[[package").starts_with("Cargo.lock is not TOML"));
  assert!(message("package = [1]").contains("not a table"));
  assert!(message("[[package]]\nname = \"x\"").contains("lacks a name or version"));

  let parsed = parse("[[package]]\nname = \"x\"\nversion = \"1\"\ndependencies = [\"y\", 3]")?;
  assert_eq!(parsed[0].dependencies, ["y"], "a non-string dependency is skipped");

  assert_eq!(
    (parsed[0].source.as_deref(), parsed[0].checksum.as_deref()),
    (None, None)
  );

  Ok(())
}

#[test]
fn a_dependency_resolves_by_name_version_and_source() -> TestResult {
  let lock =
    format!("{LOCK}\n[[package]]\nname = \"serde\"\nversion = \"1.0.0\"\nsource = \"git+https://example.com/serde\"\n");

  let packages = parse(&lock)?;
  let mut by_name: HashMap<&str, Vec<usize>> = HashMap::new();

  for (index, package) in packages.iter().enumerate() {
    by_name.entry(package.name.as_str()).or_default().push(index);
  }

  let git = resolve("serde 1.0.0 (git+https://example.com/serde)", &by_name, &packages)?;
  assert_eq!(packages[git].source.as_deref(), Some("git+https://example.com/serde"));

  assert!(
    resolve("serde 1.0.0", &by_name, &packages).is_err(),
    "two sources share 1.0.0"
  );

  assert_eq!(packages[resolve("serde 2.0.0", &by_name, &packages)?].version, "2.0.0");

  Ok(())
}

/// Writes a workspace under a temporary root: a root manifest with `members`, and one member per `(dir, manifest)`.
fn workspace_at(members: &str, crates: &[(&str, &str)]) -> Result<tempfile::TempDir, std::io::Error> {
  let root = tempfile::tempdir()?;

  std::fs::write(
    root.path().join("Cargo.toml"),
    format!("[workspace]\nmembers = {members}\n"),
  )?;

  for (dir, manifest) in crates {
    std::fs::create_dir_all(root.path().join(dir))?;
    std::fs::write(root.path().join(dir).join("Cargo.toml"), manifest)?;
  }

  Ok(root)
}

#[test]
fn members_are_read_from_plain_paths_and_trailing_globs() -> TestResult {
  let member = |name: &str| format!("[package]\nname = \"{name}\"\n[dev-dependencies]\nproptest = \"1\"\n");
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

  // A directory under the glob without a manifest is skipped.
  std::fs::remove_file(root.path().join("crates/empty-dir/sub/Cargo.toml"))?;

  let (dev_only, manifests) = workspace_dev_only(root.path())?;
  assert_eq!(dev_only.keys().collect::<Vec<_>>(), ["one", "tool", "two"]);
  assert!(dev_only.values().all(|dev| dev.contains("proptest")));
  assert_eq!(manifests.len(), 4);

  assert_eq!(
    manifests.last(),
    Some(&root.path().join("Cargo.toml")),
    "the root manifest comes last"
  );

  Ok(())
}

#[test]
fn an_unsupported_glob_or_a_missing_member_is_an_error() -> TestResult {
  let glob = workspace_at(r#"["crates/the-*"]"#, &[])?;
  assert!(workspace_dev_only(glob.path()).is_err_and(|error| error.contains("unsupported member glob")));

  let missing = workspace_at(r#"["crates/gone"]"#, &[])?;
  assert!(workspace_dev_only(missing.path()).is_err_and(|error| error.contains("crates/gone")));

  let nameless = workspace_at(r#"["crates/x"]"#, &[("crates/x", "[package]\n")])?;
  assert!(workspace_dev_only(nameless.path()).is_err_and(|error| error.contains("no package name")));

  let unlisted = workspace_at(r#"["absent/*"]"#, &[])?;
  assert!(workspace_dev_only(unlisted.path()).is_err());

  Ok(())
}
