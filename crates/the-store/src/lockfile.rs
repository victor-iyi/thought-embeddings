//! Per-package dependency closures from a `Cargo.lock`.
//!
//! Compiled twice: by `build.rs`, which writes the closure table the library embeds, and by the library's unit tests.
//!
//! The flow is [`parse`] the lock, [`workspace_dev_only`] to learn which edges only tests use, then [`closures`] to
//! hash, for each workspace package, every package it can link. The result keys `producer!`, so an upgrade re-keys
//! only the crates that reach the upgraded package.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

/// Domain-separation context for a closure hash. Changing it re-keys every artifact a workspace producer made.
const CLOSURE_CONTEXT: &str = "thought-embeddings 2026-11 producer closure v1";

/// One `[[package]]` entry of a lock file.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct LockPackage {
  /// Package name.
  pub name: String,
  /// Exact version.
  pub version: String,
  /// Registry or git source; `None` for a path (workspace) package.
  pub source: Option<String>,
  /// Registry checksum, when the lock records one.
  pub checksum: Option<String>,
  /// Dependency specs as written: `name`, `name version` or `name version (source)`.
  pub dependencies: Vec<String>,
}

/// The string value of `field` in a `[[package]]` table, or `None` when it is absent or not a string.
///
/// # Arguments
///
/// * `table` - one `[[package]]` entry of the lock.
/// * `field` - the key to read, for example `source` or `checksum`.
fn text(table: &toml::Table, field: &str) -> Option<String> {
  table.get(field).and_then(toml::Value::as_str).map(str::to_owned)
}

/// Parses the `[[package]]` entries of a lock file, in file order; a lock without any yields an empty list.
///
/// # Arguments
///
/// * `lock` - the text of a `Cargo.lock` (any version that uses `[[package]]` tables).
///
/// # Errors
///
/// A message if the text is not TOML, or an entry is not a table or lacks a `name` or `version`.
pub fn parse(lock: &str) -> Result<Vec<LockPackage>, String> {
  let table: toml::Table = lock
    .parse()
    .map_err(|error| format!("Cargo.lock is not TOML: {error}"))?;

  let Some(entries) = table.get("package").and_then(toml::Value::as_array) else {
    return Ok(Vec::new());
  };

  let mut packages = Vec::with_capacity(entries.len());

  for entry in entries {
    let entry = entry.as_table().ok_or("a [[package]] entry is not a table")?;

    let (Some(name), Some(version)) = (text(entry, "name"), text(entry, "version")) else {
      return Err("a [[package]] entry lacks a name or version".to_owned());
    };

    let dependencies = entry
      .get("dependencies")
      .and_then(toml::Value::as_array)
      .map(|deps| deps.iter().filter_map(toml::Value::as_str).map(str::to_owned).collect())
      .unwrap_or_default();

    packages.push(LockPackage {
      name,
      version,
      source: text(entry, "source"),
      checksum: text(entry, "checksum"),
      dependencies,
    });
  }

  Ok(packages)
}

/// Resolves a dependency spec (`name`, `name version` or `name version (source)`) to one package's index.
///
/// # Arguments
///
/// * `spec` - one entry of a package's `dependencies` list, as the lock writes it.
/// * `by_name` - every package's indices in `packages`, grouped by name.
/// * `packages` - the parsed lock.
///
/// # Errors
///
/// A message if no package matches `spec`, or more than one does.
fn resolve(spec: &str, by_name: &HashMap<&str, Vec<usize>>, packages: &[LockPackage]) -> Result<usize, String> {
  let mut parts = spec.splitn(3, ' ');
  let name = parts.next().unwrap_or_default();
  let version = parts.next();
  let source = parts.next().map(|s| s.trim_start_matches('(').trim_end_matches(')'));

  let candidates: Vec<usize> = by_name
    .get(name)
    .into_iter()
    .flatten()
    .copied()
    .filter(|&index| version.is_none_or(|v| packages[index].version == v))
    .filter(|&index| source.is_none_or(|s| packages[index].source.as_deref() == Some(s)))
    .collect();

  match candidates.as_slice() {
    [index] => Ok(*index),
    [] => Err(format!("dependency {spec:?} names no package in Cargo.lock")),
    _ => Err(format!("dependency {spec:?} is ambiguous in Cargo.lock")),
  }
}

/// Each workspace member's dev-only dependencies, by member name: what its tests link but its library never does.
pub type DevOnly = BTreeMap<String, BTreeSet<String>>;

/// The dependency table names of one kind, in `[<kind>]` and every `[target.<cfg>.<kind>]`.
///
/// A renamed dependency is reported under the package name the lock uses.
///
/// # Arguments
///
/// * `manifest` - a parsed member `Cargo.toml`.
/// * `kind` - `dependencies`, `build-dependencies` or `dev-dependencies`.
fn dependency_names(manifest: &toml::Table, kind: &str) -> BTreeSet<String> {
  let targets = manifest
    .get("target")
    .and_then(toml::Value::as_table)
    .into_iter()
    .flat_map(|targets| targets.values())
    .filter_map(toml::Value::as_table);

  std::iter::once(manifest)
    .chain(targets)
    .filter_map(|table| table.get(kind).and_then(toml::Value::as_table))
    .flat_map(|deps| deps.iter())
    // A renamed dependency (`alias = { package = "real" }`) appears in the lock under its real name.
    .map(|(name, spec)| {
      spec
        .get("package")
        .and_then(toml::Value::as_str)
        .unwrap_or(name)
        .to_owned()
    })
    .collect()
}

/// A member manifest's package name and the dependencies it lists only as dev-dependencies.
///
/// A package listed both as a dev-dependency and as a normal or build dependency is linked, so it is not dev-only.
///
/// # Arguments
///
/// * `manifest` - the text of a workspace member's `Cargo.toml`.
///
/// # Errors
///
/// A message if the text is not TOML or has no `[package] name`.
pub fn dev_only_of(manifest: &str) -> Result<(String, BTreeSet<String>), String> {
  let table: toml::Table = manifest
    .parse()
    .map_err(|error| format!("a member Cargo.toml is not TOML: {error}"))?;

  let name = table
    .get("package")
    .and_then(|package| package.get("name"))
    .and_then(toml::Value::as_str)
    .ok_or("a member Cargo.toml has no package name")?
    .to_owned();

  let linked: BTreeSet<String> = dependency_names(&table, "dependencies")
    .into_iter()
    .chain(dependency_names(&table, "build-dependencies"))
    .collect();

  let dev = dependency_names(&table, "dev-dependencies")
    .into_iter()
    .filter(|name| !linked.contains(name))
    .collect();

  Ok((name, dev))
}

// Cargo resolves dev-dependencies only for workspace members, so dropping these edges there is exact: the lock does
// not record dependency kinds, but the members' manifests do.
/// Reads the workspace members under `root` and returns their dev-only dependencies and every manifest read.
///
/// Members are taken from `[workspace] members`, as plain paths or as `dir/*` (every subdirectory holding a
/// `Cargo.toml`). The manifests come back sorted, with the root manifest last, so `build.rs` can watch them all.
///
/// # Arguments
///
/// * `root` - the workspace root: the directory holding `Cargo.toml` and `Cargo.lock`.
///
/// # Errors
///
/// A message if a manifest cannot be read or parsed, a `dir/*` directory cannot be listed, or a member uses a glob
/// other than a trailing `/*`.
pub fn workspace_dev_only(root: &Path) -> Result<(DevOnly, Vec<PathBuf>), String> {
  let read = |path: &Path| std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()));
  let root_manifest = root.join("Cargo.toml");

  let table: toml::Table = read(&root_manifest)?
    .parse()
    .map_err(|error| format!("the workspace Cargo.toml is not TOML: {error}"))?;

  let members = table
    .get("workspace")
    .and_then(|workspace| workspace.get("members"))
    .and_then(toml::Value::as_array)
    .into_iter()
    .flatten()
    .filter_map(toml::Value::as_str);

  let mut manifests = Vec::new();

  for member in members {
    match member.strip_suffix("/*") {
      Some(parent) => {
        let dir = root.join(parent);
        let entries = std::fs::read_dir(&dir).map_err(|error| format!("{}: {error}", dir.display()))?;

        for entry in entries {
          let manifest = entry.map_err(|error| error.to_string())?.path().join("Cargo.toml");

          if manifest.is_file() {
            manifests.push(manifest);
          }
        }
      }
      None if member.contains(['*', '?', '[']) => return Err(format!("unsupported member glob {member:?}")),
      None => manifests.push(root.join(member).join("Cargo.toml")),
    }
  }

  manifests.sort();

  let mut dev_only = DevOnly::new();

  for manifest in &manifests {
    let (name, dev) = dev_only_of(&read(manifest)?)?;
    dev_only.insert(name, dev);
  }

  manifests.push(root_manifest);

  Ok((dev_only, manifests))
}

/// The lock's dependency graph, with each workspace member's dev-only edges removed.
///
/// # Arguments
///
/// * `packages` - the parsed lock; indices into it are the graph's nodes.
/// * `dev_only` - each member's dev-only dependency names, from [`workspace_dev_only`].
///
/// # Returns
///
/// For each package, in `packages` order, the indices of the packages it depends on.
///
/// # Errors
///
/// A message if a dependency spec does not resolve to exactly one package (see [`resolve`]).
fn graph(packages: &[LockPackage], dev_only: &DevOnly) -> Result<Vec<Vec<usize>>, String> {
  let mut by_name: HashMap<&str, Vec<usize>> = HashMap::new();

  for (index, package) in packages.iter().enumerate() {
    by_name.entry(package.name.as_str()).or_default().push(index);
  }

  let none = BTreeSet::new();
  let mut edges = Vec::with_capacity(packages.len());

  for package in packages {
    let skipped = match package.source {
      None => dev_only.get(&package.name).unwrap_or(&none),
      Some(_) => &none,
    };

    let mut resolved = Vec::with_capacity(package.dependencies.len());

    for spec in &package.dependencies {
      let index = resolve(spec, &by_name, packages)?;

      if !skipped.contains(&packages[index].name) {
        resolved.push(index);
      }
    }

    edges.push(resolved);
  }

  Ok(edges)
}

/// Indices of every package reachable from `root`, itself included.
///
/// # Arguments
///
/// * `edges` - the graph from [`graph`].
/// * `root` - the index to start from.
fn reach(edges: &[Vec<usize>], root: usize) -> BTreeSet<usize> {
  let mut seen = BTreeSet::new();
  let mut stack = vec![root];

  while let Some(index) = stack.pop() {
    if seen.insert(index) {
      stack.extend(edges[index].iter().copied());
    }
  }

  seen
}

/// The closure hash of every path (workspace) package: BLAKE3 over the sorted name, version, source and checksum of
/// each package it reaches through normal and build dependencies, itself included.
///
/// # Arguments
///
/// * `packages` - the parsed lock.
/// * `dev_only` - each member's dev-only dependency names; their edges are left out of the closure.
///
/// # Returns
///
/// 64-character hex hashes keyed by package name, for path packages only (those without a `source`).
///
/// # Errors
///
/// A message if a dependency spec does not resolve to exactly one package.
pub fn closures(packages: &[LockPackage], dev_only: &DevOnly) -> Result<BTreeMap<String, String>, String> {
  let edges = graph(packages, dev_only)?;
  let mut out = BTreeMap::new();

  for (root, package) in packages.iter().enumerate() {
    if package.source.is_some() {
      continue;
    }

    let mut reached: Vec<&LockPackage> = reach(&edges, root).into_iter().map(|index| &packages[index]).collect();
    reached.sort();

    let mut hasher = blake3::Hasher::new_derive_key(CLOSURE_CONTEXT);

    for dep in reached {
      for field in [
        dep.name.as_str(),
        dep.version.as_str(),
        dep.source.as_deref().unwrap_or("path"),
        dep.checksum.as_deref().unwrap_or(""),
      ] {
        hasher.update(&(field.len() as u64).to_le_bytes());
        hasher.update(field.as_bytes());
      }
    }

    out.insert(package.name.clone(), hasher.finalize().to_hex().to_string());
  }

  Ok(out)
}

#[cfg(test)]
mod tests {
  use super::*;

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

  type TestResult = Result<(), Box<dyn std::error::Error>>;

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
    let lock = format!(
      "{LOCK}\n[[package]]\nname = \"serde\"\nversion = \"1.0.0\"\nsource = \"git+https://example.com/serde\"\n"
    );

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
}
