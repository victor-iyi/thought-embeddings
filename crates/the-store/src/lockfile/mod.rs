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

/// The string value of `field` (`source`, say) in a `[[package]]` table; `None` when it is absent or not a string.
fn text(table: &toml::Table, field: &str) -> Option<String> {
  table.get(field).and_then(toml::Value::as_str).map(str::to_owned)
}

/// Parses the `[[package]]` entries of a lock file, in file order; a lock without any yields an empty list.
///
/// `lock` is the text of a `Cargo.lock`, of any version that uses `[[package]]` tables.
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
/// `spec` is one entry of a package's `dependencies` list, as the lock writes it. `by_name` holds every package's
/// index in `packages` (the parsed lock), grouped by name.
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
/// `manifest` is a parsed member `Cargo.toml`; `kind` is `dependencies`, `build-dependencies` or
/// `dev-dependencies`. A renamed dependency is reported under the package name the lock uses.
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
/// `manifest` is the text of a workspace member's `Cargo.toml`. A package listed both as a dev-dependency and as a
/// normal or build dependency is linked, so it is not dev-only.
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
/// `root` is the workspace root: the directory holding `Cargo.toml` and `Cargo.lock`. Members are taken from
/// `[workspace] members`, as plain paths or as `dir/*` (every subdirectory holding a `Cargo.toml`). The manifests
/// come back sorted, with the root manifest last, so the build script can watch them all.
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
/// The nodes are indices into `packages`, the parsed lock. The result lists, for each package in `packages` order,
/// the indices of the packages it depends on. `dev_only` comes from [`workspace_dev_only`].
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

/// Indices of every package reachable from `root` through `edges` (from [`graph`]), `root` included.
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

/// The closure hash of every path (workspace) package, as 64 hex characters keyed by package name.
///
/// A closure is BLAKE3 over the sorted name, version, source and checksum of each package the package reaches
/// through normal and build dependencies, itself included. The edges named in `dev_only` are left out. Only path
/// packages (those without a `source`) get a closure.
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
mod tests;
