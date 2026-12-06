//! The helper crate stays aligned with the repository: its lint table is the root's, every dependency it shares with
//! the root's `[workspace.dependencies]` is required exactly as the root requires it.

use std::path::{Path, PathBuf};

/// The helper crate's folder.
fn crate_dir() -> &'static Path {
  Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// The repository workspace: three folders up from the crate (`notebooks/rust/the-notebook`).
fn root() -> PathBuf {
  crate_dir().join("../../..")
}

/// The file `path` as text.
fn read(path: &Path) -> Result<String, String> {
  std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))
}

/// The `[workspace.lints]` table of the manifest at `path`.
fn lints(path: &Path) -> Result<toml::Value, String> {
  let manifest: toml::Table = read(path)?
    .parse()
    .map_err(|error| format!("{}: {error}", path.display()))?;

  manifest
    .get("workspace")
    .and_then(|workspace| workspace.get("lints"))
    .cloned()
    .ok_or_else(|| format!("{} has no [workspace.lints]", path.display()))
}

#[test]
fn the_lint_table_is_the_root_workspaces() -> Result<(), String> {
  let ours = lints(&crate_dir().join("Cargo.toml"))?;
  let theirs = lints(&root().join("Cargo.toml"))?;

  assert_eq!(
    ours, theirs,
    "the helper's [workspace.lints] differs from the repository's: copy the root table into notebooks/rust/the-notebook/Cargo.toml"
  );

  Ok(())
}

/// The manifest at `path` as a table.
fn table(path: &Path) -> Result<toml::Table, String> {
  read(path)?
    .parse()
    .map_err(|error| format!("{}: {error}", path.display()))
}

/// A dependency requirement in table form: a bare version string becomes `{ version = ... }`.
fn requirement(value: &toml::Value) -> toml::Value {
  match value {
    toml::Value::String(version) => {
      let mut table = toml::Table::new();
      table.insert("version".to_owned(), toml::Value::String(version.clone()));

      toml::Value::Table(table)
    }
    other => other.clone(),
  }
}

// The helper is its own workspace, so it cannot inherit the root's requirements; it repeats them, and this keeps the
// copies equal (version, features and default features alike).
#[test]
fn every_dependency_shared_with_the_root_is_required_as_the_root_requires_it() -> Result<(), String> {
  let ours = table(&crate_dir().join("Cargo.toml"))?;
  let root = table(&root().join("Cargo.toml"))?;
  let theirs = root
    .get("workspace")
    .and_then(|workspace| workspace.get("dependencies"))
    .and_then(toml::Value::as_table)
    .ok_or("the root manifest has no [workspace.dependencies]")?;
  let mut shared = 0;
  let mut differ = Vec::new();

  for section in ["dependencies", "dev-dependencies"] {
    let Some(deps) = ours.get(section).and_then(toml::Value::as_table) else {
      continue;
    };

    for (name, value) in deps {
      let Some(root_value) = theirs.get(name) else {
        continue;
      };

      // A path dependency on a repository crate names its folder relative to each manifest, so only the rest is
      // compared.
      if root_value.get("path").is_some() {
        continue;
      }

      shared += 1;

      if requirement(value) != requirement(root_value) {
        differ.push(format!("[{section}] {name}: ours {value}, the root's {root_value}"));
      }
    }
  }

  assert!(shared > 0, "no shared dependency was compared");
  assert!(
    differ.is_empty(),
    "the helper requires these differently from the root's [workspace.dependencies]; copy the root's:\n  {}",
    differ.join("\n  ")
  );

  Ok(())
}
