//! Closure v2: a workspace package's closure is what that package alone compiles, on every target.
//!
//! For each workspace package, `cargo tree --target all` lists the packages its own default features compile through
//! normal and build edges; each row is joined with `Cargo.lock` for its source and checksum and the sorted rows are
//! hashed. A path proc-macro package is left out, its dependencies kept. A feature another workspace crate turns on
//! never enters, and the answer is the same on every machine. Compiled by testguard, which writes `closures.lock`,
//! and by the store's tests; the build script only reads the file.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use rayon::prelude::*;

use super::manifests::{self, Entry, Locked, WRITE_COMMAND};

/// Domain-separation context for a closure hash. Changing it re-keys every artifact a workspace producer made.
pub const CLOSURE_CONTEXT: &str = "thought-embeddings 2026-11 closure v2";

/// The source `Cargo.lock` records for a crates.io package; the closure's list leaves it out.
const CRATES_IO: &str = "registry+https://github.com/rust-lang/crates.io-index";

/// How `cargo tree` marks a package whose library is a proc-macro.
const PROC_MACRO: &str = "(proc-macro)";

/// The command that downloads every crate the lock names, for every platform.
pub const FETCH_COMMAND: &str = "cargo fetch --locked";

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
}

impl LockPackage {
  /// How the closure's list names it: `name` for a path package, `name version` from crates.io, and
  /// `name version (source)` from anywhere else.
  #[must_use]
  pub fn row(&self) -> String {
    match self.source.as_deref() {
      None => self.name.clone(),
      Some(CRATES_IO) => format!("{} {}", self.name, self.version),
      Some(source) => format!("{} {} ({source})", self.name, self.version),
    }
  }

  /// The fields a closure hashes: name, version, source and checksum. A path package contributes its name alone, so a
  /// workspace version bump re-keys nothing.
  fn fields(&self) -> [&str; 4] {
    match &self.source {
      None => [self.name.as_str(), "", "path", ""],
      Some(source) => [
        self.name.as_str(),
        self.version.as_str(),
        source.as_str(),
        self.checksum.as_deref().unwrap_or(""),
      ],
    }
  }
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

    packages.push(LockPackage {
      name,
      version,
      source: text(entry, "source"),
      checksum: text(entry, "checksum"),
    });
  }

  Ok(packages)
}

/// The part of a source a `cargo tree` line shows: the URL, without the `registry+` or `git+` kind or a `#` revision.
fn shown(source: &str) -> &str {
  let url = source.split_once('+').map_or(source, |(_, url)| url);

  url.split(['#', '?']).next().unwrap_or(url)
}

/// The lock entry one line of `cargo tree --prefix none --format "{p}"` names.
///
/// A line is `name vVERSION`, then the source in parentheses unless it is crates.io, then `(proc-macro)` or `(*)`.
///
/// # Errors
///
/// A message if the line names no lock entry, or more than one.
fn locate<'lock>(line: &str, lock: &'lock [LockPackage]) -> Result<&'lock LockPackage, String> {
  let mut parts = line.splitn(3, ' ');
  let name = parts.next().unwrap_or_default();
  let version = parts.next().unwrap_or_default().trim_start_matches('v');

  let rest = parts
    .next()
    .unwrap_or_default()
    .replace(" (*)", "")
    .replace(PROC_MACRO, "");

  let rest = rest.trim();

  let candidates: Vec<&LockPackage> = lock
    .iter()
    .filter(|package| package.name == name && package.version == version)
    .collect();

  let chosen: Vec<&LockPackage> = match candidates.as_slice() {
    [only] => vec![*only],
    _ => candidates
      .into_iter()
      .filter(|package| match package.source.as_deref() {
        // A path package shows its folder; crates.io shows nothing.
        None => !rest.is_empty() && !rest.contains("://") && !rest.starts_with("(registry"),
        Some(CRATES_IO) => rest.is_empty(),
        Some(source) => rest.contains(shown(source)),
      })
      .collect(),
  };

  match chosen.as_slice() {
    [package] => Ok(package),
    [] => Err(format!("`cargo tree` names {line:?}, which is not in Cargo.lock")),
    _ => Err(format!("`cargo tree` names {line:?}, which is ambiguous in Cargo.lock")),
  }
}

/// The closure of the packages one `cargo tree` listing names, joined with the lock.
///
/// `listing` is the standard output of `cargo tree --prefix none --format "{p}"`; repeated lines count once, and a
/// path package marked `(proc-macro)` is left out. The hash is BLAKE3 ([`CLOSURE_CONTEXT`]) over the sorted,
/// length-prefixed fields of each package.
///
/// # Errors
///
/// A message if a line names no lock entry, or more than one.
pub fn entry(listing: &str, lock: &[LockPackage]) -> Result<Entry, String> {
  let mut rows: Vec<[&str; 4]> = Vec::new();
  let mut list = Vec::new();

  for line in listing.lines().map(str::trim) {
    // Only a package line starts with a letter: nothing else is printed under `--prefix none`, but a section header
    // (`[build-dependencies]`) would be skipped, not misread.
    if !line.starts_with(|first: char| first.is_ascii_alphanumeric()) {
      continue;
    }

    let package = locate(line, lock)?;

    // A path package that is a proc-macro (`the-macros`) has no source or checksum, so it would add only its name.
    // What it contributes to a build is the code it expands to, and that code is the consumer's own source, which no
    // closure hashes; keying on it would re-key every artifact of every crate that starts using a derive. Its own
    // dependencies (`syn`, say) still enter through the lines below it.
    if package.source.is_none() && line.contains(PROC_MACRO) {
      continue;
    }

    rows.push(package.fields());
    list.push(package.row());
  }

  rows.sort_unstable();
  rows.dedup();
  list.sort_unstable();
  list.dedup();

  let mut hasher = blake3::Hasher::new_derive_key(CLOSURE_CONTEXT);

  for field in rows.iter().flatten() {
    hasher.update(&(field.len() as u64).to_le_bytes());
    hasher.update(field.as_bytes());
  }

  Ok(Entry {
    packages: list.len(),
    hash: hasher.finalize().to_hex().to_string(),
    list,
  })
}

/// What `cargo tree` prints for `package` of the workspace at `root`: its normal and build dependencies on every
/// target, with its default features, from the lock as it is and cargo's cache alone.
///
/// # Errors
///
/// A message if cargo cannot start or fails. When a crate is missing from cargo's cache the message ends with
/// [`FETCH_COMMAND`] on a line of its own.
pub fn tree(cargo: &OsStr, root: &Path, package: &str) -> Result<String, String> {
  let output = Command::new(cargo)
    .args(["tree", "--locked", "--offline", "--package", package])
    .args(["--edges", "normal,build", "--target", "all"])
    .args(["--prefix", "none", "--format", "{p}", "--color", "never"])
    .current_dir(root)
    .output()
    .map_err(|error| format!("cannot start {}: {error}", cargo.to_string_lossy()))?;

  let stderr = String::from_utf8_lossy(&output.stderr);

  if !output.status.success() {
    if stderr.contains("--offline") || stderr.contains("failed to download") {
      return Err(format!(
        "`cargo tree` for {package} needs a crate that is not in cargo's cache:\n{stderr}\nDownload every crate of \
         the lock, then run `{WRITE_COMMAND}` again:\n{FETCH_COMMAND}"
      ));
    }

    return Err(format!("`cargo tree` for {package} failed:\n{stderr}"));
  }

  String::from_utf8(output.stdout).map_err(|error| format!("`cargo tree` for {package} printed non-UTF-8: {error}"))
}

/// The package name a manifest declares, or `None` for a virtual manifest.
///
/// # Errors
///
/// A message if the manifest cannot be read or is not TOML.
fn package_name(manifest: &Path) -> Result<Option<String>, String> {
  let text = std::fs::read_to_string(manifest).map_err(|error| format!("{}: {error}", manifest.display()))?;

  let table: toml::Table = text
    .parse()
    .map_err(|error| format!("{} is not TOML: {error}", manifest.display()))?;

  Ok(
    table
      .get("package")
      .and_then(|package| package.get("name"))
      .and_then(toml::Value::as_str)
      .map(str::to_owned),
  )
}

/// Computes `closures.lock` afresh for the workspace at `root`, running `cargo` (a path or a name on `PATH`).
///
/// One `cargo tree` per workspace package, run side by side on rayon's pool; the result does not depend on their
/// order.
///
/// # Errors
///
/// A message if a manifest or `Cargo.lock` cannot be read, `cargo tree` fails for a package, or a package it lists
/// is not in the lock.
pub fn fresh(cargo: &OsStr, root: &Path) -> Result<Locked, String> {
  let manifests = manifests::manifests(root)?;
  let lock_path = root.join("Cargo.lock");
  let lock_bytes = std::fs::read(&lock_path).map_err(|error| format!("{}: {error}", lock_path.display()))?;
  let lock_text = String::from_utf8(lock_bytes).map_err(|error| format!("Cargo.lock is not UTF-8: {error}"))?;
  let lock = parse(&lock_text)?;

  let mut names = Vec::new();

  // Sequential: a few dozen small manifests, each read in less time than a task dispatch costs.
  for manifest in &manifests {
    names.extend(package_name(manifest)?);
  }

  let closures = names
    .par_iter()
    .map(|name| Ok((name.clone(), entry(&tree(cargo, root, name)?, &lock)?)))
    .collect::<Result<BTreeMap<String, Entry>, String>>()?;

  Ok(Locked {
    lock: manifests::lock_hash(lock_text.as_bytes()),
    manifests: manifests::manifests_hash(root, &manifests)?,
    closures,
  })
}

/// A string as a TOML basic string.
fn quoted(text: &str) -> String {
  format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\""))
}

/// The text of `closures.lock` for `locked`: the two fingerprints, then one table per package, sorted by name.
#[must_use]
pub fn render(locked: &Locked) -> String {
  let mut out = format!(
    "# Written by `{WRITE_COMMAND}`. Never edited by hand.\nlock = {}\nmanifests = {}\n",
    quoted(&locked.lock),
    quoted(&locked.manifests)
  );

  for (name, entry) in &locked.closures {
    // Writing to a `String` cannot fail.
    let _ = write!(
      out,
      "\n[closure.{name}]\npackages = {}\nhash = {}\nlist = [\n",
      entry.packages,
      quoted(&entry.hash)
    );

    for row in &entry.list {
      let _ = writeln!(out, "  {},", quoted(row));
    }

    out.push_str("]\n");
  }

  out
}
