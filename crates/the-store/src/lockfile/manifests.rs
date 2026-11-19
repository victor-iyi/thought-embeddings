//! The two fingerprints `closures.lock` is checked against, the file's reader, and the check that stops a stale build.
//!
//! One file, compiled by the store's build script, by testguard and by the store's tests, so the hashes the check
//! compares cannot drift between them. It reads files and never starts cargo.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The file at the workspace root that holds each workspace package's closure.
pub const CLOSURES_LOCK: &str = "closures.lock";

/// The command that writes `closures.lock` again.
pub const WRITE_COMMAND: &str = "cargo run -p the-testguard -- closures";

/// Domain separation for the manifests fingerprint.
const MANIFESTS_CONTEXT: &str = "thought-embeddings 2026-11 manifests v1";

/// One package's closure, as `closures.lock` records it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
  /// How many packages the closure holds, the package itself included.
  pub packages: usize,
  /// The closure hash, 64 hex characters: what `producer!` keys by.
  pub hash: String,
  /// The packages, sorted: `name` for a workspace package, `name version` or `name version (source)` otherwise.
  pub list: Vec<String>,
}

impl Entry {
  /// Whether the entry is whole: a hash of 64 hex characters, and a count equal to the length of the list.
  fn is_whole(&self) -> bool {
    is_hash(&self.hash) && self.packages == self.list.len()
  }
}

/// The whole of `closures.lock`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Locked {
  /// BLAKE3 of `Cargo.lock`, as 64 hex characters.
  pub lock: String,
  /// The manifests fingerprint ([`manifests_hash`]).
  pub manifests: String,
  /// Every workspace package's closure, by package name.
  pub closures: BTreeMap<String, Entry>,
}

/// Reads a file as text, naming it in the error.
fn read(path: &Path) -> Result<String, String> {
  std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))
}

// The parser's own report spans several lines (the line, a caret under it, the reason), and these messages are
// printed where only the first line of one is shown.
/// What is wrong with `text` as TOML, on one line: the parser's reason and the line of `text` it points at.
fn toml_error(text: &str, error: &toml::de::Error) -> String {
  // The text before the place the error points at holds one line break for each line above it.
  let line = error
    .span()
    .and_then(|span| text.get(..span.start))
    .map(|before| before.split('\n').count());

  match line {
    Some(line) => format!("line {line}: {}", error.message()),
    None => error.message().to_owned(),
  }
}

/// The manifest of every workspace member under `root`, sorted, then the workspace's own `Cargo.toml` last.
///
/// Members come from `[workspace] members`, as plain paths or as `dir/*` (every subdirectory holding a `Cargo.toml`).
///
/// # Errors
///
/// A message if the workspace manifest cannot be read or parsed, a `dir/*` directory cannot be listed, or a member
/// uses a glob other than a trailing `/*`.
pub fn manifests(root: &Path) -> Result<Vec<PathBuf>, String> {
  let root_manifest = root.join("Cargo.toml");

  let text = read(&root_manifest)?;

  let table: toml::Table = text
    .parse()
    .map_err(|error| format!("the workspace Cargo.toml is not TOML: {}", toml_error(&text, &error)))?;

  let members = table
    .get("workspace")
    .and_then(|workspace| workspace.get("members"))
    .and_then(toml::Value::as_array)
    .into_iter()
    .flatten()
    .filter_map(toml::Value::as_str);

  let mut found = Vec::new();

  for member in members {
    match member.strip_suffix("/*") {
      Some(parent) => {
        let dir = root.join(parent);
        let entries = std::fs::read_dir(&dir).map_err(|error| format!("{}: {error}", dir.display()))?;

        for entry in entries {
          let manifest = entry.map_err(|error| error.to_string())?.path().join("Cargo.toml");

          if manifest.is_file() {
            found.push(manifest);
          }
        }
      }
      None if member.contains(['*', '?', '[']) => return Err(format!("unsupported member glob {member:?}")),
      None => found.push(root.join(member).join("Cargo.toml")),
    }
  }

  found.sort();
  found.push(root_manifest);

  Ok(found)
}

/// BLAKE3 of the sorted (workspace-relative path, bytes) of `manifests`, as 64 hex characters.
///
/// `manifests` comes from [`manifests`]; `root` is the workspace root they lie under. Paths are hashed with `/`
/// separators, so the fingerprint is the same on every machine.
///
/// # Errors
///
/// A message if a manifest cannot be read or does not lie under `root`.
pub fn manifests_hash(root: &Path, manifests: &[PathBuf]) -> Result<String, String> {
  let mut named = Vec::with_capacity(manifests.len());

  for manifest in manifests {
    let relative = manifest
      .strip_prefix(root)
      .map_err(|_| format!("{} is not under {}", manifest.display(), root.display()))?;

    let name: Vec<String> = relative
      .components()
      .map(|part| part.as_os_str().to_string_lossy().into_owned())
      .collect();

    named.push((name.join("/"), read(manifest)?));
  }

  named.sort();

  let mut hasher = blake3::Hasher::new_derive_key(MANIFESTS_CONTEXT);

  for (name, text) in &named {
    for field in [name.as_bytes(), text.as_bytes()] {
      hasher.update(&(field.len() as u64).to_le_bytes());
      hasher.update(field);
    }
  }

  Ok(hasher.finalize().to_hex().to_string())
}

/// BLAKE3 of the bytes of `Cargo.lock`, as 64 hex characters.
#[must_use]
pub fn lock_hash(lock: &[u8]) -> String {
  blake3::hash(lock).to_hex().to_string()
}

/// Whether `text` is 64 lowercase hex characters.
fn is_hash(text: &str) -> bool {
  text.len() == 64 && text.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// A string field of a table, or a message naming what is missing.
fn string_field(table: &toml::Table, field: &str, owner: &str) -> Result<String, String> {
  table
    .get(field)
    .and_then(toml::Value::as_str)
    .map(str::to_owned)
    .ok_or_else(|| format!("{CLOSURES_LOCK}: {owner} has no string `{field}`"))
}

/// Parses the text of `closures.lock`.
///
/// # Errors
///
/// A message of one line, saying what is wrong and not what to do about it ([`check`] adds that), if the text is not
/// TOML, a line is missing, a hash is not 64 hex characters, or a closure's `packages` is not the length of its
/// `list`.
pub fn parse_locked(text: &str) -> Result<Locked, String> {
  let table: toml::Table = text
    .parse()
    .map_err(|error| format!("{CLOSURES_LOCK} is not TOML: {}", toml_error(text, &error)))?;

  let (lock, manifests) = (
    string_field(&table, "lock", "the file")?,
    string_field(&table, "manifests", "the file")?,
  );

  let mut closures = BTreeMap::new();
  let empty = toml::Table::new();
  let tables = table.get("closure").and_then(toml::Value::as_table).unwrap_or(&empty);

  for (name, entry) in tables {
    let entry = entry
      .as_table()
      .ok_or_else(|| format!("{CLOSURES_LOCK}: closure.{name} is not a table"))?;

    let owner = format!("closure.{name}");
    let hash = string_field(entry, "hash", &owner)?;

    let packages = entry
      .get("packages")
      .and_then(toml::Value::as_integer)
      .and_then(|count| usize::try_from(count).ok())
      .ok_or_else(|| format!("{CLOSURES_LOCK}: {owner} has no `packages` count"))?;

    let list: Vec<String> = entry
      .get("list")
      .and_then(toml::Value::as_array)
      .ok_or_else(|| format!("{CLOSURES_LOCK}: {owner} has no `list`"))?
      .iter()
      .map(|row| row.as_str().map(str::to_owned))
      .collect::<Option<_>>()
      .ok_or_else(|| format!("{CLOSURES_LOCK}: {owner} lists something that is not a string"))?;

    let entry = Entry { packages, hash, list };

    if !entry.is_whole() {
      return Err(format!(
        "{CLOSURES_LOCK}: {owner} is damaged (a hash of 64 hex characters, and `packages` equal to the length of \
         `list`)"
      ));
    }

    closures.insert(name.clone(), entry);
  }

  if !is_hash(&lock) || !is_hash(&manifests) {
    return Err(format!(
      "{CLOSURES_LOCK}: `lock` and `manifests` must be 64 hex characters"
    ));
  }

  Ok(Locked {
    lock,
    manifests,
    closures,
  })
}

/// Reads `closures.lock` under `root` and checks it against `Cargo.lock` and the manifests on disk.
///
/// Returns the file and the manifests it was checked against (the build script watches them). Nothing is compiled
/// and cargo is never started, so it runs where cargo's cache lacks the crates of other platforms.
///
/// # Errors
///
/// A message of one line naming the command to run if `closures.lock` is missing or damaged in any way (text that
/// is not TOML, a line that is missing or is not a hash, a closure that is not whole), or if its `lock` or
/// `manifests` line is not the hash of the files on disk; any other message if `Cargo.lock` or a manifest cannot be
/// read.
pub fn check(root: &Path) -> Result<(Locked, Vec<PathBuf>), String> {
  let path = root.join(CLOSURES_LOCK);

  let text = std::fs::read_to_string(&path).map_err(|error| {
    format!(
      "cannot read {}: {error}; run `{WRITE_COMMAND}` to write it",
      path.display()
    )
  })?;

  // Whatever is wrong inside the file, the way out is the same: write it again.
  let locked = parse_locked(&text).map_err(|damage| format!("{damage}; run `{WRITE_COMMAND}` to write it again"))?;
  let lock_path = root.join("Cargo.lock");
  let lock = std::fs::read(&lock_path).map_err(|error| format!("{}: {error}", lock_path.display()))?;
  let manifests = manifests(root)?;

  let stale = if locked.lock != lock_hash(&lock) {
    Some("Cargo.lock")
  } else if locked.manifests != manifests_hash(root, &manifests)? {
    Some("a workspace manifest")
  } else {
    None
  };

  if let Some(changed) = stale {
    return Err(format!(
      "{CLOSURES_LOCK} is stale: {changed} changed since it was written, and a closure may have moved with it. \
       Run `{WRITE_COMMAND}` and review the diff of {CLOSURES_LOCK}: it names every producer the change re-keys"
    ));
  }

  Ok((locked, manifests))
}
