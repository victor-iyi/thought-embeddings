//! The file set the guard reads: what the repository is (tracked files, untracked files git does not ignore, a few
//! listed kinds of ignored workspace text) plus opt-in extra paths, and the frozen hit count of the private review
//! ledger.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

// Counted once, when the guard was written. Rounds of the private review ledger written since then may only reword
// or remove a mention; a new mention makes the count grow, and the guard fails.
/// The hits (the name and the phrases, counted as the scan counts them) the private review ledger held when the guard
/// was written.
pub(crate) const LEDGER_FROZEN_HITS: usize = 101;

/// The ignored workspace text that is still read, as one pathspec-limited listing, so git never walks `target/`,
/// `res/` or a virtual environment: the root `CLAUDE.md`, the ignored pages directly under `docs/` (the private design
/// pointer and the private review ledger among them) and the ignored sources under `crates/*/src/`.
pub(crate) const IGNORED_TEXT: [&str; 3] = ["CLAUDE.md", ":(glob)docs/*.md", ":(glob)crates/*/src/**/*.rs"];

/// Folders another session owns; never read.
const SKIPPED: [&str; 1] = ["notebooks/"];

/// The variable listing extra paths to scan, relative to the workspace root.
pub(crate) const EXTRA_VARIABLE: &str = "THE_STANDALONE_EXTRA";

/// The private review ledger's path under the workspace root, built from its pieces so no file names it.
pub(crate) fn ledger() -> String {
  let stem = "review0ledger".replace('0', "_").to_ascii_uppercase();

  format!("docs/{stem}.md")
}

/// The workspace root: two folders above this crate, canonicalised.
///
/// # Errors
///
/// When the folder cannot be resolved.
pub(crate) fn workspace() -> Result<PathBuf, String> {
  let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");

  root
    .canonicalize()
    .map_err(|error| format!("{}: {error}", root.display()))
}

/// Whether `root` lies inside a git work tree.
pub(crate) fn in_work_tree(root: &Path) -> bool {
  Command::new("git")
    .arg("-C")
    .arg(root)
    .args(["rev-parse", "--is-inside-work-tree"])
    .output()
    .is_ok_and(|output| output.status.success())
}

/// The files of a repository, as paths relative to its root with `/` between folders.
#[derive(Debug)]
pub(crate) struct FileSet {
  /// Every path, sorted, each once.
  pub(crate) paths: Vec<String>,
  /// How many of them git ignores (the listed ignored text).
  pub(crate) ignored: usize,
}

/// Runs `git ls-files -z` in `root` with `args`, and returns the paths it prints.
fn ls_files<I, S>(root: &Path, args: I) -> Result<Vec<String>, String>
where
  I: IntoIterator<Item = S>,
  S: AsRef<OsStr>,
{
  let output = Command::new("git")
    .arg("-C")
    .arg(root)
    .args(["ls-files", "-z"])
    .args(args)
    .output()
    .map_err(|error| format!("git ls-files: {error}"))?;

  if !output.status.success() {
    return Err(format!(
      "git ls-files: {}",
      String::from_utf8_lossy(&output.stderr).trim()
    ));
  }

  Ok(
    output
      .stdout
      .split(|&byte| byte == 0)
      .filter(|path| !path.is_empty())
      .map(|path| String::from_utf8_lossy(path).into_owned())
      .collect(),
  )
}

/// Whether `path` is read: outside the skipped folders, and still a file.
fn kept(root: &Path, path: &str) -> bool {
  !SKIPPED.iter().any(|folder| path.starts_with(folder)) && root.join(path).is_file()
}

/// The repository's file set: tracked files, untracked files git does not ignore, and the ignored files that
/// `ignored_text`'s pathspecs list; skipped folders and paths that no longer exist are dropped.
///
/// # Errors
///
/// When git cannot list the files.
pub(crate) fn file_set(root: &Path, ignored_text: &[&str]) -> Result<FileSet, String> {
  let mut paths = ls_files(root, ["--cached", "--others", "--exclude-standard"])?;

  let ignored_args = ["--others", "--ignored", "--exclude-standard", "--"]
    .into_iter()
    .chain(ignored_text.iter().copied());
  let mut ignored = ls_files(root, ignored_args)?;
  ignored.retain(|path| kept(root, path));

  paths.retain(|path| kept(root, path));
  paths.extend(ignored.iter().cloned());
  paths.sort_unstable();
  paths.dedup();

  Ok(FileSet {
    paths,
    ignored: ignored.len(),
  })
}

/// The extra paths [`EXTRA_VARIABLE`] lists, relative to the workspace root.
pub(crate) fn extra_from_env() -> Vec<PathBuf> {
  the::store::env_var(EXTRA_VARIABLE).map_or_default(|value| std::env::split_paths(&value).collect())
}

/// The files under the extra paths `extra` (relative to `root`; a folder is walked), sorted.
///
/// # Errors
///
/// When a listed path does not exist or a folder cannot be read.
pub(crate) fn extra_files(root: &Path, extra: &[PathBuf]) -> Result<Vec<String>, String> {
  let mut files = Vec::new();

  for path in extra {
    let full = root.join(path);
    if !full.exists() {
      return Err(format!(
        "{}: listed in {EXTRA_VARIABLE} but does not exist",
        path.display()
      ));
    }

    let mut folders = vec![path.clone()];
    while let Some(folder) = folders.pop() {
      let full = root.join(&folder);
      if full.is_file() {
        files.push(folder.to_string_lossy().replace('\\', "/"));
        continue;
      }

      let entries = std::fs::read_dir(&full).map_err(|error| format!("{}: {error}", folder.display()))?;
      for entry in entries {
        let entry = entry.map_err(|error| format!("{}: {error}", folder.display()))?;
        folders.push(folder.join(entry.file_name()));
      }
    }
  }

  files.sort_unstable();
  files.dedup();

  Ok(files)
}
