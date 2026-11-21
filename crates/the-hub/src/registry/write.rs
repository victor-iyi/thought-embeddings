//! Writing one entry back into `models/registry.toml`: its `[[model]]` table replaced, the rest of the file kept byte
//! for byte, and nothing written unless the result still reads as a registry.

use std::fs;
use std::path::{Path, PathBuf};

use super::{REGISTRY_PATH, Registry};
use crate::HubError;

/// `text` with the `[[model]]` table called `name` replaced by `block`, and nothing else changed; `None` when the text
/// holds no table of that name.
///
/// A table runs from its `[[model]]` line to the next one, so its `[[model.file]]` rows go with it. The comment lines
/// just above a `[[model]]` line describe that entry: they stay with it and survive the replacement of either table.
pub(crate) fn splice(text: &str, name: &str, block: &str) -> Option<String> {
  let wanted = format!("name = \"{name}\"");
  let lines: Vec<&str> = text.split_inclusive('\n').collect();

  // Each table opens at its comment run, or at its `[[model]]` line when it has none; the header opens at line 0.
  let mut starts = vec![0];

  for (at, line) in lines.iter().enumerate() {
    if line.trim_end() == "[[model]]" {
      starts.push(comment_run_start(&lines, at));
    }
  }

  starts.push(lines.len());

  for pair in starts.windows(2) {
    let table = &lines[pair[0]..pair[1]];

    let Some(opening) = table.iter().position(|line| line.trim_end() == "[[model]]") else {
      continue;
    };

    if !table.iter().any(|line| line.trim() == wanted) {
      continue;
    }

    let before = lines[..pair[0] + opening].concat();
    let after = lines[pair[1]..].concat();

    return Some(format!("{before}{}\n\n{after}", block.trim_end()));
  }

  None
}

/// The index of the first `#` line in the run of comment and blank lines just above `lines[opening]`, or `opening`
/// itself when no comment sits there.
fn comment_run_start(lines: &[&str], opening: usize) -> usize {
  let is_filler = |line: &&&str| line.trim().is_empty() || line.trim_start().starts_with('#');

  let run = lines[..opening].iter().rev().take_while(is_filler).count();

  // Blank lines before the first `#` belong to the table above; the comment and what follows it go with this one.
  lines[opening - run..opening]
    .iter()
    .position(|line| !line.trim().is_empty())
    .map_or(opening, |first| opening - run + first)
}

/// Writes `block` (one `[[model]]` table, as `pin` returns it with the `net` feature) over the table for `name` in the
/// registry of the workspace at `workspace`, and returns the file's path.
///
/// The new text is written beside the file and renamed over it, so a reader sees the old file or the new one.
///
/// # Errors
///
/// [`HubError::Invalid`] when the registry has no table of that name, the errors of [`Registry::parse`] when the
/// result would not read back (nothing is written then), and [`HubError::Io`] for the file's own I/O.
///
/// # Examples
///
/// ```
/// use std::collections::BTreeSet;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let workspace = tempfile::tempdir()?;
/// let entry = the_hub::testing::entry();
/// let block = the_hub::registry::render(&entry, &BTreeSet::new())?;
///
/// std::fs::create_dir(workspace.path().join("models"))?;
/// std::fs::write(workspace.path().join("models/registry.toml"), format!("schema = 1\n\n{block}"))?;
///
/// let path = the_hub::registry::write_entry(workspace.path(), &entry.name, &block)?;
/// assert_eq!(the_hub::Registry::load(workspace.path())?.get(&entry.name)?, &entry);
/// assert!(path.ends_with("models/registry.toml"));
/// # Ok(())
/// # }
/// ```
pub fn write_entry(workspace: &Path, name: &str, block: &str) -> Result<PathBuf, HubError> {
  let path = workspace.join(REGISTRY_PATH);
  let text = fs::read_to_string(&path).map_err(|source| HubError::io(&path, source))?;

  let spliced = splice(&text, name, block).ok_or_else(|| {
    HubError::invalid(
      name,
      format!("{} has no [[model]] table of that name to replace", path.display()),
    )
  })?;

  // Refuse to write a registry that would not read back.
  Registry::parse(&spliced, &path)?;

  let staged = path.with_extension("toml.new");

  fs::write(&staged, spliced)
    .and_then(|()| fs::rename(&staged, &path))
    .map_err(|source| HubError::io(&path, source))?;

  Ok(path)
}

#[cfg(test)]
mod tests {
  use super::splice;

  /// Two tables, the first with a file row, between a header and nothing else.
  const TEXT: &str =
    "schema = 1\n\n[[model]]\nname = \"a\"\n\n[[model.file]]\npath = \"x\"\n\n[[model]]\nname = \"b\"\n";

  #[test]
  fn a_table_is_replaced_with_its_file_rows_and_every_other_byte_is_kept() {
    let spliced = splice(TEXT, "a", "[[model]]\nname = \"a\"\nrepo = \"r\"\n");

    assert_eq!(
      spliced.as_deref(),
      Some("schema = 1\n\n[[model]]\nname = \"a\"\nrepo = \"r\"\n\n[[model]]\nname = \"b\"\n")
    );
  }

  #[test]
  fn a_name_no_table_holds_is_not_spliced() {
    assert_eq!(splice(TEXT, "c", "[[model]]\nname = \"c\"\n"), None);
  }

  /// Two tables, the second opened by a two-line comment.
  const COMMENTED: &str = "schema = 1\n\n[[model]]\nname = \"a\"\n\n# about b\n# and more\n[[model]]\nname = \"b\"\n\n# about c\n\n[[model]]\nname = \"c\"\n";

  #[test]
  fn the_comment_above_the_next_table_survives_replacing_the_table_before_it() {
    let spliced = splice(COMMENTED, "a", "[[model]]\nname = \"a\"\nrepo = \"r\"\n");

    assert_eq!(
      spliced.as_deref(),
      Some(
        "schema = 1\n\n[[model]]\nname = \"a\"\nrepo = \"r\"\n\n# about b\n# and more\n[[model]]\nname = \"b\"\n\n# about c\n\n[[model]]\nname = \"c\"\n"
      )
    );
  }

  #[test]
  fn a_replaced_table_keeps_its_own_comment() {
    let spliced = splice(COMMENTED, "b", "[[model]]\nname = \"b\"\nrepo = \"r\"\n");

    assert_eq!(
      spliced.as_deref(),
      Some(
        "schema = 1\n\n[[model]]\nname = \"a\"\n\n# about b\n# and more\n[[model]]\nname = \"b\"\nrepo = \"r\"\n\n# about c\n\n[[model]]\nname = \"c\"\n"
      )
    );
  }
}
