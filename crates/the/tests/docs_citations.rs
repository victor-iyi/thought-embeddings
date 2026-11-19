//! The documentation pages cite code by file and symbol, never by line, and every path and link they give exists.
//!
//! The pages are `README.md`, `datasets/README.md`, the Python package's `README.md`, the index `docs/README.md`
//! and every Markdown page the index reaches by following links. A file under `docs/` that no page links is not
//! part of the documentation and is not read. A page under `notebooks/` is not read either: a link to one must
//! resolve, but what that page says and links is the notebooks' own business.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::{Path, PathBuf};

/// The folders a cited path may start with: a backticked word that starts with one of these must exist.
const ROOTS: [&str; 7] = [
  "crates/",
  "bindings/",
  "tools/",
  "scripts/",
  "datasets/",
  "experiments/",
  "docs/",
];

/// The folder whose pages this test links to but never reads.
const NOTEBOOKS: &str = "notebooks";

/// The workspace root: two folders above this crate.
fn workspace() -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The documentation pages, as paths under the workspace root: the four entry pages and every Markdown page they
/// reach by links, sorted. The walk stops at the notebooks folder.
///
/// # Errors
///
/// An I/O error if a page cannot be read.
fn pages() -> std::io::Result<Vec<PathBuf>> {
  let root = workspace().canonicalize()?;

  let mut waiting = vec![
    root.join("README.md"),
    root.join("datasets/README.md"),
    root.join("bindings/python/README.md"),
    root.join("docs/README.md"),
  ];

  let notebooks = root.join(NOTEBOOKS);
  let mut pages = BTreeSet::new();

  while let Some(page) = waiting.pop() {
    if !pages.insert(page.clone()) {
      continue;
    }

    let text = std::fs::read_to_string(&page)?;
    let folder = page.parent().unwrap_or(&root);

    for (_, line) in prose(&text) {
      let markdown = |target: &&str| {
        Path::new(target)
          .extension()
          .is_some_and(|extension| extension.eq_ignore_ascii_case("md"))
      };

      for target in local_links(line).into_iter().filter(markdown) {
        // A link that leads nowhere is reported by its own test; here it only ends the walk.
        if let Ok(linked) = folder.join(target).canonicalize()
          && !linked.starts_with(&notebooks)
        {
          waiting.push(linked);
        }
      }
    }
  }

  Ok(pages.into_iter().collect())
}

/// The lines of `text` outside fenced code blocks, each with its 1-based number.
fn prose(text: &str) -> Vec<(usize, &str)> {
  let mut fenced = false;
  let mut lines = Vec::new();

  for (index, line) in text.lines().enumerate() {
    if line.trim_start().starts_with("```") {
      fenced = !fenced;
      continue;
    }

    if !fenced {
      lines.push((index + 1, line));
    }
  }

  lines
}

/// Whether `line` holds a source file name followed by a colon and a digit: `key.rs:42`, `source.py:7`.
fn cites_a_line(line: &str) -> bool {
  [".rs:", ".py:"].iter().any(|extension| {
    line
      .match_indices(extension)
      .any(|(at, found)| line[at + found.len()..].starts_with(|next: char| next.is_ascii_digit()))
  })
}

/// The backticked spans of `line`.
fn code_spans(line: &str) -> Vec<&str> {
  line.split('`').skip(1).step_by(2).collect()
}

/// The path `span` cites, if it is one this test can check: it starts with a known folder and is a plain path.
fn cited_path(span: &str) -> Option<&str> {
  let path = span.split_whitespace().next()?;
  let plain = !path.contains(['<', '>', '*', '{', '}', '$', '(', ',', '=', '|', ':']) && !path.contains("...");

  (ROOTS.iter().any(|root| path.starts_with(root)) && plain).then_some(path.trim_end_matches(['.', ';']))
}

/// The targets of the Markdown links in `line` that point at a file of the workspace, without their anchors.
fn local_links(line: &str) -> Vec<&str> {
  line
    .split("](")
    .skip(1)
    .filter_map(|rest| rest.split(')').next())
    .map(|target| target.split('#').next().unwrap_or(target))
    .filter(|target| !target.is_empty() && !target.contains("://") && !target.starts_with("mailto:"))
    .collect()
}

#[test]
fn no_page_cites_a_line_number() -> Result<(), Box<dyn Error>> {
  let mut found = Vec::new();

  for page in pages()? {
    let text = std::fs::read_to_string(&page)?;

    for (number, line) in text.lines().enumerate() {
      if cites_a_line(line) {
        found.push(format!("{}, line {}: {}", page.display(), number + 1, line.trim()));
      }
    }
  }

  assert!(
    found.is_empty(),
    "cite a file and a symbol, never a line:\n{}",
    found.join("\n")
  );

  Ok(())
}

#[test]
fn every_cited_path_exists() -> Result<(), Box<dyn Error>> {
  let root = workspace();
  let mut missing = Vec::new();

  for page in pages()? {
    let text = std::fs::read_to_string(&page)?;

    for (number, line) in prose(&text) {
      for path in code_spans(line).into_iter().filter_map(cited_path) {
        if !root.join(path).exists() {
          missing.push(format!("{}, line {number}: `{path}`", page.display()));
        }
      }
    }
  }

  assert!(
    missing.is_empty(),
    "these cited paths do not exist:\n{}",
    missing.join("\n")
  );

  Ok(())
}

#[test]
fn every_link_between_pages_resolves() -> Result<(), Box<dyn Error>> {
  let mut broken = Vec::new();

  for page in pages()? {
    let text = std::fs::read_to_string(&page)?;
    let folder = page.parent().ok_or("a page has a folder")?;

    for (number, line) in prose(&text) {
      for target in local_links(line) {
        if !folder.join(target).exists() {
          broken.push(format!("{}, line {number}: ({target})", page.display()));
        }
      }
    }
  }

  assert!(broken.is_empty(), "these links lead nowhere:\n{}", broken.join("\n"));

  Ok(())
}

#[test]
fn no_page_under_the_notebooks_folder_is_read() -> Result<(), Box<dyn Error>> {
  let notebooks = workspace().canonicalize()?.join(NOTEBOOKS);

  let read: Vec<PathBuf> = pages()?
    .into_iter()
    .filter(|page| page.starts_with(&notebooks))
    .collect();

  assert!(read.is_empty(), "these pages belong to the notebooks: {read:?}");

  Ok(())
}

#[test]
fn the_line_citation_check_tells_a_citation_from_a_path() {
  assert!(cites_a_line("see `crates/the-store/src/key.rs:42`"));
  assert!(cites_a_line("source.py:7 does it"));

  assert!(!cites_a_line("`crates/the-store/src/key.rs`, `Recipe::key`"));
  assert!(!cites_a_line("run `main.rs: the binary`"));
}

#[test]
fn only_plain_paths_under_a_known_folder_are_checked() {
  assert_eq!(
    cited_path("crates/the-store/src/key.rs"),
    Some("crates/the-store/src/key.rs")
  );
  assert_eq!(cited_path("docs/store/README.md."), Some("docs/store/README.md"));

  assert_eq!(cited_path("crates/*/examples"), None);
  assert_eq!(cited_path("res/data/<id>"), None);
  assert_eq!(cited_path("Recipe::key"), None);
}

#[test]
fn the_index_reaches_every_part_of_the_documentation() -> Result<(), Box<dyn Error>> {
  let pages = pages()?;
  let reached = |name: &str| pages.iter().any(|page| page.ends_with(name));

  for name in [
    "docs/glossary.md",
    "docs/store/README.md",
    "docs/ir/README.md",
    "docs/views/README.md",
    "docs/ingest/README.md",
  ] {
    assert!(reached(name), "{name} is not reached from the index");
  }

  Ok(())
}
