//! Unit tests of the diff `closures --verify` prints and of the file's text round trip.

use std::collections::BTreeMap;

use super::manifests::{Entry, Locked, parse_locked};
use super::{closure, diff};

/// A closure of `list`, under a made-up hash that starts with `mark`.
fn entry(mark: char, list: &[&str]) -> Entry {
  Entry {
    packages: list.len(),
    hash: mark.to_string().repeat(64),
    list: list.iter().map(|row| (*row).to_owned()).collect(),
  }
}

/// A file holding the closures `closures`.
fn locked(closures: &[(&str, Entry)]) -> Locked {
  Locked {
    lock: "a".repeat(64),
    manifests: "b".repeat(64),
    closures: closures
      .iter()
      .map(|(name, entry)| ((*name).to_owned(), entry.clone()))
      .collect::<BTreeMap<_, _>>(),
  }
}

#[test]
fn equal_files_have_no_diff() {
  let file = locked(&[("view", entry('1', &["view", "itoa 1.0.0"]))]);

  assert_eq!(diff(&file, &file.clone()), "");
}

#[test]
fn the_diff_names_each_package_that_moved_and_what_it_gained_and_lost() {
  let before = locked(&[
    ("models", entry('1', &["models", "itoa 1.0.0"])),
    ("view", entry('2', &["view"])),
    ("gone", entry('3', &["gone"])),
  ]);

  let after = locked(&[
    ("models", entry('4', &["models", "burn 0.22.1"])),
    ("view", entry('2', &["view"])),
    ("new", entry('5', &["new"])),
  ]);

  let lines: Vec<String> = diff(&before, &after).lines().map(str::to_owned).collect();

  assert_eq!(
    lines,
    [
      "gone: in closures.lock, not in the workspace",
      "models: 111111111111 -> 444444444444, 2 -> 2 packages, +burn 0.22.1, -itoa 1.0.0",
      "new: new, 1 packages",
    ]
  );
}

#[test]
fn a_written_file_reads_back_as_written() -> Result<(), String> {
  let file = locked(&[
    (
      "models",
      entry('1', &["models", "odd \"name\" 1.0.0 (git+https://example.com/x#ab)"]),
    ),
    ("view", entry('2', &["view"])),
  ]);

  let text = closure::render(&file);

  assert!(text.starts_with("# Written by `cargo run -p the-testguard -- closures`. Never edited by hand.\n"));
  assert_eq!(parse_locked(&text)?, file);

  Ok(())
}
