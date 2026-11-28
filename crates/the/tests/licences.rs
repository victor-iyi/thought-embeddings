//! Every compiled third-party licence expression is satisfied by the allow-list.
//!
//! The list is `ci/licences.toml`. An expression passes when every `AND` side and at least one `OR` side is on it.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

/// What each test returns: its first error fails it.
type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The workspace root, two folders above this crate.
fn workspace() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The `(key, value)` entries of the table `name` in an allow-list file's text, each with a value that is not empty.
fn entries<'t>(text: &'t str, name: &str) -> Vec<(&'t str, &'t str)> {
  let header = format!("[{name}]");
  let mut in_table = false;
  let mut found = Vec::new();

  for line in text.lines().map(str::trim) {
    if line.starts_with('[') {
      in_table = line == header;
    } else if in_table
      && let Some(rest) = line.strip_prefix('"')
      && let Some((key, value)) = rest.split_once("\" = \"")
      && !value.trim_end_matches('"').trim().is_empty()
    {
      // An entry without a value is not an entry: every line is on the list for a stated cause.
      found.push((key, value.trim_end_matches('"').trim()));
    }
  }

  found
}

/// The identifiers listed in the `[allowed]` table of an allow-list file's text.
fn allowed_from(text: &str) -> BTreeSet<String> {
  entries(text, "allowed")
    .into_iter()
    .map(|(id, _)| id.to_owned())
    .collect()
}

// A package may give its licence as a file instead of an expression, and `cargo tree` then prints none. Such a
// package is listed by name and version, so an upgrade has to be read again, with the expression its file holds.
/// The `[licence-files]` table of an allow-list file's text: each package's expression, read from `"expression: why"`.
fn licence_files_from(text: &str) -> BTreeMap<String, String> {
  entries(text, "licence-files")
    .into_iter()
    .filter_map(|(package, value)| {
      let (expression, why) = value.split_once(": ")?;

      (!why.trim().is_empty()).then(|| (package.to_owned(), expression.trim().to_owned()))
    })
    .collect()
}

/// The committed allow-list text.
fn committed_text() -> Result<String, Box<dyn std::error::Error>> {
  Ok(std::fs::read_to_string(workspace().join("ci/licences.toml"))?)
}

/// The words of a licence expression: parentheses and the old `/` are tokens of their own.
fn tokens(expression: &str) -> Vec<String> {
  expression
    .replace('(', " ( ")
    .replace(')', " ) ")
    .replace('/', " / ")
    .split_whitespace()
    .map(str::to_owned)
    .collect()
}

/// A recursive-descent reader that evaluates an expression as it parses it.
struct Reader<'a> {
  /// The tokens of the expression.
  tokens: Vec<String>,
  /// The next token to read.
  at: usize,
  /// The identifiers that are on the list.
  allowed: &'a BTreeSet<String>,
}

impl Reader<'_> {
  /// The next token, if any.
  fn peek(&self) -> Option<&str> {
    self.tokens.get(self.at).map(String::as_str)
  }

  /// `and ((OR | /) and)*`: true when any side is.
  fn or(&mut self) -> Result<bool, String> {
    let mut any = self.and()?;

    while matches!(self.peek(), Some("OR" | "/")) {
      self.at += 1;
      // Every side is read, so a malformed one is an error even when an earlier side already passed.
      any |= self.and()?;
    }

    Ok(any)
  }

  /// `atom (AND atom)*`: true when every side is.
  fn and(&mut self) -> Result<bool, String> {
    let mut all = self.atom()?;

    while self.peek() == Some("AND") {
      self.at += 1;
      all &= self.atom()?;
    }

    Ok(all)
  }

  /// A parenthesised expression, or an identifier with its optional `WITH` exception.
  fn atom(&mut self) -> Result<bool, String> {
    let token = self.peek().ok_or("the expression ends too soon")?.to_owned();
    self.at += 1;

    if token == "(" {
      let inside = self.or()?;

      return match self.peek() {
        Some(")") => {
          self.at += 1;
          Ok(inside)
        }
        _ => Err("a parenthesis is not closed".to_owned()),
      };
    }

    if matches!(token.as_str(), ")" | "AND" | "OR" | "WITH" | "/") {
      return Err(format!("`{token}` where an identifier belongs"));
    }

    let mut id = token;

    if self.peek() == Some("WITH") {
      self.at += 1;
      let exception = self.peek().ok_or("`WITH` has no exception")?.to_owned();
      self.at += 1;
      id = format!("{id} WITH {exception}");
    }

    Ok(self.allowed.contains(&id))
  }
}

/// Whether `allowed` satisfies a licence expression, or why the expression cannot be read.
fn satisfied(expression: &str, allowed: &BTreeSet<String>) -> Result<bool, String> {
  let mut reader = Reader {
    tokens: tokens(expression),
    at: 0,
    allowed,
  };
  let verdict = reader.or()?;

  match reader.peek() {
    None => Ok(verdict),
    Some(extra) => Err(format!("`{extra}` after the end of the expression")),
  }
}

/// The `(package, expression)` pairs of the default dependency graph, read once.
fn compiled() -> Result<&'static [(String, String)], String> {
  static TREE: OnceLock<Result<Vec<(String, String)>, String>> = OnceLock::new();

  TREE
    .get_or_init(|| {
      // Colour off whatever `CARGO_TERM_COLOR` says: it wraps the `(*)` marker in escape codes.
      let output = Command::new(env!("CARGO"))
        .args([
          "tree",
          "--offline",
          "--workspace",
          "--edges",
          "normal,build",
          "--color",
          "never",
        ])
        .args(["--prefix", "none", "--format", "{p}\t{l}"])
        .current_dir(workspace())
        .output()
        .map_err(|error| format!("cargo tree did not start: {error}"))?;

      if !output.status.success() {
        return Err(format!(
          "cargo tree failed: {}",
          String::from_utf8_lossy(&output.stderr)
        ));
      }

      let text = String::from_utf8(output.stdout).map_err(|error| format!("cargo tree printed bad text: {error}"))?;
      let mut seen = BTreeSet::new();

      for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let (package, licence) = line.split_once('\t').unwrap_or((line, ""));

        // A package already printed is marked `(*)`, and a proc-macro crate `(proc-macro)`: neither is a licence.
        let package = package
          .trim_end_matches(" (*)")
          .trim_end_matches(" (proc-macro)")
          .to_owned();
        let licence = licence.trim_end_matches(" (*)").trim().to_owned();
        seen.insert((package, licence));
      }

      Ok(seen.into_iter().collect())
    })
    .as_ref()
    .map(Vec::as_slice)
    .map_err(Clone::clone)
}

/// The packages whose licence expression `allowed` does not satisfy, each with the reason; `files` gives the expression
/// of a package that names only a licence file.
fn unsatisfied(allowed: &BTreeSet<String>, files: &BTreeMap<String, String>) -> Result<Vec<String>, String> {
  let mut failures = Vec::new();

  for (package, expression) in compiled()? {
    let expression = match files.get(package) {
      Some(read) if expression.is_empty() => read,
      _ => expression,
    };

    match satisfied(expression, allowed) {
      Ok(true) => {}
      Ok(false) => failures.push(format!("{package}: `{expression}` is not covered")),
      Err(error) => failures.push(format!("{package}: `{expression}` cannot be read: {error}")),
    }
  }

  Ok(failures)
}

/// An allow-list of the identifiers given.
fn list(ids: &[&str]) -> BTreeSet<String> {
  ids.iter().map(|id| (*id).to_owned()).collect()
}

#[test]
fn the_helpers_this_binary_needs_resolve() {
  // Naming one item of each helper proves that the crate's dev-dependencies list it.
  let _ = std::hint::black_box(tempfile::tempdir);
  let _ = std::hint::black_box(the::testing::scratch_workspace);
}

#[test]
fn every_compiled_package_is_covered_by_the_committed_allow_list() -> TestResult {
  let text = committed_text()?;
  let failures = unsatisfied(&allowed_from(&text), &licence_files_from(&text))?;

  assert!(
    failures.is_empty(),
    "licences outside ci/licences.toml:\n{}",
    failures.join("\n")
  );
  assert!(
    !compiled()?.is_empty(),
    "the tree held no package: the command printed nothing"
  );

  Ok(())
}

#[test]
fn a_doctored_allow_list_fails_on_the_packages_it_no_longer_covers() -> TestResult {
  let text = committed_text()?;
  let mut doctored = allowed_from(&text);

  // Dropping the licence of most of the tree must show up as failures, or the test checks nothing.
  assert!(doctored.remove("MIT"), "the committed list names MIT");

  let failures = unsatisfied(&doctored, &licence_files_from(&text))?;

  assert!(!failures.is_empty(), "removing MIT left every package covered");

  Ok(())
}

#[test]
fn an_or_expression_passes_when_one_side_is_listed() {
  let allowed = list(&["MIT"]);

  assert_eq!(satisfied("MIT OR Apache-2.0", &allowed), Ok(true));
  assert_eq!(satisfied("GPL-3.0-only OR MIT", &allowed), Ok(true));
  assert_eq!(satisfied("MIT/Apache-2.0", &allowed), Ok(true));
  assert_eq!(satisfied("GPL-3.0-only OR LGPL-2.1-or-later", &allowed), Ok(false));
}

#[test]
fn an_and_expression_fails_when_one_side_is_missing() {
  let allowed = list(&["MIT", "Unicode-3.0"]);

  assert_eq!(satisfied("MIT AND Unicode-3.0", &allowed), Ok(true));
  assert_eq!(satisfied("MIT AND GPL-3.0-only", &allowed), Ok(false));
  assert_eq!(satisfied("(MIT OR Apache-2.0) AND Unicode-3.0", &allowed), Ok(true));
  assert_eq!(satisfied("(MIT OR Apache-2.0) AND BSD-3-Clause", &allowed), Ok(false));
}

#[test]
fn a_with_exception_is_one_identifier() {
  let allowed = list(&["Apache-2.0 WITH LLVM-exception"]);

  assert_eq!(satisfied("Apache-2.0 WITH LLVM-exception", &allowed), Ok(true));
  assert_eq!(satisfied("Apache-2.0", &allowed), Ok(false));
}

#[test]
fn a_malformed_expression_is_an_error_and_never_a_pass() {
  let allowed = list(&["MIT"]);

  assert!(satisfied("", &allowed).is_err());
  assert!(satisfied("MIT OR", &allowed).is_err());
  assert!(satisfied("(MIT", &allowed).is_err());
  assert!(satisfied("MIT MIT", &allowed).is_err());
}

#[test]
fn an_entry_without_a_reason_is_not_on_the_list() {
  let text = "[allowed]\n\"MIT\" = \"permissive\"\n\"ISC\" = \"\"\n[other]\n\"Zlib\" = \"not this table\"\n";

  assert_eq!(allowed_from(text), list(&["MIT"]));
}

#[test]
fn a_licence_file_entry_gives_its_package_an_expression_only_with_a_reason() {
  let text =
    "[licence-files]\n\"a v1.0.0\" = \"Apache-2.0: its LICENSE file is the Apache notice\"\n\"b v1.0.0\" = \"MIT\"\n";

  let files = licence_files_from(text);

  assert_eq!(files.get("a v1.0.0").map(String::as_str), Some("Apache-2.0"));
  assert!(
    !files.contains_key("b v1.0.0"),
    "an expression with no reason is not an entry"
  );
}
