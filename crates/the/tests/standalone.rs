//! The workspace stands alone: no file names the project `CLAUDE.md` hard rule 9 names, or points at it by the
//! phrases that used to stand for it; that rule is the one place the name appears.

#[path = "standalone/decode.rs"]
mod decode;
#[path = "standalone/files.rs"]
mod files;
#[path = "standalone/pickle.rs"]
mod pickle;
#[path = "standalone/tests.rs"]
mod tests;
#[path = "standalone/words.rs"]
mod words;

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::ops::Range;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use words::{GROUPS, Kind, REFUSED, SURNAME_AROUND, hits};

/// The file whose stand-alone rule is exempt.
const CLAUDE_MD: &str = "CLAUDE.md";

/// The line that opens the stand-alone rule in [`CLAUDE_MD`]; the rule runs on while lines start with three spaces.
const RULE_NINE: &[u8] = b"9. **";

/// What the guard says after its findings; true on a clone, where `CLAUDE.md` does not exist.
const CLOSING: &str = "this repository stands alone: no file names another project or points at it; reword or remove \
                       each line above (the rule is written locally in CLAUDE.md)";

/// The failure when the private review ledger holds more hits than were frozen.
const LEDGER_GROWTH: &str = "a new round of the review ledger names the project the stand-alone rule forbids";

/// The failure when a present `CLAUDE.md` lacks the stand-alone rule.
const MISSING_RULE: &str = "the stand-alone rule is missing from CLAUDE.md";

/// The route of a binary file no reader opened.
const GENERIC_ONLY: &str = "generic only";

/// The route of a text file.
const TEXT: &str = "text";

/// `bytes` with every ASCII letter, and every other character outside ASCII, written as one `*`; ASCII punctuation,
/// digits and spaces kept.
fn mask(bytes: &[u8]) -> Vec<u8> {
  bytes
    .iter()
    .filter_map(|&byte| match byte {
      // A UTF-8 continuation byte belongs to the character its lead byte already wrote as `*`.
      0x80..=0xBF => None,
      0xC0.. => Some(b'*'),
      _ if byte.is_ascii_alphabetic() => Some(b'*'),
      _ => Some(byte),
    })
    .collect()
}

/// `path` with every span that holds a refused string masked.
fn shown_path(path: &str) -> String {
  let bytes = path.as_bytes();
  let mut refused = vec![false; bytes.len()];

  for hit in hits(bytes) {
    refused[hit.span].fill(true);
  }

  // Spans may overlap, so the masked runs are cut from the flags rather than from the hits.
  let mut shown = Vec::with_capacity(bytes.len());
  let mut at = 0;
  while at < bytes.len() {
    let end = refused[at..]
      .iter()
      .position(|&flag| flag != refused[at])
      .map_or(bytes.len(), |length| at + length);

    if refused[at] {
      shown.extend(mask(&bytes[at..end]));
    } else {
      shown.extend_from_slice(&bytes[at..end]);
    }

    at = end;
  }

  String::from_utf8_lossy(&shown).into_owned()
}

/// The 1-based line and byte column of `offset` in `bytes`.
fn line_col(bytes: &[u8], offset: usize) -> (usize, usize) {
  let before = &bytes[..offset];
  let line = before.split(|&byte| byte == b'\n').count();
  let column = offset - before.iter().rposition(|&byte| byte == b'\n').map_or(0, |at| at + 1) + 1;

  (line, column)
}

/// Where a finding was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
  /// The file's bytes, at a line and column.
  Bytes,
  /// The file's path.
  Path,
  /// A string the named reader decoded.
  Decoded(&'static str),
}

/// One refused string in a file, ready to print: it shows only masked bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Finding {
  /// The path, masked where it holds a refused string, and the line and column for a hit in the bytes.
  place: String,
  /// What was found.
  kind: Kind,
  /// The matched bytes, masked.
  masked: Vec<u8>,
  /// Where it was found.
  source: Source,
}

impl fmt::Display for Finding {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let (place, kind, masked) = (&self.place, self.kind, self.masked.escape_ascii());

    match self.source {
      Source::Bytes => write!(f, "{place}: {kind}: {masked}"),
      Source::Path => write!(f, "{place}: {kind} in the path: {masked}"),
      Source::Decoded(reader) => write!(f, "{place}: {kind} in a string the {reader} reader decoded: {masked}"),
    }
  }
}

/// What one file's scan found.
#[derive(Debug)]
struct FileScan {
  /// The findings, in file order: the path, the bytes, then the decoded strings.
  findings: Vec<Finding>,
  /// Failures that are not a finding (a missing stand-alone rule, a file that cannot be read).
  problems: Vec<String>,
  /// How the file was read: [`TEXT`], a reader's name, or [`GENERIC_ONLY`].
  route: &'static str,
  /// Whether some of its bytes had only the generic scans: no reader opened it, or an archive member could not be
  /// inflated.
  generic_only: bool,
}

/// The lines of the stand-alone rule in a `CLAUDE.md`, as a byte range, or `None` when it has none.
fn rule_nine(bytes: &[u8]) -> Option<Range<usize>> {
  let mut start = None;
  let mut at = 0;

  for line in bytes.split_inclusive(|&byte| byte == b'\n') {
    let content = line.strip_suffix(b"\n").unwrap_or(line);
    let content = content.strip_suffix(b"\r").unwrap_or(content);

    match start {
      None if content.starts_with(RULE_NINE) => start = Some(at),
      Some(from) if content.is_empty() || !content.starts_with(b"   ") => return Some(from..at),
      _ => {}
    }

    at += line.len();
  }

  start.map(|from| from..bytes.len())
}

/// Scans one file: its path, then its bytes (whole for text; the generic runs and the decoded strings for a binary).
fn scan_file(path: &str, bytes: &[u8]) -> FileScan {
  let shown = shown_path(path);
  let mut problems = Vec::new();

  let mut findings: Vec<Finding> = hits(path.as_bytes())
    .into_iter()
    .map(|hit| Finding {
      place: shown.clone(),
      kind: hit.kind,
      masked: mask(&path.as_bytes()[hit.span]),
      source: Source::Path,
    })
    .collect();

  let located = |kind: Kind, span: Range<usize>| {
    let (line, column) = line_col(bytes, span.start);

    (
      span.start,
      Finding {
        place: format!("{shown}:{line}:{column}"),
        kind,
        masked: mask(&bytes[span]),
        source: Source::Bytes,
      },
    )
  };

  // The files already run in parallel, so each one's own scan stays on its thread.
  let mut generic_only = false;
  let route = if decode::is_binary(bytes) {
    let mut generic: Vec<(usize, Finding)> = decode::generic_runs(bytes)
      .iter()
      .flat_map(|run| {
        hits(&run.text)
          .into_iter()
          .map(|hit| located(hit.kind, run.span(hit.span.start, hit.span.end)))
      })
      .collect();
    generic.sort_by_key(|(start, _)| *start);
    findings.extend(generic.into_iter().map(|(_, finding)| finding));

    let decoded = decode::decode(bytes);
    let reader = decoded.route.unwrap_or("pickle");
    for string in &decoded.strings {
      findings.extend(hits(string).into_iter().map(|hit| Finding {
        place: shown.clone(),
        kind: hit.kind,
        masked: mask(&string[hit.span]),
        source: Source::Decoded(reader),
      }));
    }

    generic_only = decoded.route.is_none() || decoded.uninflated;

    decoded.route.unwrap_or(GENERIC_ONLY)
  } else {
    let mut text = hits(bytes);

    if path == CLAUDE_MD {
      match rule_nine(bytes) {
        Some(rule) => text.retain(|hit| !rule.contains(&hit.span.start)),
        None => problems.push(MISSING_RULE.to_owned()),
      }
    }

    findings.extend(text.into_iter().map(|hit| located(hit.kind, hit.span).1));

    TEXT
  };

  let mut shown_lines = HashSet::new();
  findings.retain(|finding| shown_lines.insert(finding.to_string()));

  FileScan {
    findings,
    problems,
    route,
    generic_only,
  }
}

/// The failure, if the private review ledger under `root` holds more hits than `frozen`; an absent ledger passes.
fn ledger_problem(root: &Path, frozen: usize) -> Option<String> {
  let bytes = std::fs::read(root.join(files::ledger())).ok()?;
  let count = hits(&bytes).len();

  (count > frozen).then(|| format!("{LEDGER_GROWTH} ({count} hits, {frozen} frozen)"))
}

/// What a scan of a workspace found and read.
#[derive(Debug, Default)]
struct Scan {
  /// Every finding, in file order.
  findings: Vec<Finding>,
  /// Every failure that is not a finding.
  problems: Vec<String>,
  /// How many files went each route.
  routes: BTreeMap<&'static str, usize>,
  /// How many files had some bytes scanned only generically.
  generic_only: usize,
  /// How many files were read.
  files: usize,
  /// How many of them git ignores.
  ignored: usize,
  /// How many came from the extra paths.
  extra: usize,
}

impl Scan {
  /// Whether nothing was found and nothing failed.
  fn is_clean(&self) -> bool {
    self.findings.is_empty() && self.problems.is_empty()
  }

  /// What was read, by route, in one line.
  fn summary(&self) -> String {
    let routes: Vec<String> = self
      .routes
      .iter()
      .map(|(route, count)| format!("{route} {count}"))
      .collect();

    format!(
      "{} files ({} ignored, {} extra); routes: {}; scanned only generically: {}",
      self.files,
      self.ignored,
      self.extra,
      routes.join(", "),
      self.generic_only
    )
  }
}

/// Scans the workspace at `root`: its file set and the files under `extra`, with the private review ledger held to
/// `frozen` hits.
///
/// # Errors
///
/// When git cannot list the files, or an extra path does not exist.
fn scan_workspace(root: &Path, extra: &[PathBuf], frozen: usize) -> Result<Scan, String> {
  let set = files::file_set(root, &files::IGNORED_TEXT)?;
  let extra = files::extra_files(root, extra)?;
  let ledger = files::ledger();

  let mut paths = set.paths;
  paths.extend(extra.iter().cloned());
  paths.sort_unstable();
  paths.dedup();
  paths.retain(|path| *path != ledger);

  let scans: Vec<FileScan> = paths
    .par_iter()
    .map(|path| match std::fs::read(root.join(path)) {
      Ok(bytes) => scan_file(path, &bytes),
      Err(error) => FileScan {
        findings: Vec::new(),
        problems: vec![format!("{}: cannot be read: {error}", shown_path(path))],
        route: GENERIC_ONLY,
        generic_only: true,
      },
    })
    .collect();

  let mut scan = Scan {
    files: paths.len(),
    ignored: set.ignored,
    extra: extra.len(),
    ..Scan::default()
  };

  for file in scans {
    *scan.routes.entry(file.route).or_default() += 1;
    scan.generic_only += usize::from(file.generic_only);
    scan.findings.extend(file.findings);
    scan.problems.extend(file.problems);
  }

  scan.problems.extend(ledger_problem(root, frozen));

  Ok(scan)
}

/// The failure text: every finding, every problem, then [`CLOSING`].
fn report(findings: &[Finding], problems: &[String]) -> String {
  let mut lines: Vec<String> = findings.iter().map(ToString::to_string).collect();
  lines.extend(problems.iter().cloned());
  lines.push(CLOSING.to_owned());

  lines.join("\n")
}

/// The result of a test that reads or writes files.
type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The guard: every file of the workspace is scanned, and none names another project or points at it.
#[test]
fn the_workspace_names_no_other_project() -> TestResult {
  let root = files::workspace()?;
  if !files::in_work_tree(&root) {
    println!("skipped: not inside a git work tree");
    return Ok(());
  }

  let scan = scan_workspace(&root, &files::extra_from_env(), files::LEDGER_FROZEN_HITS)?;
  println!("{}", scan.summary());

  assert!(scan.is_clean(), "{}", report(&scan.findings, &scan.problems));

  Ok(())
}
