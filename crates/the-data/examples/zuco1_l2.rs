//! Parses one ZuCo 1.0 results file (MAT v5) into its L2 artifact and shows what L2 holds, in four steps: the parse
//! report, every table with its shape and column names, the value tree, and the digest.
//!
//! ```text
//! cargo run -p the-data --example zuco1_l2
//! cargo run --release -p the-data --example zuco1_l2 -- --file "res/data/zuco1/Matlab files/resultsZAB_NR.mat"
//! cargo run --release -p the-data --example zuco1_l2 -- --l2 <artifact dir>...
//! ```
//!
//! With no argument it parses the committed fixture `bindings/python/tests/fixtures/zuco/resultsZAA_NR.mat`, so it
//! needs no data. `--file` parses a real file instead: `the ingest fetch --dataset zuco1` downloads them into
//! `res/data/zuco1/Matlab files`. `--l2` skips the parse: it only digests L2 artifact directories that already exist
//! (a unit's artifact in the store, say), one after another, and times each.
//!
//! Every step prints what it read and asserts that it agrees with the step before. The parse and the digest also
//! print how long they took, which is of interest on a real file.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use the_data::zuco::layout::{self, Frame, kind, node, segment, sentence};
use the_data::zuco::{DIGEST_SPEC, L2File, digest};
use the_data::zuco1::ZUCO1;
use the_store::Cancel;

/// What `--help` prints.
const USAGE: &str = "\
usage: zuco1_l2                 parse the committed fixture resultsZAA_NR.mat (needs no data)
       zuco1_l2 --file <path>   parse a ZuCo 1.0 results file (real data: res/data/zuco1/Matlab files/)
       zuco1_l2 --l2 <dir>...   only digest L2 artifact directories that already exist, timing each";

/// The committed fixture file parsed by default.
const FIXTURE: &str = "resultsZAA_NR.mat";

/// What the command line asks for.
enum Mode {
  /// Parse a results file into a scratch L2 artifact and show it.
  Parse(PathBuf),
  /// Only digest L2 artifact directories that already exist, timing each.
  Digest(Vec<PathBuf>),
  /// Print the usage.
  Help,
}

/// Parses the file into a scratch folder under `res/tmp`, and reads the artifact back table by table.
fn main() -> Result<()> {
  let file = match parse_arguments()? {
    Mode::Parse(file) => file,
    Mode::Digest(dirs) => return digest_only(&dirs),
    Mode::Help => {
      println!("{USAGE}");

      return Ok(());
    }
  };

  // 1. Parse the file into an L2 artifact. The report counts what the parse kept.
  let work = tempfile::tempdir_in(the_store::scratch_root()?)?;
  let dir = work.path().join("l2");
  let started = Instant::now();

  let report = ZUCO1.parse_file(&file, &dir).with_context(|| {
    format!(
      "parsing {}; for real data run `the ingest fetch --dataset zuco1` first",
      file.display()
    )
  })?;

  println!(
    "1. parsed {} into L2 in {:.3} s",
    file.display(),
    started.elapsed().as_secs_f64()
  );

  println!(
    "   report: layout {}, variable {}, {} sentences ({} with EEG), {} words, {} values",
    report.layout, report.variable, report.sentences, report.sentences_with_raw, report.words, report.values
  );

  println!("   samples {:?}", report.samples);

  println!(
    "   fixation EEG by kind {:?}, eye tracking by kind {:?}",
    report.segments.eeg, report.segments.et
  );

  // 2. Open the artifact. Opening maps every table and checks its shape and type once, so reading a table afterwards
  //    cannot fail. Each table has one row per thing the report counted.
  let l2 = L2File::open(&dir)?;
  assert_eq!(l2.sentences().len() as u64, report.sentences);
  assert_eq!(l2.segments().len() as u64, report.segments.slots);
  assert_eq!(l2.nodes().len() as u64, report.values);

  println!("2. tables ({:?} samples):", l2.precision());

  let tables: [(&str, usize, &[&str]); 4] = [
    (layout::SENTENCES, l2.sentences().len(), &sentence::NAMES),
    (layout::SEGMENTS, l2.segments().len(), &segment::NAMES),
    (layout::FIELDS_INDEX, l2.nodes().len(), &node::NAMES),
    (layout::FIELDS_KINDS, l2.kinds().len(), &kind::NAMES),
  ];

  for (table, rows, columns) in tables {
    println!("   {table:<26} {rows:>8} x {:<2} {}", columns.len(), columns.join(" "));
  }

  println!("   {:<26} {:>8} values", layout::FIELDS_DIMS, l2.dims().len());

  // 3. Walk the value tree: one line per path pattern, with its number of values and the first text under it. Texts
  //    live in the small frame of value blocks, so the bulk frame is never read for this.
  let tree = value_tree(&l2)?;
  assert_eq!(tree.len(), l2.patterns().len());
  assert!(!l2.is_inflated(Frame::Bulk));

  println!("3. value tree (field: values, first text):");

  for line in &tree {
    println!("   {line}");
  }

  // 4. Digest the artifact: one BLAKE3 and one count per path pattern. `the ingest verify` compares this digest with
  //    the one an independent reader computed from the same file. Every sentence has one `rawData` value.
  let started = Instant::now();
  let digest = digest(&l2, &Cancel::new())?;
  let seconds = started.elapsed().as_secs_f64();

  assert_eq!(
    digest.get(layout::RAW_DATA).map(|entry| entry.count),
    Some(report.sentences)
  );

  println!(
    "4. digest (spec {DIGEST_SPEC}): {} patterns in {seconds:.3} s",
    digest.len()
  );

  for (pattern, entry) in &digest {
    println!("   {pattern:<44} {:>8}  {}", entry.count, &entry.blake3.to_hex()[..16]);
  }

  Ok(())
}

/// The [`Mode`] the command line asks for: with no argument, parse the committed fixture.
fn parse_arguments() -> Result<Mode> {
  let mut args = std::env::args_os().skip(1);

  let Some(first) = args.next() else {
    return Ok(Mode::Parse(common::in_workspace(common::FIXTURES)?.join(FIXTURE)));
  };

  match first.to_str() {
    Some("-h" | "--help") => Ok(Mode::Help),
    Some("--file") => {
      let file = args.next().with_context(|| format!("--file needs a path\n{USAGE}"))?;

      Ok(Mode::Parse(file.into()))
    }
    Some("--l2") => {
      let dirs: Vec<PathBuf> = args.map(PathBuf::from).collect();

      if dirs.is_empty() {
        bail!("--l2 needs at least one artifact directory\n{USAGE}");
      }

      Ok(Mode::Digest(dirs))
    }
    _ => bail!("unknown argument {}\n{USAGE}", first.display()),
  }
}

/// Digests each L2 artifact directory in `dirs`, in turn, and prints its pattern count and how long it took.
fn digest_only(dirs: &[PathBuf]) -> Result<()> {
  for dir in dirs {
    let (patterns, seconds) = timed_digest(dir).with_context(|| format!("digesting {}", dir.display()))?;

    println!("{}: {patterns} patterns in {seconds:.3} s", dir.display());
  }

  Ok(())
}

/// Opens the L2 artifact in `dir` and digests it: the digest's pattern count and the seconds it took, open included.
fn timed_digest(dir: &Path) -> Result<(usize, f64)> {
  let started = Instant::now();
  let l2 = L2File::open(dir)?;
  let patterns = digest(&l2, &Cancel::new())?.len();

  Ok((patterns, started.elapsed().as_secs_f64()))
}

/// Characters of a text the value tree shows.
const TEXT_SHOWN: usize = 40;

/// `text`, cut to [`TEXT_SHOWN`] characters with an ellipsis when longer.
fn short(text: &str) -> String {
  match text.char_indices().nth(TEXT_SHOWN) {
    Some((end, _)) => format!("{}...", &text[..end]),
    None => text.to_owned(),
  }
}

/// Where pattern `pattern` splits into its parent and its own name: the parent's length, and where the name starts.
/// A cell's items (`rawEEG{}`) sit under the cell (`rawEEG`), a struct's fields under the struct.
fn split(pattern: &str) -> (usize, usize) {
  match pattern.strip_suffix("{}") {
    Some(cell) => (cell.len(), cell.len()),
    None => pattern.rfind('.').map_or((0, 0), |dot| (dot, dot + 1)),
  }
}

/// The value tree of `l2`, one line per path pattern, each indented under its parent: the pattern's own name, how
/// many values it has, and the first text among them.
fn value_tree(l2: &L2File) -> Result<Vec<String>> {
  // One pass over the fields index: how many values each pattern has, and the first text under it.
  let mut per_pattern: BTreeMap<u32, (u64, Option<String>)> = BTreeMap::new();

  for (row, &kinds) in l2.nodes().iter().zip(l2.kinds()) {
    let entry = per_pattern.entry(row[node::PATH]).or_default();
    entry.0 += 1;

    if entry.1.is_none() {
      entry.1 = l2.text(row, kinds)?;
    }
  }

  // Patterns are numbered in the order the parse met them. Each one's children are listed under it in that order.
  let patterns = l2.patterns();
  let mut children: BTreeMap<&str, Vec<usize>> = BTreeMap::new();

  for (id, pattern) in patterns.iter().enumerate() {
    children.entry(&pattern[..split(pattern).0]).or_default().push(id);
  }

  // Depth-first from the root pattern, whose parent is the empty string.
  let below = |parent: &str, depth: usize| {
    let ids = children.get(parent).into_iter().flatten().rev();

    ids.map(move |&id| (id, depth)).collect::<Vec<_>>()
  };

  let mut stack = below("", 0);
  let mut lines = Vec::with_capacity(patterns.len());

  while let Some((id, depth)) = stack.pop() {
    let pattern = patterns[id].as_str();

    let (count, text) = u32::try_from(id)
      .ok()
      .and_then(|id| per_pattern.remove(&id))
      .unwrap_or_default();

    let name = &pattern[split(pattern).1..];
    let text = text.map_or_default(|t| format!("  {:?}", short(&t)));
    lines.push(format!("{:indent$}{name}: {count}{text}", "", indent = 2 * depth));

    stack.extend(below(pattern, depth + 1));
  }

  Ok(lines)
}
