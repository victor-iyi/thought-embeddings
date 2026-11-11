//! Parses one ZuCo 1.0 results file (MAT v5) into its L2 artifact and shows what L2 holds: the parse report, every
//! table with its shape and column names, the value tree (one line per path pattern, with its node count and an
//! example text), and the digest `the ingest verify` compares with the independent reader's, pattern by pattern, with
//! the time each stage took.
//!
//! With no argument it parses the committed fixture `bindings/python/tests/fixtures/zuco/resultsZAA_NR.mat`, so it
//! runs in any workspace; `--file` parses a real file instead (`res/data/zuco1/Matlab files/results*.mat`, which
//! `the ingest fetch --dataset zuco1` downloads). `--pinned` reads the L2 of a unit of the pinned zuco1 build in the
//! store instead of parsing (after `the ingest build --dataset zuco1`). `--l2` only digests L2 artifact directories
//! given by path, one after another, printing each one's pattern count and time: the digest stage alone, timed.
//!
//! ```text
//! cargo run --release -p the-data --example zuco1_l2
//! cargo run --release -p the-data --example zuco1_l2 -- --file "res/data/zuco1/Matlab files/resultsZAB_NR.mat"
//! cargo run --release -p the-data --example zuco1_l2 -- --pinned resultsZAB_NR.mat
//! cargo run --release -p the-data --example zuco1_l2 -- --l2 <artifact dir>...
//! ```

use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use the_data::zuco::layout::{self, kind, node, segment, sentence};
use the_data::zuco::{FileReport, L2File, digest};
use the_data::zuco1;
use the_store::{Cancel, Store};

/// What `--help` prints.
const USAGE: &str = "\
usage: zuco1_l2                   parse the committed fixture resultsZAA_NR.mat (needs no data)
       zuco1_l2 --file <path>     parse a ZuCo 1.0 results file (real data: res/data/zuco1/Matlab files/)
       zuco1_l2 --pinned <unit>   show the L2 of a unit (resultsZAB_NR.mat) of the pinned zuco1 build in res/store
       zuco1_l2 --l2 <dir>...     digest L2 artifact directories only, timing each";

/// The committed fixture parsed by default, relative to the workspace root.
const FIXTURE: &str = "bindings/python/tests/fixtures/zuco/resultsZAA_NR.mat";

/// What the command line asks for.
enum Mode {
  /// Parse a results file into a temporary L2 artifact and show it.
  Parse(PathBuf),
  /// Show the L2 of a unit of the pinned build.
  Pinned(String),
  /// Digest L2 artifact directories only, timing each.
  DigestOnly(Vec<PathBuf>),
  /// Print the usage.
  Help,
}

/// The workspace root, found from this crate's folder.
fn workspace() -> Result<&'static Path> {
  the_store::find_workspace(Path::new(env!("CARGO_MANIFEST_DIR"))).context("this example runs inside the workspace")
}

/// The [`Mode`] the command line asks for.
fn parse_arguments() -> Result<Mode> {
  let mut args = std::env::args_os().skip(1);

  let Some(first) = args.next() else {
    return Ok(Mode::Parse(workspace()?.join(FIXTURE)));
  };

  let mut value = || {
    args
      .next()
      .with_context(|| format!("{} needs a value\n{USAGE}", first.display()))
  };

  Ok(match first.to_str() {
    Some("-h" | "--help") => Mode::Help,
    Some("--file") => Mode::Parse(value()?.into()),
    Some("--pinned") => Mode::Pinned(value()?.to_string_lossy().into_owned()),
    Some("--l2") => {
      let dirs: Vec<PathBuf> = args.map(PathBuf::from).collect();

      if dirs.is_empty() {
        bail!("--l2 needs at least one artifact directory\n{USAGE}");
      }

      Mode::DigestOnly(dirs)
    }
    _ => bail!("unknown argument {}\n{USAGE}", first.display()),
  })
}

/// Parses `path` into L2 under `dir` and prints how long it took.
fn parse(path: &Path, dir: &Path) -> Result<FileReport> {
  let file = File::open(path).with_context(|| {
    format!(
      "cannot open {}; for real data run `the ingest fetch --dataset zuco1` first",
      path.display()
    )
  })?;

  let bytes = file.metadata()?.len();
  let started = Instant::now();
  let (_entries, report) = zuco1::write_l2(BufReader::new(file), path, dir, &Cancel::new(), &mut |_| {})?;

  println!(
    "parsed {} ({bytes} bytes) into L2 in {:.3} s",
    path.display(),
    started.elapsed().as_secs_f64()
  );

  Ok(report)
}

/// The L2 artifact directory of unit `name` of the pinned zuco1 build.
fn pinned(store: &Store, name: &str) -> Result<PathBuf> {
  let missing = || {
    format!(
      "no pinned zuco1 build in {}: run `the ingest build --dataset zuco1`",
      store.root().display()
    )
  };

  let (_, source) = the_ingest::pinned_source(store, zuco1::DATASET)?.with_context(missing)?;

  let unit = source
    .units
    .iter()
    .find(|u| u.name == name || u.name.strip_suffix(".mat") == Some(name))
    .with_context(|| format!("the pinned zuco1 build has no unit {name}"))?;

  let key = unit.native.as_ref().context("a ZuCo unit has a native parse")?;
  let artifact = store.get(key)?.context("the unit's L2 artifact is not in the store")?;

  println!(
    "unit {} of the pinned zuco1 build: L2 artifact {}",
    unit.name,
    artifact.dir.display()
  );

  Ok(artifact.dir)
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

/// Prints the report's counts, every table's shape and columns, and the value tree of the L2 artifact in `dir`.
fn show(dir: &Path) -> Result<L2File> {
  let report = L2File::report(dir)?;

  println!(
    "report: layout {}, variable {}, {} sentences ({} with EEG), {} words, {} values",
    report.layout, report.variable, report.sentences, report.sentences_with_raw, report.words, report.values
  );

  println!("  samples {:?}", report.samples);

  println!(
    "  fixation EEG by kind {:?}, eye tracking by kind {:?}",
    report.segments.eeg, report.segments.et
  );

  let l2 = L2File::open(dir)?;
  println!("tables ({:?} samples):", l2.precision()?);

  let tables: [(&str, usize, &[&str]); 4] = [
    (layout::SENTENCES, l2.sentences()?.len(), &sentence::NAMES),
    (layout::SEGMENTS, l2.segments()?.len(), &segment::NAMES),
    (layout::FIELDS_INDEX, l2.nodes()?.len(), &node::NAMES),
    (layout::FIELDS_KINDS, l2.kinds()?.len(), &kind::NAMES),
  ];

  for (file, rows, columns) in tables {
    println!("  {file:<26} {rows:>8} x {:<2} {}", columns.len(), columns.join(" "));
  }

  println!("  {:<26} {:>8} values", layout::FIELDS_DIMS, l2.dims()?.len());

  // One pass over the nodes: how many each pattern has, and the first text under it.
  let (nodes, kinds) = (l2.nodes()?, l2.kinds()?);
  let mut per_pattern: BTreeMap<u32, (u64, Option<String>)> = BTreeMap::new();

  for (row, &kinds) in nodes.iter().zip(kinds) {
    let entry = per_pattern.entry(row[node::PATH]).or_default();
    entry.0 += 1;

    if entry.1.is_none() {
      entry.1 = l2.text(row, kinds)?;
    }
  }

  // Patterns are numbered in the order the parse met them; each one's children are listed under it in that order.
  // A cell's items (`rawEEG{}`) sit under the cell (`rawEEG`), a struct's fields under the struct.
  let patterns = l2.patterns();

  let split = |pattern: &str| -> (usize, usize) {
    match pattern.strip_suffix("{}") {
      Some(cell) => (cell.len(), cell.len()),
      None => pattern.rfind('.').map_or((0, 0), |dot| (dot, dot + 1)),
    }
  };

  let mut children: BTreeMap<&str, Vec<usize>> = BTreeMap::new();

  for (id, pattern) in patterns.iter().enumerate() {
    children.entry(&pattern[..split(pattern).0]).or_default().push(id);
  }

  println!("value tree (field: nodes, first text):");

  let mut stack: Vec<(usize, usize)> = children
    .get("")
    .into_iter()
    .flatten()
    .rev()
    .map(|&id| (id, 0))
    .collect();

  while let Some((id, depth)) = stack.pop() {
    let pattern = patterns[id].as_str();

    let (count, text) = u32::try_from(id)
      .ok()
      .and_then(|id| per_pattern.remove(&id))
      .unwrap_or_default();

    let leaf = &pattern[split(pattern).1..];
    let text = text.map(|t| format!("  {:?}", short(&t))).unwrap_or_default();
    println!("  {:indent$}{leaf}: {count}{text}", "", indent = 2 * depth);

    stack.extend(
      children
        .get(pattern)
        .into_iter()
        .flatten()
        .rev()
        .map(|&child| (child, depth + 1)),
    );
  }

  Ok(l2)
}

/// Digests `l2`, prints the time and every pattern's count and hash prefix.
fn show_digest(l2: &L2File) -> Result<()> {
  let started = Instant::now();
  let digest = digest(l2, &Cancel::new())?;

  println!(
    "digest: {} patterns in {:.3} s (spec {})",
    digest.len(),
    started.elapsed().as_secs_f64(),
    the_data::zuco::DIGEST_SPEC
  );

  for (pattern, entry) in &digest {
    println!("  {pattern:<44} {:>8}  {}", entry.count, &entry.blake3[..16]);
  }

  Ok(())
}

fn main() -> Result<()> {
  match parse_arguments()? {
    Mode::Help => println!("{USAGE}"),
    Mode::Parse(path) => {
      let tmp = the_store::workspace_res()?
        .context("run inside the thought-embeddings workspace, whose res/tmp holds the scratch")?
        .join("tmp");

      std::fs::create_dir_all(&tmp)?;

      let work = tempfile::tempdir_in(&tmp)?;
      let dir = work.path().join("l2");
      parse(&path, &dir)?;
      show_digest(&show(&dir)?)?;
    }
    Mode::Pinned(name) => {
      let store = Store::open(the_store::default_root()?)?;
      show_digest(&show(&pinned(&store, &name)?)?)?;
    }
    Mode::DigestOnly(dirs) => {
      for dir in dirs {
        let started = Instant::now();
        let patterns = digest(&L2File::open(&dir)?, &Cancel::new())?.len();

        println!(
          "{}: {patterns} patterns in {:.2} s",
          dir.display(),
          started.elapsed().as_secs_f64()
        );
      }
    }
  }

  Ok(())
}
