//! Checks one ZuCo results file against an independent reader, pattern by pattern. This is what `the ingest verify`
//! does for every unit, shown for one.
//!
//! ```text
//! cargo run -p the-data --example zuco_parity
//! cargo run --release -p the-data --example zuco_parity -- --dataset zuco2 --file resultsYAC_NR.mat
//! ```
//!
//! With no argument it checks the committed fixture `bindings/python/tests/fixtures/zuco/resultsZAA_NR.mat` against
//! the committed reference `zuco-parity/resultsZAA_NR.json`, so it needs no data. It exits non-zero when parity
//! fails.
//!
//! The reference is the digest `tools/parity` computed from the same file with another reader: scipy for MAT v5, h5py
//! for MAT v7.3. Ours is computed from the L2 artifact. The two agree only if both readers read every value alike.
//!
//! `--file` names a real results file instead, by path, or by name under the dataset's source folder
//! (`res/data/<id>/Matlab files/`, from `the ingest fetch`). Its reference is then looked up in `res/parity/<id>`
//! (from `tools/parity`), unless `--reference` names the folder.
//!
//! The example reads the file twice: once to hash it, once to parse it. The engine reads a source once, and hashes it
//! in the pass that parses it.

mod common;

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use the_adapter::parity::{self, Agreement, Digest};
use the_data::zuco::{Corpus, L2File, MATLAB_FILES, digest};
use the_data::{zuco1, zuco2};
use the_store::Cancel;

/// What `--help` prints.
const USAGE: &str = "\
usage: zuco_parity [--dataset zuco1|zuco2] [--file <path or name>] [--reference <dir>]
  no --file: the committed fixture resultsZAA_NR.mat against its committed reference (needs no data)
  --file:    a real results file (res/data/<id>/Matlab files/), reference from res/parity/<id>";

/// The corpora this example can check a file of.
const CORPORA: [&Corpus; 2] = [&zuco1::ZUCO1, &zuco2::ZUCO2];

/// The committed fixture file checked by default.
const FIXTURE: &str = "resultsZAA_NR.mat";

/// Compares our digest of one results file with the reference digest of the same file.
fn main() -> Result<ExitCode> {
  let Some(args) = parse_arguments()? else {
    println!("{USAGE}");

    return Ok(ExitCode::SUCCESS);
  };

  let stem = args.file.file_stem().context("a results file has a name")?;
  let stem = stem.to_string_lossy();
  let reference = args.reference.join(format!("{stem}.json"));
  let record = args.reference.join(format!("{stem}.source.json"));

  println!(
    "{} {} against {}",
    args.corpus.dataset,
    args.file.display(),
    reference.display()
  );

  if !args.file.is_file() {
    bail!(
      "{} is missing: run `the ingest fetch --dataset {}`",
      args.file.display(),
      args.corpus.dataset
    );
  }

  // 1. Read the reference digest, and the record of the file it was computed from.
  let theirs_json =
    fs::read(&reference).with_context(|| format!("reading {}: run tools/parity", reference.display()))?;

  let theirs: Digest = serde_json::from_slice(&theirs_json)?;
  let record = fs::read(&record).with_context(|| format!("reading {}", record.display()))?;
  let record: SourceRecord = serde_json::from_slice(&record)?;

  println!("1. reference: {} patterns", theirs.len());

  // 2. Check that the reference describes these bytes. A digest of another file would prove nothing.
  let (bytes, hash) = fingerprint(&args.file)?;

  if bytes != record.source_bytes || hash != record.source_blake3 {
    bail!(
      "the reference was computed from another file ({} bytes, blake3 {})",
      record.source_bytes,
      &record.source_blake3[..16.min(record.source_blake3.len())]
    );
  }

  println!(
    "2. source: {bytes} bytes, blake3 {}, as the reference records",
    &hash[..16]
  );

  // 3. Parse the file into an L2 artifact with the corpus's own reader, and digest the artifact.
  let work = tempfile::tempdir_in(the_store::scratch_root()?)?;
  let dir = work.path().join("l2");

  args
    .corpus
    .parse_file(&args.file, &dir)
    .with_context(|| format!("parsing {}", args.file.display()))?;

  let ours = digest(&L2File::open(&dir)?, &Cancel::new())?;

  println!("3. ours: {} patterns, digested from L2", ours.len());

  // 4. Compare the two, pattern by pattern: each pattern's BLAKE3 and its count of values.
  let report = parity::compare(&ours, &theirs);

  println!("4. pattern by pattern:");

  for (pattern, entry) in &report.patterns {
    let count =
      |side: &Option<parity::PatternDigest>| side.as_ref().map_or_else(|| "-".to_owned(), |d| d.count.to_string());

    let agreement = match entry.agreement {
      Agreement::Match => "match",
      Agreement::Differs => "DIFFERS",
      Agreement::OnlyOurs => "ONLY OURS",
      Agreement::OnlyTheirs => "ONLY THEIRS",
    };

    println!(
      "   {agreement:<11} {pattern:<44} ours {:>8}  theirs {:>8}",
      count(&entry.ours),
      count(&entry.theirs)
    );
  }

  // 5. The verdict. When every pattern matches, our digest's JSON must be the reference file, byte for byte.
  let same_bytes = parity::to_json(&ours)? == theirs_json;

  println!(
    "5. {}: {} of {} patterns match; our digest JSON {} the reference byte for byte",
    if report.pass { "pass" } else { "FAIL" },
    report.matched,
    report.matched + report.mismatched,
    if same_bytes { "is" } else { "is not" }
  );

  Ok(if report.pass {
    ExitCode::SUCCESS
  } else {
    ExitCode::FAILURE
  })
}

/// What the command line asks for.
struct Arguments {
  /// The corpus the file belongs to.
  corpus: &'static Corpus,
  /// The results file.
  file: PathBuf,
  /// The folder holding `<stem>.json` and `<stem>.source.json`.
  reference: PathBuf,
}

/// What `<stem>.source.json` records of the file `tools/parity` read.
#[derive(Deserialize)]
struct SourceRecord {
  /// The file's size.
  source_bytes: u64,
  /// The file's BLAKE3, as 64 hex digits.
  source_blake3: String,
}

/// The [`Arguments`], or `None` when `--help` asks for the usage.
fn parse_arguments() -> Result<Option<Arguments>> {
  let (mut dataset, mut file, mut reference) = (zuco1::DATASET.to_owned(), None::<PathBuf>, None::<PathBuf>);
  let mut args = std::env::args_os().skip(1);

  while let Some(arg) = args.next() {
    let mut value = || {
      args
        .next()
        .with_context(|| format!("{} needs a value\n{USAGE}", arg.display()))
    };

    match arg.to_str() {
      Some("-h" | "--help") => return Ok(None),
      Some("--dataset") => dataset = value()?.to_string_lossy().into_owned(),
      Some("--file") => file = Some(value()?.into()),
      Some("--reference") => reference = Some(value()?.into()),
      _ => bail!("unknown argument {}\n{USAGE}", arg.display()),
    }
  }

  let Some(corpus) = CORPORA.into_iter().find(|corpus| corpus.dataset == dataset.as_str()) else {
    bail!("--dataset must be zuco1 or zuco2, not {dataset:?}");
  };

  // No file named: the committed fixture, which is a ZuCo 1.0 file, against its committed reference.
  let Some(file) = file else {
    if dataset != zuco1::DATASET {
      bail!("the committed fixture is ZuCo 1.0; name a ZuCo 2.0 file with --file");
    }

    let reference = match reference {
      Some(reference) => reference,
      None => common::in_workspace(common::FIXTURE_REFERENCES)?,
    };

    return Ok(Some(Arguments {
      corpus,
      file: common::in_workspace(common::FIXTURES)?.join(FIXTURE),
      reference,
    }));
  };

  let missing = |what: &str| {
    format!("no {what} for {dataset}: run `the ingest fetch --dataset {dataset}` (data) or tools/parity (references)")
  };

  // A bare name is a file of the dataset's source folder.
  let file = if file.components().count() == 1 {
    the_ingest::default_source(&dataset)
      .with_context(|| missing("source folder"))?
      .join(MATLAB_FILES)
      .join(file)
  } else {
    file
  };

  let reference = match reference {
    Some(reference) => reference,
    None => the_ingest::default_parity(&dataset).with_context(|| missing("reference folder"))?,
  };

  Ok(Some(Arguments {
    corpus,
    file,
    reference,
  }))
}

/// The size of `file` and its BLAKE3 as 64 hex digits, read in one pass.
fn fingerprint(file: &Path) -> Result<(u64, String)> {
  let mut hasher = blake3::Hasher::new();
  let bytes = io::copy(&mut File::open(file)?, &mut hasher)?;

  Ok((bytes, hasher.finalize().to_hex().to_string()))
}
