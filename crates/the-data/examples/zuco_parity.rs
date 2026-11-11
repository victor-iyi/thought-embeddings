//! Checks one ZuCo results file against the independent reader: parses it into L2, digests it, and compares the
//! digest pattern by pattern with the one `tools/parity` (scipy for MAT v5, h5py for v7.3) wrote for the same file,
//! using [`the_adapter::parity`]. This is what `the ingest verify` does for every unit, shown for one.
//!
//! It first checks that the reference describes these bytes (`<stem>.source.json` records the source's size and
//! BLAKE3), then prints one line per pattern with its agreement and both counts, and whether our digest's JSON is
//! byte for byte the reference file, which it must be when every pattern matches. It exits non-zero when parity fails.
//!
//! With no argument it checks the committed fixture `bindings/python/tests/fixtures/zuco/resultsZAA_NR.mat` against
//! the committed `zuco-parity/resultsZAA_NR.json`, so it runs in any workspace. `--file` names a real results file
//! instead, by path or by name under the dataset's source folder (`res/data/<id>/Matlab files/`, from
//! `the ingest fetch`), and its reference is looked up in `res/parity/<id>` (from `tools/parity`) unless `--reference`
//! names the folder.
//!
//! ```text
//! cargo run --release -p the-data --example zuco_parity
//! cargo run --release -p the-data --example zuco_parity -- --dataset zuco2 --file resultsYAC_NR.mat
//! ```

use std::fs::{self, File};
use std::io::{self, BufReader};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use the_adapter::parity::{self, Agreement, Digest};
use the_data::zuco::{L2File, MATLAB_FILES, digest};
use the_data::{zuco1, zuco2};
use the_store::Cancel;

/// What `--help` prints.
const USAGE: &str = "\
usage: zuco_parity [--dataset zuco1|zuco2] [--file <path or name>] [--reference <dir>]
  no --file: the committed fixture resultsZAA_NR.mat against its committed reference (needs no data)
  --file:    a real results file (res/data/<id>/Matlab files/), reference from res/parity/<id>";

/// The committed fixture checked by default, relative to the workspace root.
const FIXTURE: &str = "bindings/python/tests/fixtures/zuco/resultsZAA_NR.mat";

/// The committed fixture's reference folder, relative to the workspace root.
const FIXTURE_REFERENCE: &str = "bindings/python/tests/fixtures/zuco-parity";

/// What the command line asks for.
struct Arguments {
  /// The dataset id: `zuco1` or `zuco2`.
  dataset: String,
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

/// The workspace root, found from this crate's folder.
fn workspace() -> Result<&'static Path> {
  the_store::find_workspace(Path::new(env!("CARGO_MANIFEST_DIR"))).context("this example runs inside the workspace")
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

  if ![zuco1::DATASET, zuco2::DATASET].contains(&dataset.as_str()) {
    bail!("--dataset must be zuco1 or zuco2, not {dataset:?}");
  }

  let Some(file) = file else {
    if dataset != zuco1::DATASET {
      bail!("the committed fixture is ZuCo 1.0; name a ZuCo 2.0 file with --file");
    }

    let root = workspace()?;

    return Ok(Some(Arguments {
      dataset,
      file: root.join(FIXTURE),
      reference: reference.unwrap_or_else(|| root.join(FIXTURE_REFERENCE)),
    }));
  };

  // A bare name is a file of the dataset's source folder.
  let missing = |what: &str| {
    format!("no {what} for {dataset}: run `the ingest fetch --dataset {dataset}` (data) or tools/parity (references)")
  };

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
    dataset,
    file,
    reference,
  }))
}

/// Our digest of `file`, parsed into a temporary L2 artifact by `dataset`'s reader.
fn our_digest(dataset: &str, file: &Path) -> Result<Digest> {
  let source = BufReader::new(File::open(file).with_context(|| format!("opening {}", file.display()))?);

  let tmp = the_store::workspace_res()?
    .context("run inside the thought-embeddings workspace, whose res/tmp holds the scratch")?
    .join("tmp");

  std::fs::create_dir_all(&tmp)?;

  let work = tempfile::tempdir_in(&tmp)?;
  let dir = work.path().join("l2");
  let (cancel, mut progress) = (Cancel::new(), |_| {});
  let started = Instant::now();

  if dataset == zuco1::DATASET {
    zuco1::write_l2(source, file, &dir, &cancel, &mut progress)?;
  } else {
    zuco2::write_l2(source, true, file, &dir, &cancel, &mut progress)?;
  }

  let parsed = started.elapsed().as_secs_f64();
  let digest = digest(&L2File::open(&dir)?, &cancel)?;

  println!(
    "ours: parsed into L2 in {parsed:.3} s, digested in {:.3} s",
    started.elapsed().as_secs_f64() - parsed
  );

  Ok(digest)
}

/// Checks that `record` describes `file`'s bytes.
fn check_source(file: &Path, record: &SourceRecord) -> Result<()> {
  let mut hasher = blake3::Hasher::new();
  let bytes = io::copy(&mut File::open(file)?, &mut hasher)?;
  let hash = hasher.finalize().to_hex();
  println!("source: {bytes} bytes, blake3 {}", &hash[..16]);

  if bytes != record.source_bytes || hash.as_str() != record.source_blake3 {
    bail!(
      "the reference was computed from another file ({} bytes, blake3 {})",
      record.source_bytes,
      &record.source_blake3[..16.min(record.source_blake3.len())]
    );
  }

  Ok(())
}

fn main() -> Result<ExitCode> {
  let Some(args) = parse_arguments()? else {
    println!("{USAGE}");
    return Ok(ExitCode::SUCCESS);
  };

  let stem = args
    .file
    .file_stem()
    .context("a results file has a name")?
    .to_string_lossy()
    .into_owned();

  let reference = args.reference.join(format!("{stem}.json"));
  let record = args.reference.join(format!("{stem}.source.json"));

  println!(
    "{} {} against {}",
    args.dataset,
    args.file.display(),
    reference.display()
  );

  if !args.file.is_file() {
    bail!(
      "{} is missing: run `the ingest fetch --dataset {}`",
      args.file.display(),
      args.dataset
    );
  }

  let theirs_json =
    fs::read(&reference).with_context(|| format!("reading {}: run tools/parity", reference.display()))?;

  let theirs: Digest = serde_json::from_slice(&theirs_json)?;

  let record: SourceRecord =
    serde_json::from_slice(&fs::read(&record).with_context(|| format!("reading {}", record.display()))?)?;

  check_source(&args.file, &record)?;

  let ours = our_digest(&args.dataset, &args.file)?;
  let report = parity::compare(&ours, &theirs);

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
      "  {agreement:<11} {pattern:<44} ours {:>8}  theirs {:>8}",
      count(&entry.ours),
      count(&entry.theirs)
    );
  }

  let same_bytes = parity::to_json(&ours)? == theirs_json;

  println!(
    "{}: {} of {} patterns match; our digest JSON {} the reference byte for byte",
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
