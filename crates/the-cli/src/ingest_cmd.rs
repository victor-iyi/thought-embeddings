//! `zte-rs ingest ...`

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Subcommand;
use color_eyre::eyre::Result;
use zte::ingest::pipeline::{CorpusFile, FileParity};
use zte::ingest::zuco::{Agreement, SegmentCounts};
use zte::ingest::{IngestError, Options, ParityStatus, default_corpus, default_jobs, default_parity, probe_with};
use zte::store::{Cancel, Store};

use crate::store_cmd::human_bytes;

#[derive(Debug, Subcommand)]
pub enum Action {
  /// Show a MAT file's field tree: every path pattern with its classes, storage types, dims and counts.
  Probe {
    /// The `.mat` file.
    file: PathBuf,
  },
  /// Parse every `results<SUBJECT>_<TASK>.mat` file into the store, once; a rerun does nothing.
  Parse {
    /// The corpus folder (or its `Matlab files` sub-folder) [default: an absolute `$ZTE_CORPUS`, else
    /// `res/data/zuco` in the checkout].
    #[arg(long, value_name = "DIR")]
    corpus: Option<PathBuf>,
    /// Files parsed at once (0 counts as 1) [default: the available cores, fewer on a small-memory machine].
    #[arg(long)]
    jobs: Option<usize>,
  },
  /// What is parsed: per-file counts, L2 sizes, segment dedup and parity.
  Status,
  /// Compare every file's L2 digest with `tools/parity`'s digests (`<stem>.json`) and record the result.
  Verify {
    /// The folder of reference digests written by `tools/parity` [default: an absolute `$ZTE_PARITY`, else
    /// `res/parity` in the checkout].
    #[arg(long, value_name = "DIR")]
    parity: Option<PathBuf>,
    /// Succeed even if some files have no reference digest (the corpus then stays unverified).
    #[arg(long)]
    allow_missing: bool,
  },
}

/// The exit status of a run stopped by Ctrl-C or SIGTERM.
pub const INTERRUPTED: u8 = 130;

pub fn run(store: impl FnOnce() -> Result<Store>, action: &Action, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let result = match action {
    Action::Probe { file } => probe_file(file, cancel, json),
    Action::Parse { corpus, jobs } => {
      let corpus = or_default(corpus.as_deref(), default_corpus)?;
      parse(&store()?, &corpus, jobs.unwrap_or_else(default_jobs), cancel, json)
    }
    Action::Status => return status(&store()?, json),
    Action::Verify { parity, allow_missing } => {
      let parity = or_default(parity.as_deref(), default_parity)?;
      verify(&store()?, &parity, *allow_missing, cancel, json)
    }
  };

  match result {
    Err(error) if error.is_cancelled() => {
      if matches!(action, Action::Probe { .. }) {
        anstream::eprintln!("interrupted");
      } else {
        anstream::eprintln!("interrupted: finished files are in the store; rerun to parse only the rest");
      }
      Ok(ExitCode::from(INTERRUPTED))
    }
    other => Ok(other?),
  }
}

// A folder given on the command line wins; otherwise the environment variable, then the checkout's `res/`.
fn or_default(given: Option<&Path>, default: fn() -> Result<PathBuf, IngestError>) -> Result<PathBuf, IngestError> {
  given.map_or_else(default, |path| Ok(path.to_path_buf()))
}

fn probe_file(file: &Path, cancel: &Cancel, json: bool) -> Result<ExitCode, IngestError> {
  let probe = probe_with(file, cancel)?;
  if json {
    println!("{}", serde_json::to_string_pretty(&probe).unwrap_or_default());
    return Ok(ExitCode::SUCCESS);
  }

  println!("{}  ({})", probe.header, human_bytes(probe.bytes));
  for variable in &probe.variables {
    println!(
      "\n{} {} {}{}  {} stored",
      variable.name,
      variable.class,
      variable.dims,
      if variable.compressed { " compressed" } else { "" },
      human_bytes(variable.stored_bytes)
    );
    for path in &variable.paths {
      let name = path.pattern.strip_prefix(&variable.name).unwrap_or(&path.pattern);
      let depth = name.matches('.').count() + name.matches("{}").count();
      let short = name.rsplit('.').next().unwrap_or(name);
      let classes: Vec<String> = path.classes.iter().map(|(class, n)| format!("{class} {n}")).collect();
      let dims: Vec<String> = path
        .dims
        .values()
        .map(|range| {
          range
            .min
            .iter()
            .zip(&range.max)
            .map(|(lo, hi)| {
              if lo == hi {
                lo.to_string()
              } else {
                format!("[{lo}..{hi}]")
              }
            })
            .collect::<Vec<_>>()
            .join("x")
        })
        .collect();
      let mut notes = Vec::new();
      for (label, count) in [
        ("empty", path.empty),
        ("zero-size", path.zero),
        ("missing", path.missing),
        ("with NaN", path.with_nan),
        ("non-ASCII", path.non_ascii),
        ("U+FFFD", path.replacement),
      ] {
        if count > 0 {
          notes.push(format!("{count} {label}"));
        }
      }
      println!(
        "{:indent$}{short:<width$} {:>8}  {}  dims {}{}",
        "",
        path.present,
        classes.join(", "),
        dims.join(" | "),
        if notes.is_empty() {
          String::new()
        } else {
          format!("  ({})", notes.join(", "))
        },
        indent = 2 * depth,
        width = 28usize.saturating_sub(2 * depth),
      );
    }
  }

  Ok(ExitCode::SUCCESS)
}

fn parse(store: &Store, corpus: &Path, jobs: usize, cancel: &Cancel, json: bool) -> Result<ExitCode, IngestError> {
  let options = Options {
    jobs,
    cancel: cancel.clone(),
  };
  let summary = zte::ingest::parse(store, corpus, &options)?;
  let created = summary.created();
  let times = summary.times();

  if json {
    let files: Vec<_> = summary
      .files
      .iter()
      .map(|f| {
        serde_json::json!({
          "name": f.name, "l2": f.l2, "digest": f.digest,
          "seconds": { "hash": f.times.hash.as_secs_f64(), "inflate": f.times.inflate.as_secs_f64(),
            "parse": f.times.parse.as_secs_f64(), "write": f.times.write.as_secs_f64(),
            "digest": f.times.digest.as_secs_f64() },
        })
      })
      .collect();
    let out = serde_json::json!({
      "index": summary.key, "outcome": summary.outcome, "verified": summary.index.verified, "created": created,
      "digested": summary.digested(), "nothing_done": summary.nothing_done(),
      "hits": summary.files.len() - created, "swept": summary.swept,
      "seconds": summary.elapsed.as_secs_f64(), "files": files,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    return Ok(ExitCode::SUCCESS);
  }

  let n = summary.files.len();
  if summary.nothing_done() {
    println!(
      "{n} files: every one already parsed and digested; nothing to do ({:.2} s)",
      summary.elapsed.as_secs_f64()
    );
  } else {
    println!(
      "{n} files: {created} parsed now, {} already in the store; {} digests computed ({:.1} s wall)",
      n - created,
      summary.digested(),
      summary.elapsed.as_secs_f64()
    );
    println!(
      "summed over files: hash {:.1} s, inflate {:.1} s, parse {:.1} s, write {:.1} s, digest {:.1} s",
      times.hash.as_secs_f64(),
      times.inflate.as_secs_f64(),
      times.parse.as_secs_f64(),
      times.write.as_secs_f64(),
      times.digest.as_secs_f64()
    );
  }
  if summary.swept > 0 {
    println!("removed {} staging entries left by an interrupted run", summary.swept);
  }
  println!(
    "corpus index {} ({:?}), pinned as `corpus`",
    summary.key, summary.outcome
  );
  if !summary.index.verified {
    println!(
      "the corpus is UNVERIFIED until `zte-rs ingest verify --parity DIR` passes for every file; later phases refuse it"
    );
  }

  Ok(ExitCode::SUCCESS)
}

fn status(store: &Store, json: bool) -> Result<ExitCode> {
  let Some((key, index)) = zte::ingest::pinned_index(store)? else {
    println!("nothing parsed yet: run `zte-rs ingest parse --corpus DIR`");
    return Ok(ExitCode::SUCCESS);
  };
  if json {
    println!(
      "{}",
      serde_json::to_string_pretty(&serde_json::json!({ "key": key, "index": index }))?
    );
    return Ok(ExitCode::SUCCESS);
  }

  println!(
    "corpus index {key}: {} files, layout {}, {}",
    index.files.len(),
    index.layout,
    if index.verified {
      "verified"
    } else {
      "UNVERIFIED (run `zte-rs ingest verify --parity DIR`)"
    }
  );
  println!(
    "{:<20} {:>5} {:>6} {:>6}  {:>6} {:>6} {:>5} {:>5}  {:>5} {:>5}  {:>9} {:>9} {:>9}  {:>6}  parity",
    "file",
    "sent",
    "words",
    "slots",
    "slice",
    "prefix",
    "own",
    "other",
    "+1",
    "-1",
    "samples",
    "index",
    "fields",
    "dedup"
  );
  let mut totals = [0_u64; 3];
  for file in &index.files {
    let group = |g: &str| file.bytes.get(g).copied().unwrap_or(0);
    totals[0] += group("samples/");
    totals[1] += group("index/");
    totals[2] += group("fields/");
    let s = &file.segments;
    println!(
      "{:<20} {:>5} {:>6} {:>6}  {:>6} {:>6} {:>5} {:>5}  {:>5} {:>5}  {:>9} {:>9} {:>9}  {:>5.1}%  {}",
      file.name,
      file.sentences,
      file.words,
      s.slots,
      kind(s, "slice"),
      kind(s, "prefix_slice"),
      kind(s, "own"),
      kind(s, "other"),
      s.alignment.get("+1").copied().unwrap_or(0),
      s.alignment.get("-1").copied().unwrap_or(0),
      human_bytes(group("samples/")),
      human_bytes(group("index/")),
      human_bytes(group("fields/")),
      100.0 * file.samples.dedup_fraction(),
      parity_text(file),
    );
  }
  println!(
    "total: samples {}, index {}, fields {}",
    human_bytes(totals[0]),
    human_bytes(totals[1]),
    human_bytes(totals[2])
  );

  Ok(ExitCode::SUCCESS)
}

fn kind(segments: &SegmentCounts, name: &str) -> u64 {
  segments.eeg.get(name).copied().unwrap_or(0)
}

fn parity_text(file: &CorpusFile) -> String {
  match &file.parity {
    ParityStatus::Unchecked => "unchecked".to_owned(),
    ParityStatus::Pass { patterns, .. } => format!("pass ({patterns} patterns)"),
    ParityStatus::Fail {
      patterns, mismatched, ..
    } => format!("FAIL ({mismatched} of {patterns} patterns)"),
  }
}

fn verify(
  store: &Store,
  references: &Path,
  allow_missing: bool,
  cancel: &Cancel,
  json: bool,
) -> Result<ExitCode, IngestError> {
  let summary = zte::ingest::verify(store, references, cancel)?;
  let (checked, failed, missing) = (summary.checked(), summary.failed(), summary.missing());
  // Files with no reference this run keep their earlier status, which may be a failure.
  let carried_failures: Vec<&str> = summary
    .files
    .iter()
    .filter(|f| f.parity.is_none())
    .filter(|f| {
      summary
        .index
        .files
        .iter()
        .any(|i| i.name == f.name && matches!(i.parity, ParityStatus::Fail { .. }))
    })
    .map(|f| f.name.as_str())
    .collect();

  if json {
    let files: Vec<_> = summary.files.iter().map(file_json).collect();
    let out = serde_json::json!({
      "index": summary.key, "verified": summary.index.verified, "checked": checked, "failed": failed,
      "missing": missing, "carried_failures": carried_failures, "files": files,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
  } else {
    for file in &summary.files {
      match &file.parity {
        None => println!("{:<20} no reference digest", file.name),
        Some(parity) if parity.pass => println!("{:<20} pass  {} patterns", file.name, parity.matched),
        Some(parity) => {
          println!(
            "{:<20} FAIL  {} of {} patterns differ",
            file.name,
            parity.mismatched,
            parity.matched + parity.mismatched
          );
          for (pattern, entry) in parity.patterns.iter().filter(|(_, p)| p.agreement != Agreement::Match) {
            let count = |d: &Option<zte::ingest::zuco::PatternDigest>| d.as_ref().map_or(0, |d| d.count);
            println!(
              "    {pattern}: {:?} (count {} here, {} in the reference)",
              entry.agreement,
              count(&entry.ours),
              count(&entry.theirs)
            );
          }
        }
      }
    }
    println!(
      "{} of {checked} checked files pass; corpus index {} pinned as `corpus`, {}",
      checked - failed,
      summary.key,
      if summary.index.verified {
        "verified"
      } else {
        "UNVERIFIED"
      }
    );
    if !carried_failures.is_empty() {
      println!(
        "failed earlier and not rechecked (no reference here): {}",
        carried_failures.join(", ")
      );
    }
  }

  if !missing.is_empty() && !allow_missing {
    anstream::eprintln!(
      "error: {} of {} files have no reference digest in {}: {} (pass --allow-missing to accept a partial check)",
      missing.len(),
      summary.files.len(),
      references.display(),
      missing.join(", ")
    );
    return Ok(ExitCode::FAILURE);
  }

  Ok(if failed == 0 && carried_failures.is_empty() {
    ExitCode::SUCCESS
  } else {
    ExitCode::FAILURE
  })
}

fn file_json(file: &FileParity) -> serde_json::Value {
  let mismatched: Vec<&String> = file
    .parity
    .iter()
    .flat_map(|p| p.patterns.iter())
    .filter(|(_, p)| p.agreement != Agreement::Match)
    .map(|(name, _)| name)
    .collect();
  serde_json::json!({
    "name": file.name,
    "reference": file.reference,
    "pass": file.parity.as_ref().map(|p| p.pass),
    "patterns": file.parity.as_ref().map(|p| p.matched + p.mismatched),
    "mismatched": mismatched,
    "outcome": file.outcome,
  })
}
