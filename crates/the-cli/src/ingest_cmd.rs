//! `the ingest ...`: the dataset engine, for any implemented dataset.
//!
//! Every action but `probe` names a dataset (`--dataset`, `zuco1` by default) and finds its adapter through
//! [`data::adapter`]; nothing here knows a dataset's format.
//!
//! - `probe FILE` prints a MAT file's field tree without a store.
//! - `fetch` downloads the dataset's published files into its source folder.
//! - `build` (alias `parse`) parses every unit natively, lowers it to THE-IR, indexes and pins the dataset; a rerun on
//!   an unchanged source does nothing.
//! - `status` shows what is built: the dataset index and the per-unit source index with parity.
//! - `verify` compares every unit's native digest with an independent reader's and records the result.
//!
//! A folder not given on the command line comes from the environment (`THE_DATA`, `THE_PARITY`, both absolute), else
//! from the workspace's `res/`. A run stopped by an interrupt keeps every finished unit and exits with
//! [`INTERRUPTED`]; a rerun does only the rest.
//!
//! ```sh
//! the ingest probe res/data/zuco1/task1-SR/resultsZAB_SR.mat
//! the ingest build --dataset zuco1 --jobs 4
//! the ingest verify --dataset zuco1 --parity /mnt/parity/zuco1
//! the --json ingest status
//! ```

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Subcommand;
use color_eyre::eyre::{Result, WrapErr as _};
use the::data;
use the::ingest::{
  Adapter, BuildSummary, FetchSummary, Fetched, IngestError, Options, ParityStatus, SourceIndex, UnitRecord,
  dataset_pin, default_jobs, default_parity, default_source, pinned_dataset, pinned_source, probe_with, source_dir,
  source_pin,
};
use the::store::{Cancel, Key, Store};

use crate::text::{clip, human_bytes};

/// The dataset a command acts on when none is named.
const DEFAULT_DATASET: &str = the::data::DEFAULT;

/// The `the ingest` actions and their options.
#[derive(Debug, Subcommand)]
pub enum Action {
  /// Show a MAT file's field tree: every path pattern with its classes, storage types, dims and counts.
  Probe {
    /// The `.mat` file.
    file: PathBuf,
  },
  /// Download a dataset's published files into its source folder: in parallel, resumable, checksummed.
  Fetch {
    /// The dataset id.
    #[arg(long, default_value = DEFAULT_DATASET)]
    dataset: String,
    /// Where the files go [default: the dataset id under an absolute `$THE_DATA`, else under `res/data`].
    #[arg(long, value_name = "DIR")]
    source: Option<PathBuf>,
    /// Downloads at once (0 counts as 1; at most 6) [default: the available cores].
    #[arg(long)]
    jobs: Option<usize>,
  },
  /// Parse and lower every unit of a dataset into the store, index and pin it; a rerun on an unchanged source does
  /// nothing.
  #[command(alias = "parse")]
  Build {
    /// The dataset id.
    #[arg(long, default_value = DEFAULT_DATASET)]
    dataset: String,
    /// The dataset's source folder [default: the dataset id under an absolute `$THE_DATA`, else under `res/data`].
    #[arg(long, value_name = "DIR", alias = "corpus")]
    source: Option<PathBuf>,
    /// Download whatever the source folder lacks first (as `the ingest fetch`).
    #[arg(long)]
    fetch: bool,
    /// Units run at once (0 counts as 1) [default: the available cores, fewer on a small-memory machine].
    #[arg(long)]
    jobs: Option<usize>,
  },
  /// What is built: per unit, its sources, native artifact and parity, and the dataset index.
  Status {
    /// Only this dataset [default: every implemented one].
    #[arg(long)]
    dataset: Option<String>,
  },
  /// Compare every unit's native digest with an independent reader's (`<stem>.json`) and record the result.
  Verify {
    /// The dataset id.
    #[arg(long, default_value = DEFAULT_DATASET)]
    dataset: String,
    /// The folder of reference digests [default: the dataset id under an absolute `$THE_PARITY`, else under
    /// `res/parity`].
    #[arg(long, value_name = "DIR")]
    parity: Option<PathBuf>,
    /// Succeed even if some units have no reference digest (the dataset then stays unverified).
    #[arg(long)]
    allow_missing: bool,
    /// Units digested at once (0 counts as 1) [default: the available cores].
    #[arg(long)]
    jobs: Option<usize>,
  },
}

/// The exit status of a run stopped by Ctrl-C or SIGTERM.
pub const INTERRUPTED: u8 = 130;

/// Runs one `the ingest` action and returns its exit status.
///
/// A cancelled run is reported on stderr and returns [`INTERRUPTED`] rather than an error, so the caller exits the way
/// a shell expects of an interrupted command.
///
/// # Arguments
///
/// * `store` - opens the store; called only by the actions that need one (not `probe`).
/// * `action` - the action and its options.
/// * `json` - print machine-readable JSON instead of text.
/// * `cancel` - the run's cancellation token; jobs stop at their next checkpoint once it is set.
///
/// # Errors
///
/// An error if the store cannot be opened, the dataset is unknown, a default folder cannot be found, or the engine
/// fails (an unreadable source file, a missing reference directory, an I/O error).
pub fn run(store: impl FnOnce() -> Result<Store>, action: &Action, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  if let Action::Probe { file } = action {
    // The reader's errors describe the bytes, not the file; name it, since a probe is often one of many.
    return settle(probe_file(file, cancel, json), "interrupted")
      .wrap_err_with(|| format!("cannot probe {}", file.display()));
  }

  let store = store()?;

  if let Action::Status { dataset } = action {
    return status(&store, dataset.as_deref(), json);
  }

  settle(
    act(&store, action, json, cancel),
    "interrupted: finished units are in the store; rerun to do only the rest",
  )
}

/// Turns a cancelled run into [`INTERRUPTED`], printing `note` on stderr; any other result passes through.
///
/// # Arguments
///
/// * `result` - what the action returned.
/// * `note` - what to tell the user about the work an interrupt leaves behind.
///
/// # Errors
///
/// The action's error, unless it is a cancellation ([`IngestError::is_cancelled`]).
fn settle(result: Result<ExitCode, IngestError>, note: &str) -> Result<ExitCode> {
  match result {
    Err(error) if error.is_cancelled() => {
      anstream::eprintln!("{note}");
      Ok(ExitCode::from(INTERRUPTED))
    }
    other => Ok(other?),
  }
}

// The engine clamps jobs to at least 1 as well; the floor here keeps `Options` honest for whatever reads it first.
/// Runs the engine for `fetch`, `build` and `verify`, with `jobs` defaulting to [`default_jobs`] and never below 1.
///
/// # Arguments
///
/// * `store` - the open store the engine reads and writes.
/// * `action` - `Fetch`, `Build` or `Verify`; the others are handled by [`run`] and never reach here.
/// * `json` - print machine-readable JSON instead of text.
/// * `cancel` - the run's cancellation token, handed to the engine's [`Options`].
///
/// # Errors
///
/// [`IngestError::UnknownDataset`] for a dataset with no adapter, [`IngestError::NoDefault`] or
/// [`IngestError::RelativeEnv`] when a folder is not given and cannot be derived, and whatever the engine returns,
/// [`IngestError::Cancelled`] included.
///
/// # Panics
///
/// If called with `Probe` or `Status`, which [`run`] dispatches itself.
fn act(store: &Store, action: &Action, json: bool, cancel: &Cancel) -> Result<ExitCode, IngestError> {
  let options = |jobs: Option<usize>| Options {
    jobs: jobs.unwrap_or_else(default_jobs).max(1),
    cancel: cancel.clone(),
  };

  match action {
    Action::Fetch { dataset, source, jobs } => {
      let adapter = data::adapter(dataset)?;
      let root = or_default(source.as_deref(), dataset, source_dir)?;
      let summary = the::ingest::fetch(store, adapter, &root, &options(*jobs))?;
      print_fetch(&summary, json);

      Ok(ExitCode::SUCCESS)
    }
    Action::Build {
      dataset,
      source,
      fetch,
      jobs,
    } => {
      let adapter = data::adapter(dataset)?;
      let options = options(*jobs);

      let root = if *fetch {
        let root = or_default(source.as_deref(), dataset, source_dir)?;
        let summary = the::ingest::fetch(store, adapter, &root, &options)?;

        if !json {
          print_fetch(&summary, false);
        }

        root
      } else {
        or_default(source.as_deref(), dataset, default_source)?
      };

      build(store, adapter, &root, &options, json)
    }
    Action::Verify {
      dataset,
      parity,
      allow_missing,
      jobs,
    } => {
      let adapter = data::adapter(dataset)?;
      let parity = or_default(parity.as_deref(), dataset, default_parity)?;

      verify(store, adapter, &parity, *allow_missing, &options(*jobs), json)
    }
    Action::Probe { .. } | Action::Status { .. } => unreachable!("handled by `run`"),
  }
}

// A folder given on the command line wins; otherwise the environment variable, then the workspace's `res/`.
/// The folder `given` on the command line, else the one `default` derives for `dataset`.
///
/// # Arguments
///
/// * `given` - the folder named by a flag, if any; returned as is, without checking that it exists.
/// * `dataset` - the dataset id `default` derives a folder for.
/// * `default` - [`default_source`], [`source_dir`] or [`default_parity`].
///
/// # Errors
///
/// Whatever `default` returns when nothing was given: [`IngestError::NoDefault`] or [`IngestError::RelativeEnv`].
fn or_default(
  given: Option<&Path>,
  dataset: &str,
  default: fn(&str) -> Result<PathBuf, IngestError>,
) -> Result<PathBuf, IngestError> {
  given.map_or_else(|| default(dataset), |path| Ok(path.to_path_buf()))
}

/// Prints a MAT file's field tree: per variable, every path pattern indented by depth with its count, classes, dims
/// and anomalies (empty, zero-size, missing, NaN, non-ASCII, U+FFFD).
///
/// # Arguments
///
/// * `file` - the `.mat` file to read; it is read once and never written.
/// * `cancel` - stops the walk at the next element once set.
/// * `json` - print the whole [`probe_with`] result as JSON instead.
///
/// # Errors
///
/// Whatever [`probe_with`] returns: the file cannot be read, it is not a MAT v5 file, it is malformed, or the walk
/// was cancelled.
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

/// Prints what a fetch did: per outcome, how many files, and the bytes received.
///
/// # Arguments
///
/// * `summary` - the fetch's result.
/// * `json` - print the root, bytes, seconds and every file with its outcome as JSON instead.
fn print_fetch(summary: &FetchSummary, json: bool) {
  let count = |outcome: Fetched| summary.files.iter().filter(|f| f.outcome == outcome).count();

  if json {
    let files: Vec<_> = summary
      .files
      .iter()
      .map(|f| serde_json::json!({ "path": f.path, "bytes": f.bytes, "outcome": format!("{:?}", f.outcome) }))
      .collect();

    let out = serde_json::json!({
      "root": summary.root, "downloaded": summary.downloaded, "seconds": summary.elapsed.as_secs_f64(),
      "files": files,
    });

    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());

    return;
  }

  println!(
    "{} files in {}: {} downloaded, {} resumed, {} already present; {} received in {:.1} s",
    summary.files.len(),
    summary.root.display(),
    count(Fetched::Downloaded),
    count(Fetched::Resumed),
    count(Fetched::Present),
    human_bytes(summary.downloaded),
    summary.elapsed.as_secs_f64()
  );
}

/// Builds a dataset into the store and prints what was done, the dataset index, and (when something was lowered) the
/// omissions summed over recordings.
///
/// Warns when the registry expects capabilities the lowered data does not give.
///
/// # Arguments
///
/// * `store` - the store the units, recordings and indexes are published to.
/// * `adapter` - the dataset's adapter.
/// * `root` - the dataset's source folder.
/// * `options` - jobs and the cancellation token.
/// * `json` - print the summary, every unit and the index as JSON instead.
///
/// # Errors
///
/// Whatever [`the::ingest::build`] returns (a missing source folder, a malformed unit, an I/O error,
/// cancellation), [`IngestError`] if the registry cannot be read, or a recording that cannot be opened while
/// omissions are summed.
fn build(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
  json: bool,
) -> Result<ExitCode, IngestError> {
  let summary = the::ingest::build(store, adapter, root, options)?;
  let unmet = data::registry::unmet(&summary.dataset, summary.capabilities())?;
  let times = summary.times();

  if json {
    let units: Vec<_> = summary
      .units
      .iter()
      .map(|u| {
        serde_json::json!({
          "name": u.name, "native": u.native, "recording": u.recording, "lowered": u.lowered,
          "seconds": { "native": u.times.native.as_secs_f64(), "lower": u.times.lower.as_secs_f64() },
        })
      })
      .collect();

    let out = serde_json::json!({
      "dataset": summary.dataset, "key": summary.key, "outcome": summary.outcome, "source": summary.source_key,
      "nothing_done": summary.nothing_done(), "parsed": summary.parsed(), "lowered": summary.lowered(),
      "swept": summary.swept, "seconds": summary.elapsed.as_secs_f64(), "units": units, "index": summary.index,
      "unmet": unmet,
    });

    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());

    return Ok(ExitCode::SUCCESS);
  }

  if !unmet.is_empty() {
    tracing::warn!(
      dataset = summary.dataset,
      unmet = unmet.join(", "),
      "datasets/registry.toml expects capabilities the lowered data does not give; update the registry or the adapter"
    );
  }

  let n = summary.units.len();

  if summary.nothing_done() {
    println!(
      "{}: every unit, recording and index was already in the store; nothing to do ({:.2} s)",
      summary.dataset,
      summary.elapsed.as_secs_f64()
    );
  } else {
    println!(
      "{}: {n} units; {} parsed now, {} recordings lowered now, the rest already in the store; index {:?} ({:.1} s \
       wall)",
      summary.dataset,
      summary.parsed(),
      summary.lowered(),
      summary.outcome,
      summary.elapsed.as_secs_f64()
    );

    println!(
      "summed over units: native {:.1} s, lower {:.1} s",
      times.native.as_secs_f64(),
      times.lower.as_secs_f64()
    );
  }

  if summary.swept > 0 {
    println!("removed {} staging entries left by an interrupted run", summary.swept);
  }

  println!(
    "source index {}, pinned as `{}`",
    summary.source_key,
    source_pin(&summary.dataset)
  );

  print_index(summary.key, &summary.index);

  // Summing omissions opens every recording: done when this run lowered something, not on a rerun that did nothing.
  if !summary.nothing_done() {
    print_omissions(store, &summary)?;
  }

  Ok(ExitCode::SUCCESS)
}

/// Prints a dataset index: its card, pin, recordings, subjects, tasks, events and texts by kind, capabilities and
/// verification.
///
/// # Arguments
///
/// * `key` - the index artifact's key, printed so the reader can find it in the store.
/// * `index` - the index itself.
fn print_index(key: Key, index: &the::ir::DatasetIndex) {
  let card = &index.card;

  println!(
    "dataset {} ({}, {}) index {key}, pinned as `{}`",
    card.id,
    card.name,
    card.version,
    dataset_pin(&card.id)
  );

  let mut events = std::collections::BTreeMap::<&str, u64>::new();

  for recording in &index.recordings {
    for (kind, n) in &recording.events {
      *events.entry(kind.as_str()).or_default() += n;
    }
  }

  let list = |items: Vec<String>| items.join(", ");

  println!(
    "  {} recordings; {} subjects; tasks {}",
    index.recordings.len(),
    index.subjects.len(),
    index.tasks.join(", ")
  );

  println!(
    "  events: {}",
    list(events.iter().map(|(k, n)| format!("{n} {k}")).collect())
  );

  println!(
    "  texts: {}; shared across subjects: {}",
    list(index.texts.iter().map(|(k, n)| format!("{n} {k}")).collect()),
    index.shared_texts
  );

  println!(
    "  capabilities: {}",
    list(index.capabilities.iter().map(|c| c.name().to_owned()).collect())
  );

  println!(
    "  {}: {}",
    if index.verified { "verified" } else { "UNVERIFIED" },
    index.verification
  );
}

/// Prints the omissions summed over recordings, by what is omitted, and every recording's provenance notes.
///
/// Opens every recording of the pinned dataset, so it costs one manifest read per recording.
///
/// # Arguments
///
/// * `store` - the store holding the pinned dataset.
/// * `summary` - the build whose dataset is read; nothing is printed when it has no pin.
///
/// # Errors
///
/// [`IngestError`] if the pin or a recording cannot be read.
fn print_omissions(store: &Store, summary: &BuildSummary) -> Result<(), IngestError> {
  let Some((_, dataset)) = pinned_dataset(store, &summary.dataset)? else {
    return Ok(());
  };

  let mut totals = std::collections::BTreeMap::<String, u64>::new();
  let mut notes = Vec::new();

  for entry in &dataset.index().recordings {
    let recording = dataset.recording(store, entry)?;
    let provenance = &recording.meta().provenance;

    for omission in &provenance.omissions {
      *totals.entry(omission.what.clone()).or_default() += omission.count;
    }

    for note in &provenance.notes {
      notes.push(format!("{} {}: {note}", entry.id.subject, entry.id.task));
    }
  }

  if !totals.is_empty() {
    println!("  omitted (kept in the native artifact), summed over recordings:");

    for (what, count) in totals {
      println!("    {count:>9}  {what}");
    }
  }

  if !notes.is_empty() {
    println!("  notes:");

    for note in notes {
      println!("    {note}");
    }
  }

  Ok(())
}

/// Prints what is built: per dataset, its pinned dataset index and its pinned source index with per-unit parity.
///
/// # Arguments
///
/// * `store` - the store to look in.
/// * `only` - one dataset id; every implemented dataset when `None`.
/// * `json` - print one array of `{dataset, source, index}` objects instead.
///
/// # Errors
///
/// [`IngestError::UnknownDataset`] for an id with no adapter, or an error if a pin or an index cannot be read.
fn status(store: &Store, only: Option<&str>, json: bool) -> Result<ExitCode> {
  let ids: Vec<&str> = match only {
    Some(id) => vec![data::adapter(id)?.id()],
    None => data::IMPLEMENTED.to_vec(),
  };

  let mut found = Vec::new();

  for id in ids {
    let source = pinned_source(store, id)?;
    let dataset = pinned_dataset(store, id)?.map(|(key, dataset)| (key, dataset.index().clone()));

    if source.is_some() || dataset.is_some() {
      found.push((id, source, dataset));
    }
  }

  if found.is_empty() {
    println!("nothing built yet: run `the ingest build --dataset ID` (add `--fetch` to download it first)");
    return Ok(ExitCode::SUCCESS);
  }

  if json {
    let out: Vec<_> = found
      .iter()
      .map(|(id, source, dataset)| {
        serde_json::json!({
          "dataset": id,
          "source": source.as_ref().map(|(key, index)| serde_json::json!({ "key": key, "index": index })),
          "index": dataset.as_ref().map(|(key, index)| serde_json::json!({ "key": key, "index": index })),
        })
      })
      .collect();

    println!("{}", serde_json::to_string_pretty(&out)?);

    return Ok(ExitCode::SUCCESS);
  }

  for (_, source, dataset) in &found {
    if let Some((key, index)) = dataset {
      print_index(*key, index);
    }

    if let Some((key, source)) = source {
      print_source(*key, source);
    }
  }

  Ok(ExitCode::SUCCESS)
}

/// Every unsigned integer field of a unit's summary, top level only and in the summary's key order: the counts an
/// adapter chose to index. Anything that is not a JSON object yields nothing.
fn counts(unit: &UnitRecord) -> Vec<(String, u64)> {
  unit
    .summary
    .as_object()
    .into_iter()
    .flatten()
    .filter_map(|(name, value)| value.as_u64().map(|n| (name.clone(), n)))
    .collect()
}

/// Prints a source index as a table: per unit, its source bytes, the counts its summary holds, its native bytes by
/// group and its parity, then a total row.
///
/// The columns come from the first unit: an adapter writes the same summary fields for every unit.
///
/// # Arguments
///
/// * `key` - the source index artifact's key.
/// * `source` - the source index.
fn print_source(key: Key, source: &SourceIndex) {
  println!(
    "source index {key}: {} units{}, {}",
    source.units.len(),
    source
      .native
      .as_ref()
      .map(|kind| format!(" parsed as {kind}"))
      .unwrap_or_default(),
    if source.verified {
      "verified"
    } else {
      "UNVERIFIED (run `the ingest verify`)"
    }
  );

  let columns: Vec<String> = source
    .units
    .first()
    .map(counts)
    .unwrap_or_default()
    .into_iter()
    .map(|(n, _)| n)
    .collect();

  let groups: Vec<&String> = source
    .units
    .first()
    .map(|u| u.bytes.keys().collect())
    .unwrap_or_default();

  let mut header = format!("{:<24} {:>9}", "unit", "source");

  for column in &columns {
    let _ = write!(header, " {:>10}", clip(column, 10));
  }

  for group in &groups {
    let _ = write!(header, " {:>9}", group.trim_end_matches('/'));
  }

  println!("{header}  parity");

  let mut totals = vec![0_u64; groups.len() + 1];

  for unit in &source.units {
    let mut line = format!("{:<24} {:>9}", unit.name, human_bytes(unit.source_bytes()));
    totals[0] += unit.source_bytes();

    let values: std::collections::BTreeMap<String, u64> = counts(unit).into_iter().collect();

    for column in &columns {
      let _ = write!(line, " {:>10}", values.get(column).copied().unwrap_or(0));
    }

    for (i, group) in groups.iter().enumerate() {
      let bytes = unit.bytes.get(*group).copied().unwrap_or(0);
      totals[i + 1] += bytes;

      let _ = write!(line, " {:>9}", human_bytes(bytes));
    }

    println!("{line}  {}", parity_text(&unit.parity));
  }

  let mut line = format!("{:<24} {:>9}", "total", human_bytes(totals[0]));
  line.push_str(&" ".repeat(11 * columns.len()));

  for total in &totals[1..] {
    let _ = write!(line, " {:>9}", human_bytes(*total));
  }

  println!("{line}");
}

/// One unit's parity in words: `unchecked`, `pass (N patterns)` or `FAIL (M of N patterns)`.
fn parity_text(parity: &ParityStatus) -> String {
  match parity {
    ParityStatus::Unchecked => "unchecked".to_owned(),
    ParityStatus::Pass { patterns, .. } => format!("pass ({patterns} patterns)"),
    ParityStatus::Fail {
      patterns, mismatched, ..
    } => format!("FAIL ({mismatched} of {patterns} patterns)"),
  }
}

/// Verifies every unit against the reference digests in `references`, prints the result and chooses the exit status.
///
/// The run fails (exit 1) when a unit has no reference (unless `allow_missing`), when a checked unit fails, or when
/// a unit not rechecked here failed earlier: a partial check never reads as a pass.
///
/// # Arguments
///
/// * `store` - the store holding the built source index.
/// * `adapter` - the dataset's adapter, which digests each native artifact.
/// * `references` - the folder of `<stem>.json` reference digests.
/// * `allow_missing` - succeed even if some units have no reference (the dataset then stays unverified).
/// * `options` - jobs and the cancellation token.
/// * `json` - print the counts and every unit as JSON instead.
///
/// # Errors
///
/// Whatever [`the::ingest::verify`] returns: nothing built yet, `references` not a directory, an
/// unreadable digest, an I/O error or cancellation.
fn verify(
  store: &Store,
  adapter: &dyn Adapter,
  references: &Path,
  allow_missing: bool,
  options: &Options,
  json: bool,
) -> Result<ExitCode, IngestError> {
  let summary = the::ingest::verify(store, adapter, references, options)?;
  let (checked, failed, missing) = (summary.checked(), summary.failed(), summary.missing());

  // Units with no reference this run keep their earlier status, which may be a failure.
  let carried_failures: Vec<&str> = summary
    .units
    .iter()
    .filter(|u| u.reference.is_none() && matches!(u.status, ParityStatus::Fail { .. }))
    .map(|u| u.name.as_str())
    .collect();

  if json {
    let units: Vec<_> = summary
      .units
      .iter()
      .map(|u| {
        serde_json::json!({
          "name": u.name, "reference": u.reference, "status": u.status, "outcome": u.outcome,
        })
      })
      .collect();

    let out = serde_json::json!({
      "source": summary.source_key, "dataset": summary.dataset, "verified": summary.source.verified,
      "checked": checked, "failed": failed, "missing": missing, "carried_failures": carried_failures, "units": units,
    });

    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
  } else {
    for unit in &summary.units {
      match (&unit.reference, &unit.status) {
        (None, _) => println!("{:<24} no reference digest", unit.name),
        (Some(_), status) => {
          println!("{:<24} {}", unit.name, parity_text(status));

          if let ParityStatus::Fail { key, .. } = status
            && let Ok(Some(artifact)) = store.get(key)
          {
            println!("    the comparison: {}", artifact.dir.join("parity.json").display());
          }
        }
      }
    }

    println!(
      "{} of {checked} checked units pass; source index {} pinned as `{}`, {}",
      checked - failed,
      summary.source_key,
      source_pin(adapter.id()),
      if summary.source.verified {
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
      "error: {} of {} units have no reference digest in {}: {} (pass --allow-missing to accept a partial check)",
      missing.len(),
      summary.units.len(),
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

#[cfg(test)]
mod tests {
  use std::process::ExitCode;

  use the::ingest::IngestError;
  use the::store::StoreError;

  use the::store::{Cancel, Store};

  use super::{Action, INTERRUPTED, run, settle};

  /// A cancelled token, as the first interrupt leaves it.
  fn cancelled() -> Cancel {
    let cancel = Cancel::new();
    cancel.cancel();

    cancel
  }

  #[test]
  fn a_cancelled_fetch_or_build_returns_interrupted_without_touching_the_network_or_a_unit()
  -> Result<(), Box<dyn std::error::Error>> {
    let work = tempfile::tempdir()?;
    let store = Store::open(work.path().join("store"))?;
    // Never read: the build stops before its first unit starts, so the bytes need not be a MAT file.
    std::fs::write(work.path().join("resultsZAA_NR.mat"), "never parsed")?;

    let source = Some(work.path().to_path_buf());

    let actions = [
      Action::Fetch {
        dataset: "zuco1".to_owned(),
        source: source.clone(),
        jobs: Some(1),
      },
      Action::Build {
        dataset: "zuco1".to_owned(),
        source,
        fetch: false,
        jobs: Some(1),
      },
    ];

    for action in &actions {
      let code = run(|| Ok(store.clone()), action, true, &cancelled())?;
      assert_eq!(code, ExitCode::from(INTERRUPTED), "{action:?}");
    }

    assert_eq!(store.status()?.artifacts, 0, "nothing was built");

    Ok(())
  }

  #[test]
  fn a_cancellation_from_either_layer_settles_as_interrupted() -> Result<(), Box<dyn std::error::Error>> {
    for cancelled in [IngestError::Cancelled, IngestError::Store(StoreError::Cancelled)] {
      assert_eq!(settle(Err(cancelled), "interrupted")?, ExitCode::from(INTERRUPTED));
    }

    Ok(())
  }

  #[test]
  fn any_other_result_passes_through_settle_unchanged() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(settle(Ok(ExitCode::FAILURE), "unused")?, ExitCode::FAILURE);

    let error = settle(Err(IngestError::NoRemote("zuco9".to_owned())), "unused")
      .err()
      .ok_or("an error")?;

    assert!(error.to_string().contains("zuco9"), "{error}");

    Ok(())
  }
}
