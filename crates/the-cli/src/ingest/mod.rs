//! `the ingest ...`: the dataset engine, for any implemented dataset.
//!
//! Every action but `probe` names a dataset (`--dataset`, `zuco1` by default) and finds its adapter through
//! [`data::adapter`]; nothing here knows a dataset's format.
//!
//! - `probe FILE` prints a MAT v5 file's field tree without a store.
//! - `fetch` downloads the dataset's published files into its source folder.
//! - `build` (alias `parse`) parses every unit natively, lowers it to THE-IR, indexes and pins the dataset; a rerun on
//!   an unchanged source does nothing.
//! - `status` shows what is built: the dataset index and the per-unit source index with parity.
//! - `verify` compares every unit's native digest with an independent reader's and records the result.
//!
//! A folder not given on the command line comes from the environment (`THE_DATA`, `THE_PARITY`, both absolute), else
//! from the workspace's `res/`.
//!
//! A run stopped by an interrupt keeps every finished unit and exits with [`INTERRUPTED`]. A rerun does only the
//! rest.
//!
//! ```sh
//! the ingest probe res/data/zuco1/task1-SR/resultsZAB_SR.mat
//! the ingest build --dataset zuco1 --jobs 4
//! the ingest verify --dataset zuco1 --parity /mnt/parity/zuco1
//! the --json ingest status
//! ```

pub(crate) mod build;
pub(crate) mod fetch;
#[cfg(test)]
mod fixture;
mod index;
mod probe;
mod status;
#[cfg(test)]
mod tests;
mod verify;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Subcommand;
use color_eyre::eyre::{Report, Result, WrapErr as _};
use the::data;
use the::ingest::{IngestError, Options, default_parity, default_source, source_dir};
use the::store::{Cancel, Store, StoreError};

use self::build::{build, report};
use self::fetch::print_fetch;
use self::probe::probe_file;
use self::status::status;
use self::verify::verify;
use crate::host::INTERRUPTED;

/// The dataset a command acts on when none is named.
const DEFAULT_DATASET: &str = the::data::DEFAULT;

/// The `the ingest` actions and their options.
#[derive(Debug, Subcommand)]
pub enum Action {
  /// Show a MAT v5 file's field tree: every path pattern with its classes, storage types, dims and counts.
  #[command(after_long_help = examples!(
    "the ingest probe res/data/zuco1/task1-SR/resultsZAB_SR.mat",
    "the --json ingest probe resultsZAB_SR.mat",
  ))]
  Probe {
    /// The `.mat` file, in the MAT v5 format (a v7.3 file is HDF5 and is refused).
    file: PathBuf,
  },
  /// Download a dataset's published files into its source folder: in parallel, resumable, checksummed.
  #[command(after_long_help = examples!(
    "the ingest fetch --dataset zuco1",
    "the ingest fetch --dataset zuco2 --source /mnt/data/zuco2 --downloads 4",
  ))]
  Fetch {
    /// The dataset, by id.
    #[arg(long, default_value = DEFAULT_DATASET)]
    dataset: String,
    /// Where the files go [default: the dataset id under an absolute `$THE_DATA`, else under `res/data`].
    #[arg(long, value_name = "DIR")]
    source: Option<PathBuf>,
    /// Downloads at once (0 counts as 1; at most 6) [default: 6].
    #[arg(long, value_name = "N", alias = "jobs")]
    downloads: Option<usize>,
    /// List the remote again even when the pinned source index already names every file.
    #[arg(long)]
    refresh: bool,
  },
  /// Parse and lower every unit of a dataset into the store, index and pin it; a rerun on an unchanged source does
  /// nothing.
  #[command(alias = "parse")]
  #[command(after_long_help = examples!(
    "the ingest build --dataset zuco1",
    "the ingest build --dataset zuco1 --fetch --jobs 4",
  ))]
  Build {
    /// The dataset, by id.
    #[arg(long, default_value = DEFAULT_DATASET)]
    dataset: String,
    /// The dataset's source folder [default: the dataset id under an absolute `$THE_DATA`, else under `res/data`].
    #[arg(long, value_name = "DIR", alias = "corpus")]
    source: Option<PathBuf>,
    /// Download whatever the source folder lacks first (as `the ingest fetch`).
    #[arg(long)]
    fetch: bool,
    /// Units run at once (0 counts as 1) [default: the available cores, fewer on a small-memory machine].
    #[arg(long, value_name = "N")]
    jobs: Option<usize>,
    /// With `--fetch`: downloads at once (0 counts as 1; at most 6) [default: 6].
    #[arg(long, value_name = "N", requires = "fetch")]
    downloads: Option<usize>,
    /// With `--fetch`: list the remote again even when the pinned source index already names every file.
    #[arg(long, requires = "fetch")]
    refresh: bool,
  },
  /// Show what is built: per unit, its sources, native artifact and parity, and the dataset index.
  #[command(after_long_help = examples!("the ingest status", "the --json ingest status --dataset zuco1"))]
  Status {
    /// Only this dataset [default: every implemented one].
    #[arg(long)]
    dataset: Option<String>,
  },
  /// Compare every unit's native digest with an independent reader's (`<stem>.json`) and record the result.
  #[command(after_long_help = examples!(
    "the ingest verify --dataset zuco1",
    "the ingest verify --dataset zuco1 --parity /mnt/parity/zuco1 --allow-missing",
  ))]
  Verify {
    /// The dataset, by id.
    #[arg(long, default_value = DEFAULT_DATASET)]
    dataset: String,
    /// The folder of reference digests [default: the dataset id under an absolute `$THE_PARITY`, else under
    /// `res/parity`].
    #[arg(long, value_name = "DIR")]
    parity: Option<PathBuf>,
    /// Succeed even if some units have no reference digest (the dataset then stays unverified).
    #[arg(long)]
    allow_missing: bool,
    /// Units digested at once (0 counts as 1) [default: the available cores, fewer on a small-memory machine].
    #[arg(long, value_name = "N")]
    jobs: Option<usize>,
  },
}

/// Runs one `the ingest` action and returns its exit status.
///
/// `store` opens the store. It is called only by the actions that need one, so `probe` runs without a store. Jobs
/// stop at their next checkpoint once `cancel` is set.
///
/// A cancelled run is reported on stderr and returns [`INTERRUPTED`], not an error. So the caller exits the way a
/// shell expects of an interrupted command.
///
/// # Errors
///
/// An error if the store cannot be opened, the dataset is unknown, a default folder cannot be found, the engine
/// fails (an unreadable source file, a missing reference directory, an I/O error), or a JSON report cannot be
/// written.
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
/// `note` tells the user what the interrupt leaves behind.
///
/// # Errors
///
/// The action's error, unless it is a cancellation ([`is_cancellation`]).
fn settle(result: Result<ExitCode>, note: &str) -> Result<ExitCode> {
  match result {
    Err(error) if is_cancellation(&error) => {
      anstream::eprintln!("{note}");

      Ok(ExitCode::from(INTERRUPTED))
    }
    other => other,
  }
}

/// Whether `error` is a run stopped by its cancellation token, raised by the engine or by the store beneath it.
fn is_cancellation(error: &Report) -> bool {
  error
    .downcast_ref::<IngestError>()
    .is_some_and(IngestError::is_cancelled)
    || matches!(error.downcast_ref::<StoreError>(), Some(StoreError::Cancelled))
}

/// Runs the engine for `fetch`, `build` and `verify`, with `jobs` as [`Options::with_jobs`] reads it and `downloads`
/// as [`Options::with_downloads`] does: the engine's default when not given, and never below 1.
///
/// `action` is `Fetch`, `Build` or `Verify`: [`run`] handles the others, and they never reach here. `cancel` is
/// handed to the engine in its [`Options`].
///
/// # Errors
///
/// [`IngestError::UnknownDataset`] for a dataset with no adapter, [`IngestError::NoDefault`] or
/// [`IngestError::RelativeEnv`] when a folder is not given and cannot be derived, whatever the engine returns
/// ([`IngestError::Cancelled`] included), and a JSON report that cannot be written.
///
/// # Panics
///
/// If called with `Probe` or `Status`, which [`run`] dispatches itself.
fn act(store: &Store, action: &Action, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let options = |jobs: Option<usize>| Options::new(cancel.clone()).with_jobs(jobs);

  match action {
    Action::Fetch {
      dataset,
      source,
      downloads,
      refresh,
    } => {
      let adapter = data::adapter(dataset)?;
      let root = or_default(source.as_deref(), dataset, source_dir)?;
      let options = options(None).with_downloads(*downloads).with_refresh(*refresh);
      let summary = the::ingest::fetch(store, adapter, &root, &options)?;
      print_fetch(&summary, json)?;

      Ok(ExitCode::SUCCESS)
    }
    Action::Build {
      dataset,
      source,
      fetch,
      jobs,
      downloads,
      refresh,
    } => {
      let adapter = data::adapter(dataset)?;
      let options = options(*jobs).with_downloads(*downloads).with_refresh(*refresh);

      if !*fetch {
        let root = or_default(source.as_deref(), dataset, default_source)?;

        return build(store, adapter, &root, &options, json);
      }

      // Units start as their files land; both legs have ended by the time anything prints.
      let root = or_default(source.as_deref(), dataset, source_dir)?;
      let (fetched, built) = the::ingest::fetch_and_build_blocking(store, adapter, &root, &options)?;

      // With `--json` the fetch is not printed on its own: one run prints one document, and the build's holds it.
      if !json {
        print_fetch(&fetched, false)?;
      }

      report(store, &built, Some(&fetched), json)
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
/// A given folder is returned as it is, without checking that it exists. `default` is one of [`default_source`],
/// [`source_dir`] and [`default_parity`].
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
