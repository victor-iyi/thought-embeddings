//! Builds the layers and installs the subscriber: [`install`], the [`Guard`] it returns, and the helpers that open
//! a log file and parse a filter.

use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{self, IsTerminal};
use std::path::Path;
use std::sync::mpsc::{RecvTimeoutError, sync_channel};
use std::time::{Duration, Instant};

use tracing_chrome::{ChromeLayerBuilder, FlushGuard};
use tracing_error::ErrorLayer;
use tracing_indicatif::IndicatifLayer;
use tracing_indicatif::filter::{IndicatifFilter, hide_indicatif_span_fields};
use tracing_indicatif::style::ProgressStyle;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::FilterExt as _;
use tracing_subscriber::fmt::format::DefaultFields;
use tracing_subscriber::fmt::writer::BoxMakeWriter;
use tracing_subscriber::layer::{Layer as _, SubscriberExt as _};
use tracing_subscriber::util::SubscriberInitExt as _;

use super::log_writer::{LogGuard, log_writer};
use super::{ForwardLayer, LOG_ENV, Options, Record, TelemetryError};

// Bars belong to spans that opted in, and those set a length, so the template always has a bar to draw.
/// The `indicatif` template of every progress bar: spinner, span name and fields, bar, count, elapsed time and ETA.
const PROGRESS_TEMPLATE: &str = "{span_child_prefix}{spinner:.green} {span_name}{{{span_fields}}} \
   {wide_bar:.cyan/blue} {human_pos}/{human_len} {elapsed_precise} eta {eta}";

/// Keeps the file writers alive; dropping it flushes the JSON log and closes the Chrome trace.
///
/// [`init`](super::init) returns one. Bind it to a name that lives as long as the work: `let _guard = ...`, not
/// `let _ = ...`, which drops it at once. Let it drop when the process is about to exit.
///
/// The drop waits until the log's writer thread has written every queued line, however long the disk takes.
///
/// # Examples
///
/// ```standalone_crate
/// use the::telemetry::{self, Options};
///
/// let dir = tempfile::tempdir()?;
/// let log = dir.path().join("run.jsonl");
/// let guard = telemetry::init(Options { console: false, json_log: Some(log.clone()), ..Options::default() })?;
/// tracing::info!(target: "the_example", "started");
///
/// // The line is queued for a writer thread; dropping the guard writes what is queued and stops the thread.
/// drop(guard);
/// assert!(std::fs::read_to_string(&log)?.contains(r#""message":"started""#));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[must_use = "dropping the guard stops the file writers"]
#[derive(Default)]
pub struct Guard {
  /// The JSON log's writer thread; dropping it flushes the queued lines. `None` without a JSON log.
  json: Option<LogGuard>,
  /// The Chrome trace's writer; dropping it writes the closing bracket. `None` without a trace.
  chrome: Option<FlushGuard>,
}

impl Guard {
  // A plain drop waits for the log however long its sink takes, which is right at the end of a run and wrong for a
  // process told to exit now: a sink that never takes another byte would hold that exit for ever.
  /// Stops the file writers as a drop does, but waits at most `wait` for them.
  ///
  /// Returns whether both files were finished in time: every queued log line written, and the Chrome trace closed.
  /// If not, what was still queued is lost when the process exits.
  ///
  /// Use it only where the process must exit at once (a second interrupt). Everywhere else let the guard drop.
  ///
  /// # Examples
  ///
  /// ```standalone_crate
  /// use std::time::Duration;
  ///
  /// use the::telemetry::{self, Options};
  ///
  /// let dir = tempfile::tempdir()?;
  /// let log = dir.path().join("run.jsonl");
  /// let guard = telemetry::init(Options { console: false, json_log: Some(log.clone()), ..Options::default() })?;
  /// tracing::warn!(target: "the_example", "leaving now");
  ///
  /// // A working disk takes the line long before the wait runs out.
  /// assert!(guard.release_within(Duration::from_secs(5)));
  /// assert!(std::fs::read_to_string(&log)?.contains(r#""message":"leaving now""#));
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  #[must_use = "false means queued log lines or trace events were left unwritten"]
  pub fn release_within(mut self, wait: Duration) -> bool {
    let deadline = Instant::now() + wait;
    let written = self.json.take().is_none_or(|json| json.stop_within(wait));

    let Some(chrome) = self.chrome.take() else {
      return written;
    };

    // The trace's guard can only be dropped, and its drop waits for its own writer thread. So it is dropped on a
    // thread of its own, and this one waits for that thread no longer than the time left.
    let (closing, closed) = sync_channel::<()>(0);

    let dropper = std::thread::Builder::new()
      .name("the-trace-close".to_owned())
      .spawn(move || {
        let _closing = closing;

        drop(chrome);
      });

    // Without a thread to wait on there is nothing to bound: the trace is left as it is.
    if dropper.is_err() {
      return false;
    }

    let left = deadline.saturating_duration_since(Instant::now());

    written && closed.recv_timeout(left) != Err(RecvTimeoutError::Timeout)
  }
}

impl fmt::Debug for Guard {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("Guard")
      .field("json", &self.json.is_some())
      .field("chrome", &self.chrome.is_some())
      .finish()
  }
}

/// Opens the file a log or a trace is written to, creating its parent directories when missing.
///
/// `options` says how the file is opened: appending for a log, truncating for a trace.
///
/// # Errors
///
/// [`TelemetryError::Open`], naming `path`, if a directory or the file cannot be created or opened.
fn open_with_parents(path: &Path, options: &OpenOptions) -> Result<File, TelemetryError> {
  let open = || {
    if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
      std::fs::create_dir_all(parent)?;
    }

    options.open(path)
  };

  open().map_err(|source| TelemetryError::Open {
    path: path.to_owned(),
    source,
  })
}

/// Opens `path` for appending, creating it and its parent directories when missing: a JSON log keeps earlier runs.
///
/// # Errors
///
/// As [`open_with_parents`].
fn open_for_append(path: &Path) -> Result<File, TelemetryError> {
  open_with_parents(path, OpenOptions::new().create(true).append(true))
}

// A trace is one JSON array, so two runs cannot share a file as two runs' log lines can.
/// Creates `path` empty, with its parent directories when missing: a Chrome trace replaces an earlier one.
///
/// # Errors
///
/// As [`open_with_parents`].
fn create_truncated(path: &Path) -> Result<File, TelemetryError> {
  open_with_parents(path, OpenOptions::new().create(true).write(true).truncate(true))
}

/// `THE_LOG`'s filter when it is set and not blank, else one built from `fallback`.
///
/// # Errors
///
/// [`TelemetryError::Filter`] if the directives used do not parse.
fn filter(fallback: &str) -> Result<EnvFilter, TelemetryError> {
  let directives = match the_store::env_var(LOG_ENV).and_then(|value| value.into_string().ok()) {
    Some(directives) if !directives.trim().is_empty() => directives,
    _ => fallback.to_owned(),
  };

  Ok(EnvFilter::builder().parse(directives)?)
}

/// Builds every layer `options` asks for, plus `forward` when one is given, and installs them as the global
/// subscriber.
///
/// The forwarding layer is filtered as the console is.
///
/// # Errors
///
/// As [`init`].
///
/// [`init`]: super::init
pub(super) fn install<F>(options: Options, forward: Option<ForwardLayer<F>>) -> Result<Guard, TelemetryError>
where
  F: Fn(&Record<'_>) + Send + Sync + 'static,
{
  // Checked before any file is opened, so a refused second call leaves no stray log behind.
  if tracing::dispatcher::has_been_set() {
    return Err(TelemetryError::AlreadyInitialised);
  }

  let Options {
    verbosity,
    color,
    console,
    progress,
    json_log,
    chrome,
  } = options;

  // Per-layer filters: the files keep their own level instead of inheriting the console's.
  let console_filter = || filter(verbosity.directives());
  let file_filter = || filter(verbosity.files());
  let stderr_is_terminal = io::stderr().is_terminal();

  let bars = (console && progress && stderr_is_terminal)
    .then(|| -> Result<_, TelemetryError> {
      Ok(
        IndicatifLayer::new()
          .with_progress_style(ProgressStyle::with_template(PROGRESS_TEMPLATE)?)
          .with_span_field_formatter(hide_indicatif_span_fields(DefaultFields::new())),
      )
    })
    .transpose()?;

  // Log lines go through the bars' writer, so they print above live bars instead of tearing them.
  let console_layer = if console {
    let writer = match &bars {
      Some(bars) => BoxMakeWriter::new(bars.get_stderr_writer()),
      None => BoxMakeWriter::new(io::stderr),
    };

    Some(
      tracing_subscriber::fmt::layer()
        .compact()
        .with_ansi(color.resolve(stderr_is_terminal))
        .with_timer(tracing_subscriber::fmt::time::uptime())
        .with_writer(writer)
        .with_filter(console_filter()?),
    )
  } else {
    None
  };

  let bars = match bars {
    Some(bars) => Some(bars.with_filter(IndicatifFilter::new(false).and(console_filter()?))),
    None => None,
  };

  let forward = match forward {
    Some(forward) => Some(forward.with_filter(console_filter()?)),
    None => None,
  };

  let mut guard = Guard::default();

  let json_layer = match json_log {
    Some(path) => {
      let (writer, worker) = log_writer(open_for_append(&path)?).map_err(|source| TelemetryError::Open {
        path: path.clone(),
        source,
      })?;

      guard.json = Some(worker);

      Some(
        tracing_subscriber::fmt::layer()
          .json()
          .flatten_event(true)
          .with_ansi(false)
          .with_writer(writer)
          .with_filter(file_filter()?),
      )
    }
    None => None,
  };

  let chrome_layer = match chrome {
    Some(path) => {
      let (layer, flush) = ChromeLayerBuilder::new()
        .writer(create_truncated(&path)?)
        .include_args(true)
        .build();

      guard.chrome = Some(flush);

      Some(layer.with_filter(file_filter()?))
    }
    None => None,
  };

  tracing_subscriber::registry()
    .with(ErrorLayer::default().with_filter(console_filter()?))
    .with(console_layer)
    .with(bars)
    .with(json_layer)
    .with(chrome_layer)
    .with(forward)
    .try_init()
    .map_err(|_| TelemetryError::AlreadyInitialised)?;

  Ok(guard)
}

#[cfg(test)]
mod tests;
