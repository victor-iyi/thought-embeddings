//! One `tracing` subscriber for every zte-rs host: the `zte-rs` binary, the Python package, and tests.
//!
//! [`init`] installs, once per process: a compact console layer on stderr, live progress bars when stderr is a
//! terminal and the span-trace layer `color-eyre` reads, all filtered by `ZTE_LOG` or else the [`Verbosity`]; and an
//! optional JSON-lines log file and an optional Chrome trace, filtered by `ZTE_LOG` or else [`Verbosity::files`].
//! [`init_with_forward`] adds a [`ForwardLayer`], which hands each event at [`Verbosity::level`] and above to a
//! callback (the Python package forwards them to `logging`).
//!
//! # Progress bars
//!
//! Library crates report progress through `tracing` alone and never choose a subscriber. A span that should draw a
//! bar declares the field `indicatif.pb_show`, then sets its length and position through
//! [`IndicatifSpanExt`] (from `tracing-indicatif`, which a library may depend on: it installs nothing). Without a
//! progress layer, as under Python, in a pipe or in tests, those calls do nothing.
//!
//! ```
//! use zte::telemetry::IndicatifSpanExt;
//!
//! let span = tracing::info_span!("parse", files = 3, indicatif.pb_show = tracing::field::Empty);
//! span.pb_set_length(3);
//! let _entered = span.enter();
//! for _ in 0..3 {
//!   span.pb_inc(1);
//! }
//! ```

use std::fmt::{self, Write as _};
use std::fs::{File, OpenOptions};
use std::io::{self, IsTerminal};
use std::path::{Path, PathBuf};

use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_appender::non_blocking::{NonBlockingBuilder, WorkerGuard};
use tracing_chrome::{ChromeLayerBuilder, FlushGuard};
use tracing_error::ErrorLayer;
use tracing_indicatif::IndicatifLayer;
use tracing_indicatif::filter::{IndicatifFilter, hide_indicatif_span_fields};
use tracing_indicatif::style::ProgressStyle;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::FilterExt as _;
use tracing_subscriber::fmt::format::DefaultFields;
use tracing_subscriber::fmt::writer::BoxMakeWriter;
use tracing_subscriber::layer::{Context, Layer, SubscriberExt as _};
use tracing_subscriber::util::SubscriberInitExt as _;

pub use tracing_indicatif::span_ext::IndicatifSpanExt;

/// The environment variable whose filter directives override the verbosity, as in `ZTE_LOG=zte_ingest=trace`.
pub const LOG_ENV: &str = "ZTE_LOG";

/// The logger every zte event goes to in a host with named loggers (Python's `logging`), or to a child of.
pub const LOGGER: &str = "zte";

// A dependency's event keeps its own name (`hyper::client` -> `hyper.client`), so it never passes as zte's own.
/// The dotted logger name for a `tracing` target: `zte_ingest::pipeline` -> `zte.ingest.pipeline`.
#[must_use]
pub fn logger_name(target: &str) -> String {
  match target.strip_prefix("zte_") {
    Some(rest) => format!("{LOGGER}.{}", rest.replace("::", ".")),
    None => target.replace("::", "."),
  }
}

// Bars belong to spans that opted in, and those set a length, so the template always has a bar to draw.
const PROGRESS_TEMPLATE: &str = "{span_child_prefix}{spinner:.green} {span_name}{{{span_fields}}} {wide_bar:.cyan/blue} {human_pos}/{human_len} \
   {elapsed_precise} eta {eta}";

/// How much the console says when `ZTE_LOG` is unset; every zte crate's target starts with `zte`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Verbosity {
  /// Warnings and errors only.
  Quiet,
  /// Information from zte crates, warnings from dependencies.
  #[default]
  Normal,
  /// Debug from zte crates, information from dependencies.
  Debug,
  /// Everything from zte crates, debug from dependencies.
  Trace,
}

impl Verbosity {
  /// The level a command line asks for with `-q` and a count of `-v`; quiet wins.
  #[must_use]
  pub fn from_flags(quiet: bool, verbose: u8) -> Self {
    match (quiet, verbose) {
      (true, _) => Self::Quiet,
      (false, 0) => Self::Normal,
      (false, 1) => Self::Debug,
      (false, _) => Self::Trace,
    }
  }

  /// The `EnvFilter` directives this level stands for.
  #[must_use]
  pub fn directives(self) -> &'static str {
    match self {
      Self::Quiet => "warn",
      Self::Normal => "warn,zte=info",
      Self::Debug => "info,zte=debug",
      Self::Trace => "debug,zte=trace",
    }
  }

  /// The most verbose level this verbosity shows from zte crates: what a [`ForwardLayer`] hands on.
  #[must_use]
  pub fn level(self) -> Level {
    match self {
      Self::Quiet => Level::WARN,
      Self::Normal => Level::INFO,
      Self::Debug => Level::DEBUG,
      Self::Trace => Level::TRACE,
    }
  }

  // A log or trace file is read after the fact, when it is too late to ask for more, so it records zte's debug detail
  // whatever the console shows; `-vv` deepens both. Nothing pays for it unless a file was asked for.
  /// The `EnvFilter` directives for the JSON log and the Chrome trace at this level: never less than debug from zte.
  #[must_use]
  pub fn files(self) -> &'static str {
    match self {
      Self::Quiet | Self::Normal | Self::Debug => Self::Debug.directives(),
      Self::Trace => Self::Trace.directives(),
    }
  }
}

/// Whether console output carries ANSI colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Color {
  /// Colour when the stream is a terminal and `NO_COLOR` is unset or empty.
  #[default]
  Auto,
  /// Always colour.
  Always,
  /// Never colour.
  Never,
}

impl Color {
  /// Whether to colour a stream, given whether it is a terminal.
  #[must_use]
  pub fn resolve(self, is_terminal: bool) -> bool {
    match self {
      Self::Always => true,
      Self::Never => false,
      Self::Auto => is_terminal && std::env::var_os("NO_COLOR").is_none_or(|value| value.is_empty()),
    }
  }
}

/// What [`init`] installs.
#[derive(Debug, Clone)]
pub struct Options {
  /// Console level when `ZTE_LOG` is unset.
  pub verbosity: Verbosity,
  /// Console colour.
  pub color: Color,
  /// Print events to stderr; a host that forwards events elsewhere may turn this off.
  pub console: bool,
  /// Draw progress bars for opted-in spans; they are drawn only when stderr is a terminal.
  pub progress: bool,
  /// Append events, as JSON lines, to this file: `ZTE_LOG`'s, else [`Verbosity::files`]'s, whatever the console shows.
  pub json_log: Option<PathBuf>,
  /// Write a Chrome trace (`chrome://tracing`, Perfetto) of spans to this file, filtered as the JSON log is.
  pub chrome: Option<PathBuf>,
}

impl Default for Options {
  fn default() -> Self {
    Self {
      verbosity: Verbosity::Normal,
      color: Color::Auto,
      console: true,
      progress: true,
      json_log: None,
      chrome: None,
    }
  }
}

/// Why telemetry could not be installed.
#[derive(Debug, thiserror::Error)]
pub enum TelemetryError {
  /// A global subscriber is already installed in this process; the first one stays.
  #[error("telemetry is already initialised in this process")]
  AlreadyInitialised,
  /// `ZTE_LOG` holds directives `EnvFilter` cannot parse.
  #[error("{LOG_ENV} is not a valid filter: {source}")]
  Filter {
    /// The parse failure.
    #[from]
    source: tracing_subscriber::filter::ParseError,
  },
  /// A log or trace file could not be opened.
  #[error("cannot open {path}: {source}")]
  Open {
    /// The file.
    path: PathBuf,
    /// The failure.
    source: io::Error,
  },
  /// The progress bar template is malformed.
  #[error("progress template: {0}")]
  Template(#[from] tracing_indicatif::style::TemplateError),
}

/// Keeps the file writers alive; dropping it flushes the JSON log and closes the Chrome trace.
#[must_use = "dropping the guard stops the file writers"]
#[derive(Default)]
pub struct Guard {
  json: Option<WorkerGuard>,
  chrome: Option<FlushGuard>,
}

impl fmt::Debug for Guard {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("Guard")
      .field("json", &self.json.is_some())
      .field("chrome", &self.chrome.is_some())
      .finish()
  }
}

/// One event as a [`ForwardLayer`] hands it on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record<'a> {
  /// The event's level.
  pub level: Level,
  /// The event's target, usually its module path.
  pub target: &'a str,
  /// The `message` field, empty when the event has none.
  pub message: String,
  /// Every other field as `(name, value)`, sorted by name.
  pub fields: Vec<(&'static str, String)>,
  /// The source file that emitted the event.
  pub file: Option<&'a str>,
  /// The line in that file.
  pub line: Option<u32>,
}

impl fmt::Display for Record<'_> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(&self.message)?;
    for (name, value) in &self.fields {
      write!(f, " {name}={value}")?;
    }

    Ok(())
  }
}

/// A layer that hands every event at or above a level (INFO by default) to a callback.
///
/// The callback runs on the thread that emitted the event, inside the emitting call: keep it cheap, and do not emit
/// `tracing` events from it.
#[derive(Debug, Clone)]
pub struct ForwardLayer<F> {
  callback: F,
  level: Level,
}

impl<F> ForwardLayer<F>
where
  F: Fn(&Record<'_>) + Send + Sync + 'static,
{
  /// Forward INFO, WARN and ERROR events to `callback`.
  pub fn new(callback: F) -> Self {
    Self {
      callback,
      level: Level::INFO,
    }
  }

  /// Forward events at `level` and above instead.
  #[must_use]
  pub fn with_level(mut self, level: Level) -> Self {
    self.level = level;
    self
  }
}

impl<S, F> Layer<S> for ForwardLayer<F>
where
  S: Subscriber,
  F: Fn(&Record<'_>) + Send + Sync + 'static,
{
  fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
    let metadata = event.metadata();
    // `tracing` orders levels by verbosity: TRACE is the greatest.
    if *metadata.level() > self.level {
      return;
    }

    let mut fields = FieldCollector::default();
    event.record(&mut fields);
    fields.fields.sort_unstable_by_key(|(name, _)| *name);

    (self.callback)(&Record {
      level: *metadata.level(),
      target: metadata.target(),
      message: fields.message,
      fields: fields.fields,
      file: metadata.file(),
      line: metadata.line(),
    });
  }
}

#[derive(Default)]
struct FieldCollector {
  message: String,
  fields: Vec<(&'static str, String)>,
}

impl Visit for FieldCollector {
  fn record_str(&mut self, field: &Field, value: &str) {
    if field.name() == "message" {
      value.clone_into(&mut self.message);
    } else {
      self.fields.push((field.name(), value.to_owned()));
    }
  }

  fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
    if field.name() == "message" {
      self.message.clear();
      // Writing into a `String` cannot fail.
      let _ = write!(self.message, "{value:?}");
    } else {
      self.fields.push((field.name(), format!("{value:?}")));
    }
  }
}

/// Install the process-wide subscriber; a second call returns [`TelemetryError::AlreadyInitialised`].
///
/// # Errors
///
/// - [`TelemetryError::AlreadyInitialised`] if a global subscriber is already installed.
/// - [`TelemetryError::Filter`] if `ZTE_LOG` holds an invalid filter.
/// - [`TelemetryError::Open`] if a log or trace file cannot be opened.
pub fn init(options: Options) -> Result<Guard, TelemetryError> {
  install::<fn(&Record<'_>)>(options, None)
}

/// [`init`], plus a [`ForwardLayer`] that hands `forward` every event at [`Verbosity::level`] and above.
///
/// # Errors
///
/// As [`init`].
pub fn init_with_forward<F>(options: Options, forward: F) -> Result<Guard, TelemetryError>
where
  F: Fn(&Record<'_>) + Send + Sync + 'static,
{
  let layer = ForwardLayer::new(forward).with_level(options.verbosity.level());

  install(options, Some(layer))
}

fn open_for_append(path: &Path) -> Result<File, TelemetryError> {
  let open = || {
    if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
      std::fs::create_dir_all(parent)?;
    }
    OpenOptions::new().create(true).append(true).open(path)
  };

  open().map_err(|source| TelemetryError::Open {
    path: path.to_owned(),
    source,
  })
}

/// `ZTE_LOG`'s filter when it is set, else one built from `fallback`.
fn filter(fallback: &str) -> Result<EnvFilter, TelemetryError> {
  let directives = match std::env::var(LOG_ENV) {
    Ok(directives) if !directives.trim().is_empty() => directives,
    _ => fallback.to_owned(),
  };

  Ok(EnvFilter::builder().parse(directives)?)
}

fn install<F>(options: Options, forward: Option<ForwardLayer<F>>) -> Result<Guard, TelemetryError>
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
      // Not lossy: a full buffer (bounded at the builder's default line count) blocks the emitter, never drops.
      let (writer, worker) = NonBlockingBuilder::default()
        .lossy(false)
        .finish(open_for_append(&path)?);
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
      let file = File::create(&path).map_err(|source| TelemetryError::Open { path, source })?;
      let (layer, flush) = ChromeLayerBuilder::new().writer(file).include_args(true).build();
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
mod tests {
  use std::sync::{Arc, Mutex, PoisonError};

  // `SubscriberExt` arrives with the glob: the parent imports it as `_`.
  use super::*;

  #[test]
  fn zte_targets_map_under_the_zte_logger() {
    assert_eq!(logger_name("zte_ingest::pipeline"), "zte.ingest.pipeline");
    assert_eq!(logger_name("zte_store"), "zte.store");
    assert_eq!(logger_name("zte"), "zte");
    assert_eq!(logger_name("zte::telemetry"), "zte.telemetry");
  }

  #[test]
  fn dependency_targets_keep_their_own_names() {
    assert_eq!(logger_name("hyper::client"), "hyper.client");
    assert_eq!(logger_name("rayon"), "rayon");
  }

  type Seen = Vec<(Level, String, Vec<(&'static str, String)>)>;

  fn forwarded(emit: impl FnOnce()) -> Seen {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let layer = ForwardLayer::new(move |record: &Record<'_>| {
      sink.lock().unwrap_or_else(PoisonError::into_inner).push((
        record.level,
        record.message.clone(),
        record.fields.clone(),
      ));
    });
    tracing::subscriber::with_default(tracing_subscriber::registry().with(layer), emit);

    seen.lock().unwrap_or_else(PoisonError::into_inner).clone()
  }

  #[test]
  fn forward_layer_receives_info_events_with_sorted_fields() {
    let seen = forwarded(|| tracing::info!(zeta = 2, alpha = "x", "parsed {}", "file"));

    assert_eq!(
      seen,
      vec![(
        Level::INFO,
        "parsed file".to_owned(),
        vec![("alpha", "x".to_owned()), ("zeta", "2".to_owned())]
      )]
    );
  }

  #[test]
  fn forward_layer_skips_events_below_its_level() {
    let seen = forwarded(|| {
      tracing::debug!("hidden");
      tracing::warn!("shown");
    });

    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].1, "shown");
  }

  #[test]
  fn a_record_displays_as_message_then_fields() {
    let record = Record {
      level: Level::INFO,
      target: "zte",
      message: "done".to_owned(),
      fields: vec![("files", "3".to_owned())],
      file: None,
      line: None,
    };

    assert_eq!(record.to_string(), "done files=3");
  }

  #[test]
  fn quiet_wins_over_verbose_and_counts_saturate() {
    assert_eq!(Verbosity::from_flags(true, 3), Verbosity::Quiet);
    assert_eq!(Verbosity::from_flags(false, 0), Verbosity::Normal);
    assert_eq!(Verbosity::from_flags(false, 1), Verbosity::Debug);
    assert_eq!(Verbosity::from_flags(false, 9), Verbosity::Trace);
  }

  #[test]
  fn every_verbosity_is_a_valid_filter() {
    for verbosity in [Verbosity::Quiet, Verbosity::Normal, Verbosity::Debug, Verbosity::Trace] {
      assert!(
        EnvFilter::builder().parse(verbosity.directives()).is_ok(),
        "{verbosity:?}"
      );
    }
  }

  #[test]
  fn the_files_never_record_less_than_debug_from_zte() {
    for verbosity in [Verbosity::Quiet, Verbosity::Normal, Verbosity::Debug] {
      assert_eq!(verbosity.files(), Verbosity::Debug.directives(), "{verbosity:?}");
    }
    assert_eq!(Verbosity::Trace.files(), Verbosity::Trace.directives());
  }

  #[test]
  fn each_verbosity_forwards_from_the_level_it_shows() {
    assert_eq!(Verbosity::Quiet.level(), Level::WARN);
    assert_eq!(Verbosity::Normal.level(), Level::INFO);
    assert_eq!(Verbosity::Debug.level(), Level::DEBUG);
    assert_eq!(Verbosity::Trace.level(), Level::TRACE);
  }

  #[test]
  fn colour_is_forced_or_refused_regardless_of_the_terminal() {
    assert!(Color::Always.resolve(false));
    assert!(!Color::Never.resolve(true));
    assert!(!Color::Auto.resolve(false));
  }

  #[test]
  fn the_progress_template_parses() {
    assert!(ProgressStyle::with_template(PROGRESS_TEMPLATE).is_ok());
  }
}
