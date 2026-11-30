//! What a host asks telemetry to install, and why installing can fail: [`Options`] and [`TelemetryError`].

use std::io;
use std::path::PathBuf;

use super::{Color, LOG_ENV, Verbosity};

/// What [`init`] installs; [`Options::default`] is a coloured-when-possible console at [`Verbosity::Normal`] with
/// progress bars and no files.
///
/// [`init`]: super::init
#[derive(Debug, Clone)]
pub struct Options {
  /// Console level when `THE_LOG` is unset.
  pub verbosity: Verbosity,
  /// Console colour.
  pub color: Color,
  /// Print events to stderr; a host that forwards events elsewhere may turn this off.
  pub console: bool,
  /// Draw progress bars for opted-in spans; they are drawn only when stderr is a terminal.
  pub progress: bool,
  /// Append events, as JSON lines, to this file: `THE_LOG`'s, else [`Verbosity::files`]'s, whatever the console shows.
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
///
/// # Examples
///
/// ```
/// use the::telemetry::TelemetryError;
///
/// let error = TelemetryError::Open { path: "/logs/run.log".into(), source: std::io::Error::other("read-only") };
/// assert_eq!(error.to_string(), "cannot open the log file /logs/run.log");
/// assert_eq!(TelemetryError::AlreadyInitialised.to_string(), "telemetry is already set up in this process");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum TelemetryError {
  /// A global subscriber is already installed in this process; the first one stays.
  #[error("telemetry is already set up in this process")]
  AlreadyInitialised,
  /// `THE_LOG` holds directives `EnvFilter` cannot parse.
  #[error("{LOG_ENV} is not a valid filter; write log directives such as `info` or `the_train=debug`")]
  Filter {
    /// The parse failure.
    #[from]
    source: tracing_subscriber::filter::ParseError,
  },
  /// A log or trace file could not be opened.
  #[error("cannot open the log file {path}")]
  Open {
    /// The file.
    path: PathBuf,
    /// The failure.
    source: io::Error,
  },
  /// The progress bar template is malformed.
  #[error("the progress bar's template is malformed")]
  Template(#[from] tracing_indicatif::style::TemplateError),
}
