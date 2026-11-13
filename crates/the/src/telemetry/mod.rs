//! One `tracing` subscriber for every thought-embeddings host: the `the` binary, the Python package, and tests.
//!
//! [`init`] installs it, once per process. It holds:
//!
//! - a compact console on stderr, with live progress bars when stderr is a terminal;
//! - the span-trace layer that `color-eyre` reads for its error reports;
//! - an optional JSON-lines log file and an optional Chrome trace.
//!
//! The console shows what `THE_LOG` asks for, else what the [`Verbosity`] does. The two files have a level of their
//! own: `THE_LOG`'s, else [`Verbosity::files`]'s. So a quiet console still leaves a detailed log.
//!
//! [`init_with_forward`] adds a [`ForwardLayer`]. It hands each event at [`Verbosity::level`] and above to a
//! callback; the Python package uses it to pass events on to `logging`.
//!
//! # Progress bars
//!
//! Library crates report progress through `tracing` alone and never choose a subscriber. A span that should draw a
//! bar declares the field `indicatif.pb_show`. It then sets its length and position through [`IndicatifSpanExt`].
//! That trait comes from `tracing-indicatif`, which a library may depend on: it installs nothing. Without a progress
//! layer, as under Python, in a pipe or in tests, those calls do nothing.
//!
//! Bars are drawn only when stderr is a terminal. A run whose stderr is a file or a pipe (under `nohup`, a
//! scheduler, or `2> run.log`) draws none: it shows log lines only. So long work should also log a line at each step
//! that matters, as the ingest engine does for each unit it lowers.
//!
//! ```
//! use the::telemetry::IndicatifSpanExt;
//!
//! let span = tracing::info_span!("parse", files = 3, indicatif.pb_show = tracing::field::Empty);
//! span.pb_set_length(3);
//! let _entered = span.enter();
//! for _ in 0..3 {
//!   span.pb_inc(1);
//! }
//! // No subscriber is installed here, so the span is disabled and every bar call above was a no-op, not an error.
//! assert!(span.is_disabled());
//! ```
//!
//! # Installing
//!
//! A host calls [`init`] once, early, and holds the [`Guard`] until it exits; `cargo run -p the
//! --example progress` shows the console and the bars.
//!
//! ```standalone_crate
//! use the::telemetry::{self, Options, Verbosity};
//!
//! let dir = tempfile::tempdir()?;
//! let log = dir.path().join("logs").join("run.jsonl");
//! let guard = telemetry::init(Options {
//!   verbosity: Verbosity::Quiet,
//!   console: false,
//!   json_log: Some(log.clone()),
//!   ..Options::default()
//! })?;
//! // Below the console's level, but the log file records the workspace's debug events whatever the console shows.
//! tracing::debug!(target: "the_example", files = 3, "parsed");
//! drop(guard); // flushes the log
//!
//! let line = std::fs::read_to_string(&log)?;
//! assert!(line.contains(r#""message":"parsed""#) && line.contains(r#""files":3"#));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod forward;
mod install;
mod log_writer;
mod options;
#[cfg(test)]
mod tests;
mod verbosity;

pub use tracing_indicatif::span_ext::IndicatifSpanExt;

pub use self::forward::{ForwardLayer, Record};
pub use self::install::Guard;
pub use self::options::{Options, TelemetryError};
pub use self::verbosity::{Color, Verbosity};

/// The environment variable whose filter directives override the verbosity, as in `THE_LOG=the_ingest=trace`.
pub const LOG_ENV: &str = "THE_LOG";

/// The logger a host with named loggers (Python's `logging`) gives this workspace's events: this one, or a child of
/// it.
pub const LOGGER: &str = "thought_embeddings";

/// The prefix of every workspace library crate's `tracing` target (`the_store`, `the_ingest`, ...).
const CRATE_PREFIX: &str = "the_";

// The facade and the `the` binary share the crate name `the`; their module names never overlap (`telemetry` and
// `dotenv` against `bench`, `host`, `ingest`, ...), so one mapping serves both.
/// The prefix of the facade's and the `the` binary's module targets (`the::telemetry`, `the::bench`).
const MODULE_PREFIX: &str = "the::";

// A dependency's event keeps its own name (`hyper::client` -> `hyper.client`), so it never passes as the workspace's
// own.
/// The dotted logger name for a `tracing` target: `the_ingest::pipeline` -> `thought_embeddings.ingest.pipeline`.
///
/// Workspace library crates (`the_*`) and the modules of the facade and the `the` binary (`the::*`) map under
/// [`LOGGER`]. Any other target keeps its own name, with `::` turned into `.`.
///
/// # Examples
///
/// ```
/// use the::telemetry::logger_name;
///
/// assert_eq!(logger_name("the_store::gc"), "thought_embeddings.store.gc");
/// assert_eq!(logger_name("the::bench"), "thought_embeddings.bench");
/// assert_eq!(logger_name("hyper::client"), "hyper.client");
/// ```
#[must_use]
pub fn logger_name(target: &str) -> String {
  if let Some(rest) = target.strip_prefix(CRATE_PREFIX) {
    return format!("{LOGGER}.{}", rest.replace("::", "."));
  }

  match target.strip_prefix(MODULE_PREFIX) {
    Some(rest) => format!("{LOGGER}.{}", rest.replace("::", ".")),
    None if target == "the" => LOGGER.to_owned(),
    None => target.replace("::", "."),
  }
}

/// Install the process-wide subscriber; a second call returns [`TelemetryError::AlreadyInitialised`].
///
/// The returned [`Guard`] keeps the file writers alive: hold it until the process is about to exit.
///
/// The parent directories of the JSON log and of the Chrome trace are created when missing. A log is appended to, so
/// it keeps earlier runs; a trace replaces an earlier one.
///
/// # Errors
///
/// - [`TelemetryError::AlreadyInitialised`] if a global subscriber is already installed.
/// - [`TelemetryError::Filter`] if `THE_LOG` holds an invalid filter.
/// - [`TelemetryError::Open`] if a log or trace file cannot be opened.
/// - [`TelemetryError::Template`] if the progress bar template is malformed (a build defect a unit test guards).
///
/// # Examples
///
/// The [module documentation](self) has a complete one.
pub fn init(options: Options) -> Result<Guard, TelemetryError> {
  install::install::<fn(&Record<'_>)>(options, None)
}

/// [`init`], plus a [`ForwardLayer`] that hands `forward` every event at [`Verbosity::level`] and above.
///
/// The forwarded events also pass `THE_LOG` when it is set, so a host sees exactly what its console would. A host
/// that shows the forwarded events itself turns the console off (`console: false`).
///
/// `forward` runs on the thread that emitted the event, inside the emitting call. Keep it cheap, and do not log from
/// it.
///
/// # Errors
///
/// As [`init`].
///
/// # Examples
///
/// ```standalone_crate
/// use std::sync::{Arc, Mutex};
///
/// use the::telemetry::{self, Options, Record};
///
/// let seen = Arc::new(Mutex::new(Vec::new()));
/// let sink = Arc::clone(&seen);
/// let options = Options { console: false, ..Options::default() };
/// let _guard = telemetry::init_with_forward(options, move |record: &Record<'_>| {
///   sink.lock().unwrap().push((record.level, record.message.clone()));
/// })?;
/// tracing::warn!(target: "the_example", "disk nearly full");
///
/// assert_eq!(*seen.lock().unwrap(), [(tracing::Level::WARN, "disk nearly full".to_owned())]);
/// # Ok::<(), telemetry::TelemetryError>(())
/// ```
pub fn init_with_forward<F>(options: Options, forward: F) -> Result<Guard, TelemetryError>
where
  F: Fn(&Record<'_>) + Send + Sync + 'static,
{
  let layer = ForwardLayer::new(forward).with_level(options.verbosity.level());

  install::install(options, Some(layer))
}
