//! `thought_embeddings.init_logging`: the Rust telemetry, with its coarse events forwarded to Python's `logging`.
//!
//! [`init_logging`] installs the process-wide `tracing` subscriber of [`the::telemetry`] once. By
//! default each event becomes one `logging` record ([`forward_to_python`]), under a logger named after the event's
//! Rust target, so Python decides where it goes; with `forward=False` the subscriber prints to stderr itself.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyDict;
use the::telemetry::{self, Color, Options, Record, TelemetryError, Verbosity, logger_name};
use tracing::Level;

/// `logging.getLogger`, looked up on the first forwarded event and reused for every later one.
static GET_LOGGER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// Python's level number for a `tracing` level: `ERROR` 40 down to `DEBUG` 10, and `TRACE`, which Python lacks, at 5.
fn level_number(level: Level) -> u8 {
  match level {
    Level::ERROR => 40,
    Level::WARN => 30,
    Level::INFO => 20,
    Level::DEBUG => 10,
    Level::TRACE => 5,
  }
}

/// Hands one event to `logging.getLogger(<name>).log(...)`.
///
/// The record carries the event's fields as `record.the_fields` and its Rust target as `record.the_target`. An event
/// the logger is not enabled for is dropped before anything is built.
///
/// It never fails the Rust caller. During interpreter shutdown the event is dropped, and an exception raised by the
/// logger or a handler is reported through `sys.unraisablehook`.
fn forward_to_python(record: &Record<'_>) {
  // During interpreter shutdown there is nobody left to tell.
  let _ = Python::try_attach(|py| {
    let result = (|| -> PyResult<()> {
      let get_logger = GET_LOGGER.get_or_try_init(py, || -> PyResult<_> {
        Ok(py.import("logging")?.getattr("getLogger")?.unbind())
      })?;

      let logger = get_logger.bind(py).call1((logger_name(record.target),))?;
      let level = level_number(record.level);

      // Asked first: a logger that would drop the record (Python's default level is WARNING) costs one call, not
      // the fields dictionary and the formatted message.
      if !logger.call_method1("isEnabledFor", (level,))?.is_truthy()? {
        return Ok(());
      }

      let fields = PyDict::new(py);

      for (name, value) in &record.fields {
        fields.set_item(name, value)?;
      }

      let extra = PyDict::new(py);
      extra.set_item("the_fields", fields)?;
      extra.set_item("the_target", record.target)?;

      let kwargs = PyDict::new(py);
      kwargs.set_item("extra", extra)?;
      logger.call_method("log", (level, record.to_string()), Some(&kwargs))?;

      Ok(())
    })();

    if let Err(error) = result {
      // A failing handler must not take the Rust work down with it; Python reports it as unraisable.
      error.write_unraisable(py, None);
    }
  });
}

/// Installs the package's logging once per process, sending the Rust crates' events to Python's `logging`.
///
/// Events from the Rust crates at `level` and above (INFO: one per file or stage, never per sample) are handed to
/// `logging.getLogger('thought_embeddings.<crate>.<module>')`, so `logging.basicConfig`, pytest's `caplog` and any
/// handler see them; each record carries the event's fields as `record.the_fields` and its Rust target as
/// `record.the_target`. A dependency's warnings go to its own logger (`hyper.client`, say), never under
/// `thought_embeddings`. With `forward=False` they are printed to stderr instead, with progress bars when stderr is a
/// terminal. A second call changes nothing; an exception raised while logging is reported through
/// `sys.unraisablehook` and never interrupts the Rust work.
///
/// Args:
///     level: The most detail the Rust crates emit when `$THE_LOG` is unset: `'INFO'` (the default), `'DEBUG'`,
///         `'TRACE'`, or `'WARNING'` for warnings and errors only. `'ERROR'` is the same as `'WARNING'`, since the
///         Rust side has no errors-only level; set the Python logger's level to drop warnings too. Case does not
///         matter, and `'WARN'` is accepted for `'WARNING'`.
///     color: Colour on stderr: `True`, `False`, or `None` to colour a terminal unless `$NO_COLOR` is set. Used only
///         with `forward=False`.
///     forward: Send events to Python's `logging` (the default) rather than printing them to stderr.
///
/// Returns:
///     `True` if this call installed logging, `False` if it was already installed.
///
/// Raises:
///     ValueError: `level` is not a known level, or `$THE_LOG` holds an invalid filter.
///
/// Example:
///     >>> import logging
///     >>> logging.basicConfig(level=logging.INFO)
///     >>> thought_embeddings.init_logging()
///     True
#[pyfunction]
#[pyo3(signature = (
  level: "typing.Literal['TRACE', 'DEBUG', 'INFO', 'WARNING', 'ERROR']" = "INFO",
  *,
  color = None,
  forward = true,
))]
pub(crate) fn init_logging(level: &str, color: Option<bool>, forward: bool) -> PyResult<bool> {
  let verbosity = match level.to_ascii_uppercase().as_str() {
    "TRACE" => Verbosity::Trace,
    "DEBUG" => Verbosity::Debug,
    "INFO" => Verbosity::Normal,
    "WARNING" | "WARN" | "ERROR" => Verbosity::Quiet,
    _ => {
      return Err(PyValueError::new_err(format!(
        "unknown level {level:?}: use 'TRACE', 'DEBUG', 'INFO', 'WARNING' or 'ERROR'"
      )));
    }
  };

  let options = Options {
    verbosity,
    color: match color {
      None => Color::Auto,
      Some(true) => Color::Always,
      Some(false) => Color::Never,
    },
    // Forwarded events are Python's to print; printing them here too would show each twice.
    console: !forward,
    progress: true,
    json_log: None,
    chrome: None,
  };

  // The telemetry crate refuses a second install itself (an earlier subscriber, or a racing call that lost to
  // `set_global_default`, is `AlreadyInitialised`), so no flag of our own is needed.
  let result = if forward {
    telemetry::init_with_forward(options, forward_to_python)
  } else {
    telemetry::init(options)
  };

  match result {
    // No file sinks are configured, so the guard holds no writer to keep alive.
    Ok(_guard) => Ok(true),
    // This module, or another library, installed a global subscriber first; it stays.
    Err(TelemetryError::AlreadyInitialised) => Ok(false),
    Err(error) => Err(PyValueError::new_err(error.to_string())),
  }
}
