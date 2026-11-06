//! `zte.init_logging`: the Rust telemetry, with its coarse events forwarded to Python's `logging`.

use std::sync::{Mutex, PoisonError};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyDict;
use tracing::Level;
use zte::telemetry::{self, Color, Options, Record, TelemetryError, Verbosity, logger_name};

// Whether this module installed the subscriber; a mutex so concurrent first calls install it once.
static INSTALLED: Mutex<bool> = Mutex::new(false);

// `logging.getLogger`, looked up once.
static GET_LOGGER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// Python's level number for a `tracing` level; TRACE sits below DEBUG at 5.
fn level_number(level: Level) -> u8 {
  match level {
    Level::ERROR => 40,
    Level::WARN => 30,
    Level::INFO => 20,
    Level::DEBUG => 10,
    Level::TRACE => 5,
  }
}

/// Hands one event to `logging.getLogger(<name>).log(...)`, with the event's fields as `record.zte_fields`.
fn forward_to_python(record: &Record<'_>) {
  // During interpreter shutdown there is nobody left to tell.
  let _ = Python::try_attach(|py| {
    let result = (|| -> PyResult<()> {
      let get_logger = GET_LOGGER.get_or_try_init(py, || -> PyResult<_> {
        Ok(py.import("logging")?.getattr("getLogger")?.unbind())
      })?;
      let logger = get_logger.bind(py).call1((logger_name(record.target),))?;
      let fields = PyDict::new(py);
      for (name, value) in &record.fields {
        fields.set_item(name, value)?;
      }
      let extra = PyDict::new(py);
      extra.set_item("zte_fields", fields)?;
      extra.set_item("zte_target", record.target)?;
      let kwargs = PyDict::new(py);
      kwargs.set_item("extra", extra)?;
      logger.call_method("log", (level_number(record.level), record.to_string()), Some(&kwargs))?;

      Ok(())
    })();
    if let Err(error) = result {
      // A failing handler must not take the Rust work down with it; Python reports it as unraisable.
      error.write_unraisable(py, None);
    }
  });
}

/// Installs zte's logging once per process: the Rust crates' events go to the Python logger `zte`.
///
/// Events from the Rust crates at `level` and above (INFO: one per file or stage, never per sample) are handed to
/// `logging.getLogger('zte.<crate>.<module>')`, so `logging.basicConfig`, pytest's `caplog` and any handler see them;
/// each record carries the event's fields as `record.zte_fields`. A dependency's warnings go to its own logger
/// (`hyper.client`, say), never under `zte`. With `forward=False` they are printed to stderr
/// instead, with progress bars when stderr is a terminal. A second call changes nothing.
///
/// Args:
///     level: The most detail the Rust crates emit when `$ZTE_LOG` is unset: `'INFO'` (the default), `'DEBUG'`,
///         `'TRACE'`, or `'WARNING'`/`'ERROR'` for warnings and errors only. Events at this level and above are
///         forwarded.
///     color: Colour on stderr: `True`, `False`, or `None` to colour a terminal unless `$NO_COLOR` is set. Used only
///         with `forward=False`.
///     forward: Send events to Python's `logging` (the default) rather than printing them to stderr.
///
/// Returns:
///     `True` if this call installed logging, `False` if it was already installed.
///
/// Raises:
///     ValueError: `level` is not a known level, or `$ZTE_LOG` holds an invalid filter.
///
/// Example:
///     >>> import logging
///     >>> logging.basicConfig(level=logging.INFO)
///     >>> zte.init_logging()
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

  // Held only while installing, which never waits on Python.
  let mut installed = INSTALLED.lock().unwrap_or_else(PoisonError::into_inner);
  if *installed {
    return Ok(false);
  }
  let result = if forward {
    telemetry::init_with_forward(options, forward_to_python)
  } else {
    telemetry::init(options)
  };
  match result {
    // No file sinks are configured, so the guard holds no writer to keep alive.
    Ok(_guard) => {
      *installed = true;
      Ok(true)
    }
    // Another library installed a global subscriber first; it stays.
    Err(TelemetryError::AlreadyInitialised) => Ok(false),
    Err(error) => Err(PyValueError::new_err(error.to_string())),
  }
}
