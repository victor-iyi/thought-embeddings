//! `thought_embeddings.init_logging`: the Rust telemetry, with its coarse events forwarded to Python's `logging`.
//!
//! [`init_logging`] installs the process-wide `tracing` subscriber of [`the::telemetry`] once. By
//! default each event becomes one `logging` record ([`forward_to_python`]), under a logger named after the event's
//! Rust target, so Python decides where it goes; with `forward=False` the subscriber prints to stderr itself.
//!
//! A thread that must not wait for the interpreter (an async runtime worker, a Task thread, the completer, a training
//! thread) queues its records instead, in a bounded queue that drops and counts ([`LOG_QUEUE`]); [`drain`] forwards
//! them in order from a thread that may attach.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyDict;
use the::store::Closed;
use the::telemetry::{self, Color, Options, Record, TelemetryError, Verbosity, logger_name};
use tracing::Level;

use crate::task::process;

/// The records the queue holds before it drops and counts the rest.
pub(crate) const LOG_QUEUE: usize = 4096;

// Long-lived Rust threads of this crate whose work must never wait on the interpreter: the Task threads and the
// completer, and the training jobs' threads. Prefixes, matched against the thread's name.
/// The names, by prefix, of the threads that queue their records rather than attach.
const QUEUEING: [&str; 4] = ["the-task ", "the-completer", "the-train", "the-matrix"];

// A run_cancellable worker named `the-train-plan` is a sync call's own thread and forwards directly, as before.
/// Names of the threads that forward directly although a prefix of [`QUEUEING`] matches them.
const DIRECT: [&str; 1] = ["the-train-plan"];

/// `logging.getLogger`, looked up on the first forwarded event and reused for every later one.
static GET_LOGGER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// One record kept for later: what [`Record`] borrows, owned.
pub(crate) struct Queued {
  /// The event's level.
  level: Level,
  /// The event's Rust target.
  target: String,
  /// The message and its fields, as the record displays them.
  text: String,
  /// Every field as `(name, value)`, sorted by name.
  fields: Vec<(&'static str, String)>,
}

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

/// Whether this thread hands its records to Python itself rather than queueing them.
///
/// A thread of the async runtime never attaches; nor do the threads [`QUEUEING`] names. Every other thread (a Python
/// thread, a sync call's worker, a rayon worker, an unnamed thread a dependency started) forwards directly, as it
/// always has.
fn forwards_directly() -> bool {
  if the::store::io::on_runtime() {
    return false;
  }

  let current = std::thread::current();

  let Some(name) = current.name() else {
    return true;
  };

  DIRECT.contains(&name) || !QUEUEING.iter().any(|prefix| name.starts_with(prefix))
}

/// Hands one event to `logging.getLogger(<name>).log(...)`, asking `isEnabledFor` first.
///
/// The record carries the event's fields as `record.the_fields` and its Rust target as `record.the_target`. An
/// exception raised by the logger or a handler is reported through `sys.unraisablehook`.
fn forward(py: Python<'_>, level: Level, target: &str, text: &str, fields: &[(&'static str, String)]) {
  let result = (|| -> PyResult<()> {
    let get_logger = GET_LOGGER.get_or_try_init(py, || -> PyResult<_> {
      Ok(py.import("logging")?.getattr("getLogger")?.unbind())
    })?;

    let logger = get_logger.bind(py).call1((logger_name(target),))?;
    let level = level_number(level);

    // Asked first: a logger that would drop the record (Python's default level is WARNING) costs one call, not
    // the fields dictionary and the formatted message.
    if !logger.call_method1("isEnabledFor", (level,))?.is_truthy()? {
      return Ok(());
    }

    let fields_dict = PyDict::new(py);

    for (name, value) in fields {
      fields_dict.set_item(name, value)?;
    }

    let extra = PyDict::new(py);
    extra.set_item("the_fields", fields_dict)?;
    extra.set_item("the_target", target)?;

    let kwargs = PyDict::new(py);
    kwargs.set_item("extra", extra)?;
    logger.call_method("log", (level, text), Some(&kwargs))?;

    Ok(())
  })();

  if let Err(error) = result {
    // A failing handler must not take the Rust work down with it; Python reports it as unraisable.
    error.write_unraisable(py, None);
  }
}

/// Forwards every queued record, in the order it was queued, then one warning naming how many were dropped.
///
/// Called while attached, from a thread that may wait for the interpreter: a sync call's waiting thread, the
/// completer, a direct forward, and the exit hook.
pub(crate) fn drain(py: Python<'_>) {
  debug_assert!(
    !the::store::io::on_runtime(),
    "no async runtime thread attaches to the interpreter"
  );

  let (records, dropped) = process().logs.take();

  if records.is_empty() && dropped == 0 {
    return;
  }

  for record in &records {
    forward(py, record.level, &record.target, &record.text, &record.fields);
  }

  if dropped > 0 {
    let text = format!("{dropped} records were dropped");

    forward(py, Level::WARN, "the_py::logging", &text, &[]);
  }
}

/// Hands one event to Python: at once on a thread that may attach (after the queue, so order holds), else queued.
///
/// It never fails the Rust caller. During interpreter shutdown the event is dropped, and a full queue drops it and
/// counts it.
fn forward_to_python(record: &Record<'_>) {
  if !forwards_directly() {
    let queued = Queued {
      level: record.level,
      target: record.target.to_owned(),
      text: record.to_string(),
      fields: record.fields.clone(),
    };

    // A full queue counts the drop itself; the next drain says how many.
    let _ = process().logs.push(queued);

    return;
  }

  // During interpreter shutdown there is nobody left to tell.
  let _ = Python::try_attach(|py| {
    debug_assert!(
      !the::store::io::on_runtime(),
      "no async runtime thread attaches to the interpreter"
    );

    drain(py);
    forward(py, record.level, record.target, &record.to_string(), &record.fields);
  });
}

/// A level `init_logging` takes, by Python's name for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Closed)]
#[closed(rename_all = "UPPERCASE", kind = "level")]
pub(crate) enum LogLevel {
  /// Every span and event.
  Trace,
  /// Detail below a stage: one per batch or file part.
  Debug,
  /// One per file or stage.
  Info,
  /// Warnings and errors only.
  #[closed(alias = "WARN")]
  Warning,
  /// As `Warning`: the Rust side has no errors-only level.
  Error,
}

/// A level as `init_logging` takes it: a [`LogLevel`] by name, in any case, typed `LogLevel` in the stubs.
///
/// # Examples
///
/// Shown in use by `init_logging`, whose test `tests/runtime/test_native_logging.py` passes lower-case names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LevelName(LogLevel);

impl<'a, 'py> FromPyObject<'a, 'py> for LevelName {
  type Error = PyErr;

  const INPUT_TYPE: pyo3::inspect::PyStaticExpr = <LogLevel as crate::choice::PyChoice>::HINT;

  fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
    let name: pyo3::pybacked::PyBackedStr = obj.extract()?;

    // Case does not matter, so a name is raised before it is looked up.
    crate::choice::parse(&name.to_ascii_uppercase()).map(Self)
  }
}

impl LogLevel {
  /// How much the subscriber emits at this level.
  const fn verbosity(self) -> Verbosity {
    match self {
      Self::Trace => Verbosity::Trace,
      Self::Debug => Verbosity::Debug,
      Self::Info => Verbosity::Normal,
      Self::Warning | Self::Error => Verbosity::Quiet,
    }
  }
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
  level = LevelName(LogLevel::Info),
  *,
  color = None,
  forward = true,
))]
pub(crate) fn init_logging(level: LevelName, color: Option<bool>, forward: bool) -> PyResult<bool> {
  let verbosity = level.0.verbosity();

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
    Err(error) => Err(PyValueError::new_err(crate::error::with_causes(&error))),
  }
}
