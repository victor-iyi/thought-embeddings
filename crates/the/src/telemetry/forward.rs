//! Handing events to a host's own logger: the [`Record`] of one event and the [`ForwardLayer`] that passes each on.

use std::fmt::{self, Write as _};

use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::layer::{Context, Layer};

/// One event as a [`ForwardLayer`] hands it on.
///
/// Its [`Display`](fmt::Display) form is the message followed by each other field as ` name=value`, the line a host's
/// own logger prints.
///
/// # Examples
///
/// ```
/// use the::telemetry::Record;
///
/// let record = Record {
///   level: tracing::Level::INFO,
///   target: "the_ingest::engine",
///   message: "unit done".to_owned(),
///   fields: vec![("bytes", "4096".to_owned()), ("unit", "\"S01.tsv\"".to_owned())],
///   file: None,
///   line: None,
/// };
///
/// assert_eq!(record.to_string(), r#"unit done bytes=4096 unit="S01.tsv""#);
/// ```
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
/// The callback runs on the thread that emitted the event, inside the emitting call. Keep it cheap, and do not emit
/// `tracing` events from it.
///
/// [`init_with_forward`](super::init_with_forward) installs one for a whole process; [`ForwardLayer::new`] shows one
/// on its own.
#[derive(Debug, Clone)]
pub struct ForwardLayer<F> {
  /// Called with each event that passes `level`.
  callback: F,
  /// The most verbose level handed on.
  level: Level,
}

impl<F> ForwardLayer<F>
where
  F: Fn(&Record<'_>) + Send + Sync + 'static,
{
  /// Forward INFO, WARN and ERROR events to `callback`.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::sync::{Arc, Mutex};
  ///
  /// use the::telemetry::{ForwardLayer, Record};
  /// use tracing_subscriber::layer::SubscriberExt as _;
  ///
  /// let seen = Arc::new(Mutex::new(Vec::new()));
  /// let sink = Arc::clone(&seen);
  /// let layer = ForwardLayer::new(move |record: &Record<'_>| sink.lock().unwrap().push(record.to_string()));
  /// tracing::subscriber::with_default(tracing_subscriber::registry().with(layer), || {
  ///   tracing::info!(files = 3, "parsed");
  ///   tracing::debug!("below INFO: not forwarded");
  /// });
  ///
  /// assert_eq!(*seen.lock().unwrap(), ["parsed files=3"]);
  /// ```
  pub fn new(callback: F) -> Self {
    Self {
      callback,
      level: Level::INFO,
    }
  }

  /// Forward events at `level` and above instead.
  ///
  /// `level` is the most verbose level handed on: [`Level::DEBUG`] forwards DEBUG, INFO, WARN and ERROR.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::sync::{Arc, Mutex};
  ///
  /// use the::telemetry::{ForwardLayer, Record};
  /// use tracing::Level;
  /// use tracing_subscriber::layer::SubscriberExt as _;
  ///
  /// let seen = Arc::new(Mutex::new(Vec::new()));
  /// let sink = Arc::clone(&seen);
  /// let layer = ForwardLayer::new(move |record: &Record<'_>| sink.lock().unwrap().push(record.level))
  ///   .with_level(Level::WARN);
  ///
  /// tracing::subscriber::with_default(tracing_subscriber::registry().with(layer), || {
  ///   tracing::error!("forwarded");
  ///   tracing::warn!("forwarded");
  ///   tracing::info!("more verbose than WARN: not forwarded");
  /// });
  ///
  /// assert_eq!(*seen.lock().unwrap(), [Level::ERROR, Level::WARN]);
  /// ```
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

/// Gathers an event's fields as text: the `message` field apart, every other field as `(name, value)`.
#[derive(Default)]
struct FieldCollector {
  /// The `message` field, empty when the event has none.
  message: String,
  /// Every other field, in the order the event recorded them.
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
