//! Unit tests of what the module exports: logger names, the verbosity filters, colour, the default options and
//! the forwarding layer.

use std::sync::{Arc, Mutex, PoisonError};

use tracing::Level;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::{Layer as _, SubscriberExt as _};

use super::{Color, ForwardLayer, Options, Record, Verbosity, logger_name};

#[test]
fn workspace_targets_map_under_the_package_logger() {
  assert_eq!(
    logger_name("the_ingest::pipeline"),
    "thought_embeddings.ingest.pipeline"
  );

  assert_eq!(logger_name("the_store"), "thought_embeddings.store");
  assert_eq!(logger_name("the::telemetry"), "thought_embeddings.telemetry");
  assert_eq!(logger_name("the::bench"), "thought_embeddings.bench");
  assert_eq!(logger_name("the"), "thought_embeddings");
  assert_eq!(logger_name("tempfile::dir"), "tempfile.dir");
}

#[test]
fn dependency_targets_keep_their_own_names() {
  assert_eq!(logger_name("hyper::client"), "hyper.client");
  assert_eq!(logger_name("rayon"), "rayon");
}

/// The `(level, message, fields)` of every event a [`ForwardLayer`] handed on.
type Seen = Vec<(Level, String, Vec<(&'static str, String)>)>;

/// Every event `emit` sends that a default [`ForwardLayer`] forwards.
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
    target: "the_ingest",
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

/// The `(target, level)` of every event `emit` sends that `directives` lets through.
fn passing(directives: &str, emit: impl FnOnce()) -> Vec<(String, Level)> {
  let seen = Arc::new(Mutex::new(Vec::new()));
  let sink = Arc::clone(&seen);

  let layer = ForwardLayer::new(move |record: &Record<'_>| {
    sink
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .push((record.target.to_owned(), record.level));
  })
  .with_level(Level::TRACE);

  let filter = EnvFilter::builder().parse(directives).unwrap_or_default();
  tracing::subscriber::with_default(tracing_subscriber::registry().with(layer.with_filter(filter)), emit);

  seen.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

#[test]
fn debug_verbosity_shows_workspace_debug_but_not_lookalike_dependencies() {
  let seen = passing(Verbosity::Debug.directives(), || {
    tracing::debug!(target: "the_ingest::engine", "library");
    tracing::debug!(target: "the::bench", "binary module");
    tracing::debug!(target: "the::telemetry", "facade");
    tracing::debug!(target: "the", "binary root");
    tracing::debug!(target: "thiserror", "a dependency that starts with the");
    tracing::info!(target: "thiserror", "its information");
    tracing::trace!(target: "the_store", "too fine");
  });

  let targets: Vec<&str> = seen.iter().map(|(target, _)| target.as_str()).collect();

  assert_eq!(
    targets,
    ["the_ingest::engine", "the::bench", "the::telemetry", "thiserror"],
    "the bare `the` root and `thiserror` get the dependency level (info), not the workspace's"
  );
}

#[test]
fn quiet_verbosity_passes_warnings_from_everywhere_and_nothing_quieter() {
  let seen = passing(Verbosity::Quiet.directives(), || {
    tracing::info!(target: "the_ingest", "hidden");
    tracing::warn!(target: "the", "root warning");
    tracing::error!(target: "hyper", "dependency error");
  });

  assert_eq!(
    seen,
    [("the".to_owned(), Level::WARN), ("hyper".to_owned(), Level::ERROR)]
  );
}

#[test]
fn the_files_never_record_less_than_debug_from_the_workspace() {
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
fn a_forward_layer_with_a_lower_level_forwards_debug_but_not_trace() {
  let seen = Arc::new(Mutex::new(Vec::new()));
  let sink = Arc::clone(&seen);

  let layer = ForwardLayer::new(move |record: &Record<'_>| {
    sink
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .push(record.message.clone());
  })
  .with_level(Level::DEBUG);

  tracing::subscriber::with_default(tracing_subscriber::registry().with(layer), || {
    tracing::trace!("too fine");
    tracing::debug!("debug");
    tracing::error!("error");
  });

  assert_eq!(*seen.lock().unwrap_or_else(PoisonError::into_inner), ["debug", "error"]);
}

#[test]
fn a_forwarded_record_names_its_target_file_and_line() {
  let seen = Arc::new(Mutex::new(None));
  let sink = Arc::clone(&seen);

  let layer = ForwardLayer::new(move |record: &Record<'_>| {
    *sink.lock().unwrap_or_else(PoisonError::into_inner) =
      Some((record.target.to_owned(), record.file.map(str::to_owned), record.line));
  });

  let mut line = 0;

  tracing::subscriber::with_default(tracing_subscriber::registry().with(layer), || {
    // Taken beside the event, so a blank line added above never moves the expectation.
    line = line!() + 1;
    tracing::info!(target: "the_test::forward", "located");
  });

  let (target, file, at) = seen
    .lock()
    .unwrap_or_else(PoisonError::into_inner)
    .clone()
    .unwrap_or_default();

  assert_eq!(target, "the_test::forward");
  assert_eq!(file.as_deref(), Some(file!()));
  assert_eq!(at, Some(line));
}

#[test]
fn an_event_without_a_message_forwards_an_empty_one() {
  let seen = forwarded(|| tracing::info!(files = 3));

  assert_eq!(
    seen,
    vec![(Level::INFO, String::new(), vec![("files", "3".to_owned())])]
  );
}

#[test]
fn default_options_draw_a_console_with_bars_and_write_no_files() {
  let options = Options::default();

  assert_eq!((options.verbosity, options.color), (Verbosity::Normal, Color::Auto));
  assert!(options.console && options.progress);
  assert!(options.json_log.is_none() && options.chrome.is_none());
}
