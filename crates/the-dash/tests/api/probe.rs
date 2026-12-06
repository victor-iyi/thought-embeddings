//! The NVML probe fails softly without its library, and a system sample is sourced to its segment or to the live
//! folder as the reader read it.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use the_runs::event::Why;
use the_runs::probe::SystemSample;
use the_runs::testing::{Attempt, Synthetic};
use the_store::Store;

use crate::support::{Checked, get, options, serve};

/// Counts events of the NVML probe's log target.
struct LogCounter(Arc<AtomicUsize>);

impl tracing::Subscriber for LogCounter {
  fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
    metadata.target() == the_dash::probe::nvml::TARGET
  }

  fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
    tracing::span::Id::from_u64(1)
  }

  fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

  fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

  fn event(&self, event: &tracing::Event<'_>) {
    if event.metadata().target() == the_dash::probe::nvml::TARGET {
      self.0.fetch_add(1, Ordering::SeqCst);
    }
  }

  fn enter(&self, _: &tracing::span::Id) {}

  fn exit(&self, _: &tracing::span::Id) {}
}

#[test]
fn the_nvml_probe_fails_softly_without_the_library() {
  if let Ok(nvml) = nvml_wrapper::Nvml::init() {
    println!(
      "skipped: NVIDIA's library loads on this machine ({:?} devices), so the failed load cannot run here",
      nvml.device_count()
    );
    return;
  }

  let lines = Arc::new(AtomicUsize::new(0));
  let opened = tracing::subscriber::with_default(LogCounter(Arc::clone(&lines)), the_dash::probe::nvml::open);

  assert!(opened.is_none(), "no NVML without the library");
  assert_eq!(lines.load(Ordering::SeqCst), 1, "one log line");

  let sample = the_dash::probe::system().sample();
  assert!(
    !the_dash::probe::has_nvidia(&sample),
    "no GPU block from NVML: {:?}",
    sample.dev
  );
  assert!(sample.ram.is_some(), "the host's memory still reads");
}

#[test]
fn a_system_sample_is_sourced_to_its_segment_or_to_the_live_folder() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut attempt = Attempt::start(
    &store,
    &Synthetic {
      seed: 963,
      ..Synthetic::default()
    },
  )?;
  let sample = |t: f64| SystemSample {
    t,
    cpu: Some(t / 10.0),
    ram: None,
    pressure: None,
    dev: Vec::new(),
    feed: None,
  };

  for t in 1..=3 {
    attempt.sample(&sample(f64::from(t)))?;
  }

  attempt.seal(Why::Cadence)?;

  for t in 4..=5 {
    attempt.sample(&sample(f64::from(t)))?;
  }

  let (dashboard, address) = serve(&store, &options())?;
  let reply = get(&address, &format!("/api/runs/{}/system?px=100", attempt.run().to_hex()))?.json()?;
  let points = reply["series"]["cpu"].as_array().ok_or("a cpu series")?;
  let live: Vec<f64> = points
    .iter()
    .filter(|point| point["source"]["journal"].is_string())
    .filter_map(|point| point["x"].as_f64())
    .collect();
  let sealed = points
    .iter()
    .filter(|point| point["source"]["artifact"].is_string())
    .count();

  assert_eq!(live, [4.0, 5.0], "the samples after the seal, from the live folder");
  assert_eq!(sealed, 3, "the others from a published segment");

  dashboard.stop()?;

  Ok(())
}
