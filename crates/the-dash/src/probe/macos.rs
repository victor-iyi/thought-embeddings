//! Apple silicon's GPU use, power and temperature, CPU and memory pressure, through `macmon`, with no root. Its
//! sampler must stay on the thread that made it, so one thread owns it and hands each reading over, stamped with the
//! time it was taken.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use the_runs::probe::DeviceSample;

use super::Stamped;

/// How long one `macmon` reading spans, in milliseconds.
const WINDOW_MS: u32 = 500;

/// How long the thread waits after a failed reading.
const BACKOFF: Duration = Duration::from_secs(1);

/// The latest reading, as this crate keeps it.
#[derive(Clone, Debug, Default)]
pub(super) struct Reading {
  /// CPU use, 0 to 1.
  pub(super) cpu: f64,
  /// Memory used and total.
  pub(super) ram: [u64; 2],
  /// Memory pressure as the platform grades it.
  pub(super) pressure: Option<u8>,
  /// The GPU's reading.
  pub(super) gpu: DeviceSample,
}

/// The thread that owns the sampler, and its latest reading.
#[derive(Debug)]
pub(super) struct Mac {
  /// The latest reading, with the time it was taken.
  latest: Arc<Mutex<Option<Stamped<Reading>>>>,
  /// Set when the probe goes.
  stop: Arc<AtomicBool>,
}

impl Mac {
  /// Starts the sampler's thread; `None`, with one log line, when the sampler cannot start.
  pub(super) fn start() -> Option<Self> {
    let latest = Arc::new(Mutex::new(None));
    let stop = Arc::new(AtomicBool::new(false));
    let (ready, started) = std::sync::mpsc::sync_channel::<bool>(1);

    let spawned = {
      let latest = Arc::clone(&latest);
      let stop = Arc::clone(&stop);

      std::thread::Builder::new()
        .name("the-dash-macmon".to_owned())
        .spawn(move || sample(&latest, &stop, &ready))
    };

    if spawned.is_err() || !started.recv().unwrap_or(false) {
      return None;
    }

    Some(Self { latest, stop })
  }

  /// The latest reading and when it was taken, if one was taken.
  pub(super) fn latest(&self) -> Option<Stamped<Reading>> {
    crate::locked(&self.latest).clone()
  }
}

impl Drop for Mac {
  fn drop(&mut self) {
    self.stop.store(true, Ordering::SeqCst);
  }
}

/// The sampler's thread: says whether the sampler started, then reads until told to stop.
fn sample(latest: &Mutex<Option<Stamped<Reading>>>, stop: &AtomicBool, ready: &std::sync::mpsc::SyncSender<bool>) {
  let mut sampler = match macmon::Sampler::new() {
    Ok(sampler) => sampler,
    Err(error) => {
      tracing::info!(%error, "macmon cannot read this machine: no Apple GPU readings");
      let _ = ready.send(false);
      return;
    }
  };
  let _ = ready.send(true);

  while !stop.load(Ordering::SeqCst) {
    match sampler.get_metrics(WINDOW_MS) {
      Ok(metrics) => {
        let reading = Reading {
          cpu: f64::from(metrics.cpu_active_ratio),
          ram: [metrics.memory.ram_usage, metrics.memory.ram_total],
          pressure: metrics.memory.pressure_level,
          gpu: DeviceSample {
            id: "metal:0".to_owned(),
            util: Some(f64::from(metrics.gpu_active_ratio)),
            mem: [None, None],
            proc_mem: None,
            power_w: Some(f64::from(metrics.gpu_power)),
            temp_c: metrics.temp.gpu_temp_avg.map(f64::from),
          },
        };

        *crate::locked(latest) = Some(Stamped::now(reading));
      }
      Err(error) => {
        tracing::debug!(%error, "a macmon reading failed");
        std::thread::sleep(BACKOFF);
      }
    }
  }
}
