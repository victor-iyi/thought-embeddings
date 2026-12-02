//! Host and GPU readings for the trainer's system stream and the Devices page: [`system`] gives this platform's probe
//! (`sysinfo` for CPU and memory on every system, NVML for each NVIDIA GPU where its library loads, `macmon` for Apple
//! silicon), and [`fixture`] a fixed reading of CPU and memory for tests and CI. Every field is optional: what a
//! platform cannot give stays empty and is drawn as a gap. A sample's `t` is when it was assembled; a reading taken
//! in the background goes into it only while it is fresh, so no old reading is sent as this moment's.

#[cfg(target_os = "macos")]
mod macos;
pub mod nvml;

use std::time::Instant;

use the_runs::probe::{DeviceSample, Fixed, Probe, SystemSample};

// A few of `macmon`'s half-second windows, past the second its thread waits after a failed reading: older than this,
// the sensor has stopped answering and its last reading no longer says what the machine does now.
/// How old a background reading may be and still go into a sample, in milliseconds.
#[cfg(any(target_os = "macos", test))]
const FRESH_MS: u64 = 2_000;

/// A reading with the time it was taken.
#[cfg(any(target_os = "macos", test))]
#[derive(Clone, Debug)]
struct Stamped<T> {
  /// The reading.
  value: T,
  /// When it was taken, in milliseconds since the Unix epoch.
  read_unix_ms: u64,
}

#[cfg(any(target_os = "macos", test))]
impl<T> Stamped<T> {
  /// `value`, taken now.
  #[cfg(target_os = "macos")]
  fn now(value: T) -> Self {
    Self {
      value,
      read_unix_ms: the_store::now_unix_ms(),
    }
  }

  /// The reading when it was taken at most [`FRESH_MS`] before `now_unix_ms`; `None` when it is older.
  fn fresh(self, now_unix_ms: u64) -> Option<T> {
    (now_unix_ms.saturating_sub(self.read_unix_ms) <= FRESH_MS).then_some(self.value)
  }
}

/// The errors of the `probe` module. Probing never fails: a sensor that does not answer leaves its fields empty.
#[derive(Debug, thiserror::Error)]
pub enum ProbeError {}

/// `sysinfo`'s view of CPU and memory, with the time its CPU use was last refreshed.
struct Host {
  /// The system.
  system: sysinfo::System,
  /// When CPU use was last refreshed: a use is known only once [`sysinfo::MINIMUM_CPU_UPDATE_INTERVAL`] has passed
  /// since.
  cpu_refreshed: Instant,
}

impl Host {
  /// `system`, with its CPU use refreshed once so the next refresh after the interval reads a real use.
  fn new(mut system: sysinfo::System) -> Self {
    system.refresh_cpu_usage();

    Self {
      system,
      cpu_refreshed: Instant::now(),
    }
  }

  /// CPU use from 0 to 1, or `None` while too little time has passed since the last refresh to tell.
  fn cpu(&mut self) -> Option<f64> {
    let now = Instant::now();

    // Refreshing sooner would make the next reading wrong too, so the previous refresh is kept.
    if now.duration_since(self.cpu_refreshed) < sysinfo::MINIMUM_CPU_UPDATE_INTERVAL {
      return None;
    }

    self.system.refresh_cpu_usage();
    self.cpu_refreshed = now;

    Some(f64::from(self.system.global_cpu_usage()) / 100.0)
  }
}

/// This platform's probe.
struct System {
  /// CPU and memory; `None` where `sysinfo` cannot read the system.
  host: Option<Host>,
  /// NVIDIA GPUs, where the library loads.
  nvidia: Option<nvml::Nvidia>,
  /// Apple silicon, where `macmon` starts.
  #[cfg(target_os = "macos")]
  mac: Option<macos::Mac>,
}

/// The probe of this platform: CPU and memory always, NVIDIA GPUs where NVML loads, Apple silicon through `macmon`.
#[must_use]
pub fn system() -> Box<dyn Probe> {
  let host = match sysinfo::System::new() {
    Ok(host) => Some(Host::new(host)),
    Err(error) => {
      tracing::info!(%error, "sysinfo cannot read this system: no CPU or memory readings");
      None
    }
  };

  // macOS has no NVIDIA driver, and `nvml-wrapper` would look there for the Windows library: skip the load rather
  // than log a failure on every Mac. `cfg!` keeps the NVML path compiled and type-checked here all the same.
  let nvidia = if cfg!(target_os = "macos") { None } else { nvml::open() };

  Box::new(System {
    host,
    nvidia,
    #[cfg(target_os = "macos")]
    mac: macos::Mac::start(),
  })
}

/// A probe that gives the same CPU and memory reading every time, stamped with the time of the call: for tests and
/// CI.
#[must_use]
pub fn fixture() -> Box<dyn Probe> {
  Box::new(Fixed(SystemSample {
    cpu: Some(0.25),
    ram: Some([8 << 30, 16 << 30]),
    ..SystemSample::default()
  }))
}

impl Probe for System {
  fn sample(&mut self) -> SystemSample {
    let now = the_store::now_unix_ms();
    let mut sample = SystemSample {
      t: seconds(now),
      ..SystemSample::default()
    };

    if let Some(host) = &mut self.host {
      sample.cpu = host.cpu();
      host.system.refresh_memory();
      sample.ram = Some([host.system.used_memory(), host.system.total_memory()]);
    }

    if let Some(nvidia) = &self.nvidia {
      sample.dev.extend(nvidia.sample());
    }

    // A stale reading is dropped: CPU and memory then stay `sysinfo`'s, read now, and the GPU is left out.
    #[cfg(target_os = "macos")]
    if let Some(reading) = self
      .mac
      .as_ref()
      .and_then(macos::Mac::latest)
      .and_then(|reading| reading.fresh(now))
    {
      sample.cpu = Some(reading.cpu);
      sample.ram = Some(reading.ram);
      sample.pressure = reading.pressure;
      sample.dev.push(reading.gpu);
    }

    sample
  }
}

/// Milliseconds since the Unix epoch as seconds, with a fraction.
fn seconds(unix_ms: u64) -> f64 {
  std::time::Duration::from_millis(unix_ms).as_secs_f64()
}

// Half a millisecond is added before the cut: `t` in seconds holds a millisecond time only to within float rounding,
// which can fall just below it.
/// A sample's time `t`, to the nearest millisecond since the Unix epoch; 0 for a time before it.
#[must_use]
pub(crate) fn read_unix_ms(sample: &SystemSample) -> u64 {
  std::time::Duration::try_from_secs_f64(sample.t).map_or(0, |t| {
    u64::try_from((t + std::time::Duration::from_micros(500)).as_millis()).unwrap_or(u64::MAX)
  })
}

/// Whether `sample` holds a device read through NVML.
#[must_use]
pub fn has_nvidia(sample: &SystemSample) -> bool {
  sample
    .dev
    .iter()
    .any(|device: &DeviceSample| device.id.starts_with("cuda:"))
}

#[cfg(test)]
mod tests {
  use super::{FRESH_MS, Host, Stamped, read_unix_ms, seconds};
  use the_runs::probe::SystemSample;

  #[test]
  fn cpu_use_is_unknown_until_the_minimum_interval_has_passed_since_the_first_refresh() {
    let Ok(system) = sysinfo::System::new() else {
      return;
    };
    let mut host = Host::new(system);

    assert_eq!(
      host.cpu(),
      None,
      "one refresh says nothing yet: no 0% is sent as a reading"
    );

    std::thread::sleep(sysinfo::MINIMUM_CPU_UPDATE_INTERVAL);

    assert!(host.cpu().is_some_and(|cpu| (0.0..=1.0).contains(&cpu)));
    assert_eq!(
      host.cpu(),
      None,
      "a refresh right after another is not a reading either"
    );
  }

  #[test]
  fn a_background_reading_older_than_the_fresh_window_is_dropped_not_sent_as_now() {
    let now = 1_700_000_000_000;
    let stale = Stamped {
      value: 0.5,
      read_unix_ms: now - FRESH_MS - 1,
    };
    let fresh = Stamped {
      value: 0.5,
      read_unix_ms: now - FRESH_MS,
    };

    assert_eq!(stale.fresh(now), None);
    assert_eq!(fresh.fresh(now), Some(0.5));
  }

  #[test]
  fn a_sample_is_stamped_with_its_own_time_in_milliseconds() {
    let sample = SystemSample {
      t: seconds(1_700_000_000_123),
      ..SystemSample::default()
    };

    let before_the_epoch = SystemSample {
      t: -1.0,
      ..SystemSample::default()
    };

    assert_eq!(read_unix_ms(&sample), 1_700_000_000_123);
    assert_eq!(read_unix_ms(&before_the_epoch), 0);
  }
}
