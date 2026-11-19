//! Device telemetry as a trait: the trainer samples a [`Probe`] once a second and writes what it gives to the
//! system stream, so no sensor crate is reached from here.

use serde::{Deserialize, Serialize};

/// Reads the machine once. Called at 1 Hz on its own thread in the trainer; a bounded queue feeds the system file.
pub trait Probe: Send {
  /// One reading; a field the platform cannot give stays empty.
  fn sample(&mut self) -> SystemSample;
}

/// One reading of the host and its devices; every field is optional and drawn as a gap when missing.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SystemSample {
  /// Unix seconds.
  pub t: f64,
  /// CPU use, 0 to 1.
  pub cpu: Option<f64>,
  /// Memory used and total, in bytes.
  pub ram: Option<[u64; 2]>,
  /// Memory pressure as the platform grades it.
  pub pressure: Option<u8>,
  /// One reading per device.
  pub dev: Vec<DeviceSample>,
  /// The feed's queue.
  pub feed: Option<Feed>,
}

/// One device's reading.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DeviceSample {
  /// The device's id (`metal:0`).
  pub id: String,
  /// Its use, 0 to 1.
  pub util: Option<f64>,
  /// Its memory used and total, in bytes.
  pub mem: [Option<u64>; 2],
  /// The memory this process holds on it.
  pub proc_mem: Option<u64>,
  /// Its power draw, watts.
  pub power_w: Option<f64>,
  /// Its temperature, degrees Celsius.
  pub temp_c: Option<f64>,
}

/// The feed's queue depth.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Feed {
  /// Batches waiting.
  pub queued: u32,
}

/// A probe that gives the same reading every time, stamped with the time of the call: for tests and CI.
#[derive(Clone, Debug, Default)]
pub struct Fixed(pub SystemSample);

impl Probe for Fixed {
  fn sample(&mut self) -> SystemSample {
    SystemSample {
      t: crate::live::now_unix_s(),
      ..self.0.clone()
    }
  }
}
