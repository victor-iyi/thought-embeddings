//! NVIDIA GPUs through NVML, compiled on every target: the library is loaded when [`Nvml::init`] runs, and where it
//! is missing (most CI runners) the load fails, leaving one log line and no GPU block, never an error. macOS never
//! loads it: the probe skips the call there.

use nvml_wrapper::Nvml;
use nvml_wrapper::enum_wrappers::device::TemperatureSensor;
use nvml_wrapper::enums::device::UsedGpuMemory;
use the_runs::probe::DeviceSample;

/// The log target of this module: a failed load is one line under it.
pub const TARGET: &str = "the_dash::probe::nvml";

/// NVML, loaded.
pub struct Nvidia {
  /// The library's handle.
  nvml: Nvml,
}

impl std::fmt::Debug for Nvidia {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Nvidia").finish_non_exhaustive()
  }
}

/// Loads NVML; `None`, with one log line, when the library is missing or does not start.
#[must_use]
pub fn open() -> Option<Nvidia> {
  match Nvml::init() {
    Ok(nvml) => Some(Nvidia { nvml }),
    Err(error) => {
      tracing::info!(target: TARGET, %error, "no NVIDIA library: no GPU readings from NVML");
      None
    }
  }
}

impl Nvidia {
  /// One reading per GPU, `cuda:<index>`; a reading NVML refuses stays empty.
  #[must_use]
  pub fn sample(&self) -> Vec<DeviceSample> {
    let count = self.nvml.device_count().unwrap_or(0);
    let pid = std::process::id();

    // One device after another: a machine has a handful, and each call is a driver query.
    (0..count)
      .filter_map(|index| {
        let device = self.nvml.device_by_index(index).ok()?;
        let memory = device.memory_info().ok();
        let proc_mem = device.running_compute_processes().ok().and_then(|processes| {
          processes
            .iter()
            .find(|process| process.pid == pid)
            .and_then(|process| match process.used_gpu_memory {
              UsedGpuMemory::Used(bytes) => Some(bytes),
              UsedGpuMemory::Unavailable => None,
            })
        });

        Some(DeviceSample {
          id: format!("cuda:{index}"),
          util: device
            .utilization_rates()
            .ok()
            .map(|rates| f64::from(rates.gpu) / 100.0),
          mem: [
            memory.as_ref().map(|memory| memory.used),
            memory.map(|memory| memory.total),
          ],
          proc_mem,
          power_w: device
            .power_usage()
            .ok()
            .map(|milliwatts| f64::from(milliwatts) / 1000.0),
          temp_c: device.temperature(TemperatureSensor::Gpu).ok().map(f64::from),
        })
      })
      .collect()
  }
}
