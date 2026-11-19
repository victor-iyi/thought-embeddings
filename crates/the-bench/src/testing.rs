//! Helpers shared by this crate's unit tests.

use the::store::Store;

use crate::alloc::Heap;
use crate::machine::Machine;
use crate::measure::{Stats, Throughput};
use crate::options::Options;
use crate::report::{FORMAT, Report};
use crate::suite::Measurement;

/// What a test returns.
pub(crate) type TestResult = Result<(), Box<dyn std::error::Error>>;

/// A temporary folder under the workspace's `res/tmp`, removed when dropped.
pub(crate) fn scratch() -> Result<tempfile::TempDir, Box<dyn std::error::Error>> {
  let res = the::store::workspace_res()?.ok_or("the tests run inside the workspace")?;
  let parent = res.join("tmp");
  std::fs::create_dir_all(&parent)?;

  Ok(tempfile::tempdir_in(parent)?)
}

/// An empty store in a temporary folder; keep the folder as long as the store is used.
pub(crate) fn store() -> Result<(tempfile::TempDir, Store), Box<dyn std::error::Error>> {
  let root = scratch()?;
  let store = Store::open(root.path())?;

  Ok((root, store))
}

/// A fixed machine, so a test does not depend on the one running it.
pub(crate) fn machine() -> Machine {
  Machine {
    os: "macos".to_owned(),
    arch: "aarch64".to_owned(),
    cpu: "Apple M5".to_owned(),
    logical_cores: 10,
    rayon_threads: 10,
    memory_bytes: 24 << 30,
    profile: "release".to_owned(),
    rustc: "rustc 1.99.1".to_owned(),
    version: "0.1.0".to_owned(),
    lock: "a".repeat(64),
    commit: "0123456789abcdef".to_owned(),
    dirty: false,
    accelerator: None,
  }
}

/// A measurement called `name` whose samples had this median and this median absolute deviation.
pub(crate) fn measurement(name: &str, median_ns: f64, mad_ns: f64) -> Measurement {
  Measurement {
    name: name.to_owned(),
    time: Stats {
      samples: 20,
      min_ns: median_ns - mad_ns,
      median_ns,
      mean_ns: median_ns,
      mad_ns,
    },
    iterations: 4,
    throughput: Some(Throughput::Bytes(1 << 20)),
    heap: Some(Heap {
      peak_bytes: 4096,
      allocations: 3,
      allocated_bytes: 8192,
    }),
    heap_range: Some(Heap::default()),
    process: None,
  }
}

/// A full-run report of `suite` on [`machine`], measured at `measured_unix_ms`.
pub(crate) fn report(suite: &str, measured_unix_ms: u64, measurements: Vec<Measurement>) -> Report {
  Report {
    format: FORMAT,
    machine: machine(),
    measured_unix_ms,
    suite: suite.to_owned(),
    options: Options::full(),
    measurements,
    previous: None,
  }
}
