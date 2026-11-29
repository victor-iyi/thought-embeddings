//! The machine and the build a report was measured on.
//!
//! A timing means nothing without them, so every report carries a [`Machine`]. Two reports are compared only when
//! they come from the same hardware ([`Machine::id`]) and the same build profile; what else changed between them (the
//! commit, the dependencies, the compiler) is said beside the comparison ([`Machine::changes_since`]).
//!
//! ```
//! let machine = the_bench::Machine::detect();
//!
//! assert_eq!(machine.os, std::env::consts::OS);
//! assert!(machine.logical_cores >= 1);
//! assert_eq!(machine.id().len(), 16);
//! assert_eq!(machine.id(), the_bench::Machine::detect().id(), "the same machine gives the same id");
//! ```

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use the::compute::Backend;
use the_store::Closed;

/// What a field holds when the machine cannot say: no such command, no such file, or not a git repository.
pub const UNKNOWN: &str = "unknown";

/// Domain-separation context for [`Machine::id`]; changing it changes every id, so no old report would compare.
const ID_CONTEXT: &str = "thought-embeddings 2026-11 bench machine id v2";

/// One gibibyte: the unit memory is rounded to before it names a machine.
const GIB: u64 = 1 << 30;

/// The GPU or other device a report was measured on, when it was not the host's CPU.
///
/// A report that names none was measured on the CPU backend, so every report saved before this field existed still
/// loads and compares.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Accelerator {
  /// The backend that drove it: `metal`, `cuda`, `rocm` or `vulkan`.
  pub backend: Backend,
  /// The device's own name.
  pub name: String,
  /// The device's memory in bytes, or 0 when its backend does not say.
  pub memory_bytes: u64,
  /// The driver or compilation target the backend reports, when it does.
  pub driver: Option<String>,
}

/// The build profile a report was measured under: whether the binary has debug assertions.
///
/// # Examples
///
/// ```
/// use the_bench::machine::Profile;
///
/// assert_eq!(Profile::Release.to_string(), "release");
/// assert_eq!(serde_json::to_string(&Profile::Debug)?, r#""debug""#);
/// assert_eq!("debug".parse::<Profile>(), Ok(Profile::Debug));
/// assert_eq!(Profile::of_this_build() == Profile::Debug, cfg!(debug_assertions));
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "lowercase")]
pub enum Profile {
  /// An optimised build without debug assertions.
  Release,
  /// A build with debug assertions.
  Debug,
}

impl Profile {
  /// The profile of the binary running this code.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_bench::machine::Profile;
  ///
  /// let expected = if cfg!(debug_assertions) { Profile::Debug } else { Profile::Release };
  /// assert_eq!(Profile::of_this_build(), expected);
  /// ```
  #[must_use]
  pub const fn of_this_build() -> Self {
    if cfg!(debug_assertions) {
      Self::Debug
    } else {
      Self::Release
    }
  }
}

/// Where and how a report was measured: the hardware, the build and the code.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Machine {
  /// The operating system, as [`std::env::consts::OS`] names it (`macos`, `linux`, ...).
  pub os: String,
  /// The CPU architecture, as [`std::env::consts::ARCH`] names it (`aarch64`, `x86_64`, ...).
  pub arch: String,
  /// The CPU's model name, or [`UNKNOWN`].
  pub cpu: String,
  /// The machine's logical cores, whatever this process may use of them (1 when that cannot be read).
  pub logical_cores: usize,
  /// The threads in rayon's global pool, which `RAYON_NUM_THREADS` can lower.
  pub rayon_threads: usize,
  /// Installed memory in bytes, or 0 when it cannot be read.
  pub memory_bytes: u64,
  /// `release` or `debug`: whether this build has debug assertions.
  pub profile: Profile,
  /// What `rustc --version` printed when this crate was built, or [`UNKNOWN`].
  pub rustc: String,
  /// This crate's version.
  pub version: String,
  /// The BLAKE3 hash of the `Cargo.lock` this binary was built from.
  pub lock: String,
  /// The workspace's git commit, or [`UNKNOWN`] without git or outside a repository.
  pub commit: String,
  /// Whether the workspace held uncommitted changes.
  pub dirty: bool,
  /// The device the suite ran on, when it is not the CPU backend: part of what names the machine. Detection leaves it
  /// `None`; a run sets it from the device its suite resolved, so a quick run (always on Flex) and a suite that opens
  /// no device name none.
  #[serde(default)]
  pub accelerator: Option<Accelerator>,
}

impl Machine {
  // Read once per process: the answer costs three child processes (the hardware query and two git commands, one of
  // them a status of the whole workspace), and a run of several suites asks once per suite.
  /// This machine, this build and the workspace's git state, as first read in this process. Nothing here fails:
  /// what cannot be read is [`UNKNOWN`] or 0.
  ///
  /// The first call reads them; later calls return the same answer, so every report of one run names one commit
  /// and one `dirty` flag, also if the workspace changes while the run goes on.
  #[must_use]
  pub fn detect() -> Self {
    /// What the first call read.
    static DETECTED: OnceLock<Machine> = OnceLock::new();

    DETECTED.get_or_init(Self::read).clone()
  }

  /// Reads this machine, this build and the workspace's git state.
  fn read() -> Self {
    let workspace = workspace();

    // The three children are independent processes or file reads: they run side by side, so the read takes as long
    // as the slowest. A child that panics gives what a child that failed gives.
    let (hardware, commit, status) = std::thread::scope(|scope| {
      let hardware = scope.spawn(hardware);
      let commit = scope.spawn(|| workspace.as_deref().and_then(|root| git(root, &["rev-parse", "HEAD"])));
      let status = scope.spawn(|| {
        workspace
          .as_deref()
          .and_then(|root| git(root, &["status", "--porcelain"]))
      });

      (
        hardware.join().unwrap_or_default(),
        commit.join().ok().flatten(),
        status.join().ok().flatten(),
      )
    });

    Self::assembled(hardware, commit, status)
  }

  /// The record of what the three reads gave: the hardware, `git rev-parse HEAD` and `git status --porcelain`.
  fn assembled(hardware: Hardware, commit: Option<String>, status: Option<String>) -> Self {
    let Hardware { cpu, cores, memory } = hardware;
    let commit = commit.filter(|commit| !commit.is_empty());
    let dirty = status.is_some_and(|changes| !changes.is_empty());

    Self {
      os: std::env::consts::OS.to_owned(),
      arch: std::env::consts::ARCH.to_owned(),
      cpu: cpu.unwrap_or_else(|| UNKNOWN.to_owned()),
      // The affinity mask and a container's quota can change between runs on one machine; the core count cannot.
      logical_cores: cores.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, std::num::NonZero::get)),
      rayon_threads: rayon::current_num_threads(),
      memory_bytes: memory.unwrap_or(0),
      profile: Profile::of_this_build(),
      rustc: env!("THE_BENCH_RUSTC").to_owned(),
      version: env!("CARGO_PKG_VERSION").to_owned(),
      lock: the::store::LOCK_HASH.to_owned(),
      commit: commit.unwrap_or_else(|| UNKNOWN.to_owned()),
      dirty,
      accelerator: None,
    }
  }

  // Never the host name: it is personal, and it changes without the hardware changing.
  /// A short stable name for the hardware: 16 hex characters hashed from the operating system, the architecture,
  /// the CPU, the core count and the memory in whole GiB, and, when there is one, the accelerator's backend, name
  /// and memory. The build and the code are not part of it.
  #[must_use]
  pub fn id(&self) -> String {
    let mut hasher = blake3::Hasher::new_derive_key(ID_CONTEXT);

    // Length-prefixed, so no two machines share an encoding.
    for text in [&self.os, &self.arch, &self.cpu] {
      hasher.update(&(text.len() as u64).to_le_bytes());
      hasher.update(text.as_bytes());
    }

    hasher.update(&(self.logical_cores as u64).to_le_bytes());
    // To the nearest GiB: the total a kernel reports moves by a few MiB with its version and what it reserves at boot.
    hasher.update(&self.memory_bytes.saturating_add(GIB / 2).div_euclid(GIB).to_le_bytes());

    // Only a device other than the CPU adds to the id, so the id of a CPU report is what it always was. Its driver
    // does not: a driver update is a change in the build, said beside the comparison.
    if let Some(device) = &self.accelerator {
      hasher.update(b"accelerator");

      for text in [device.backend.name(), device.name.as_str()] {
        hasher.update(&(text.len() as u64).to_le_bytes());
        hasher.update(text.as_bytes());
      }

      hasher.update(
        &device
          .memory_bytes
          .saturating_add(GIB / 2)
          .div_euclid(GIB)
          .to_le_bytes(),
      );
    }

    hasher.finalize().to_hex()[..16].to_owned()
  }

  /// Why a report measured on `other` cannot be compared with one measured here: other hardware, or another build
  /// profile. `None` when the two compare.
  #[must_use]
  pub fn differs_from(&self, other: &Self) -> Option<String> {
    if self.id() != other.id() {
      let device = other
        .accelerator
        .as_ref()
        .map_or_else(String::new, |device| format!(", {} {}", device.backend, device.name));

      return Some(format!(
        "it was measured on another machine ({}, {} cores{device})",
        other.cpu, other.logical_cores
      ));
    }

    if self.profile != other.profile {
      return Some(format!(
        "it was a {} build and this is a {} build",
        other.profile, self.profile
      ));
    }

    None
  }

  /// What changed in the build and the code since `previous` was measured, in words, for the line under a
  /// comparison. Empty when nothing did.
  #[must_use]
  pub fn changes_since(&self, previous: &Self) -> Vec<String> {
    let mut changes = Vec::new();

    if self.commit != previous.commit {
      changes.push(format!("commit {} -> {}", short(&previous.commit), short(&self.commit)));
    }

    if self.dirty || previous.dirty {
      changes.push("uncommitted changes".to_owned());
    }

    if self.lock != previous.lock {
      changes.push("dependencies changed".to_owned());
    }

    if self.rustc != previous.rustc {
      changes.push(format!("{} -> {}", previous.rustc, self.rustc));
    }

    if self.accelerator.as_ref().and_then(|device| device.driver.as_ref())
      != previous.accelerator.as_ref().and_then(|device| device.driver.as_ref())
    {
      changes.push("device driver changed".to_owned());
    }

    if self.rayon_threads != previous.rayon_threads {
      changes.push(format!(
        "rayon threads {} -> {}",
        previous.rayon_threads, self.rayon_threads
      ));
    }

    changes
  }
}

/// The first seven characters of a commit hash, as git abbreviates it.
fn short(commit: &str) -> &str {
  commit.get(..7).unwrap_or(commit)
}

/// The workspace root, when this process runs inside one.
fn workspace() -> Option<PathBuf> {
  let res = the::store::workspace_res().ok().flatten()?;

  res.parent().map(Path::to_path_buf)
}

// `--no-optional-locks` keeps `git status` from refreshing the index, so asking never writes to the repository.
/// What a read-only git command prints for the repository at `root`, trimmed; `None` when git is missing or fails.
fn git(root: &Path, args: &[&str]) -> Option<String> {
  let output = Command::new("git")
    .arg("--no-optional-locks")
    .arg("-C")
    .arg(root)
    .args(args)
    .output()
    .ok()?;

  output
    .status
    .success()
    .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// What the system says of its hardware; `None` for each thing it does not tell.
#[derive(Debug, Default, PartialEq, Eq)]
struct Hardware {
  /// The CPU's model name.
  cpu: Option<String>,
  /// The logical cores of the whole machine.
  cores: Option<usize>,
  /// The installed memory, in bytes.
  memory: Option<u64>,
}

/// This machine's CPU, core count and memory, as far as its system tells them.
fn hardware() -> Hardware {
  match std::env::consts::OS {
    "macos" => Command::new("sysctl")
      .args(["-n", "machdep.cpu.brand_string", "hw.memsize", "hw.logicalcpu"])
      .output()
      .ok()
      .filter(|output| output.status.success())
      .map_or_default(|output| sysctl(&String::from_utf8_lossy(&output.stdout))),
    "linux" => {
      let cpuinfo_text = std::fs::read_to_string("/proc/cpuinfo").ok();

      Hardware {
        cpu: cpuinfo_text.as_deref().and_then(cpuinfo),
        cores: cpuinfo_text.as_deref().and_then(processors),
        memory: std::fs::read_to_string("/proc/meminfo")
          .ok()
          .and_then(|text| meminfo(&text)),
      }
    }
    _ => Hardware::default(),
  }
}

/// Reads the output of `sysctl -n machdep.cpu.brand_string hw.memsize hw.logicalcpu`: the CPU, the bytes and the
/// cores, one to a line.
fn sysctl(text: &str) -> Hardware {
  let mut lines = text.lines().map(str::trim);
  let cpu = lines.next().filter(|line| !line.is_empty()).map(str::to_owned);
  let memory = lines.next().and_then(|line| line.parse().ok());
  let cores = lines
    .next()
    .and_then(|line| line.parse().ok())
    .filter(|&cores| cores > 0);

  Hardware { cpu, cores, memory }
}

/// The first `model name` of `/proc/cpuinfo`.
fn cpuinfo(text: &str) -> Option<String> {
  text.lines().find_map(|line| {
    let (name, value) = line.split_once(':')?;

    (name.trim() == "model name" && !value.trim().is_empty()).then(|| value.trim().to_owned())
  })
}

/// How many `processor` entries `/proc/cpuinfo` lists: every logical core, whatever this process may use.
fn processors(text: &str) -> Option<usize> {
  let count = text
    .lines()
    .filter(|line| line.split_once(':').is_some_and(|(name, _)| name.trim() == "processor"))
    .count();

  (count > 0).then_some(count)
}

/// `MemTotal` of `/proc/meminfo`, which is in kibibytes, as bytes.
fn meminfo(text: &str) -> Option<u64> {
  let line = text.lines().find_map(|line| line.strip_prefix("MemTotal:"))?;
  let kib: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;

  kib.checked_mul(1024)
}

#[cfg(test)]
mod tests;
