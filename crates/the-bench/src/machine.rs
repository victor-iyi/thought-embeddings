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

/// What a field holds when the machine cannot say: no such command, no such file, or not a git repository.
pub const UNKNOWN: &str = "unknown";

/// Domain-separation context for [`Machine::id`]; changing it changes every id, so no old report would compare.
const ID_CONTEXT: &str = "thought-embeddings 2026-11 bench machine id v2";

/// One gibibyte: the unit memory is rounded to before it names a machine.
const GIB: u64 = 1 << 30;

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
  pub profile: String,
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
    let Hardware { cpu, cores, memory } = hardware();
    let workspace = workspace();

    let commit = workspace
      .as_deref()
      .and_then(|root| git(root, &["rev-parse", "HEAD"]))
      .filter(|commit| !commit.is_empty());

    let dirty = workspace
      .as_deref()
      .and_then(|root| git(root, &["status", "--porcelain"]))
      .is_some_and(|changes| !changes.is_empty());

    Self {
      os: std::env::consts::OS.to_owned(),
      arch: std::env::consts::ARCH.to_owned(),
      cpu: cpu.unwrap_or_else(|| UNKNOWN.to_owned()),
      // The affinity mask and a container's quota can change between runs on one machine; the core count cannot.
      logical_cores: cores.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, std::num::NonZero::get)),
      rayon_threads: rayon::current_num_threads(),
      memory_bytes: memory.unwrap_or(0),
      profile: if cfg!(debug_assertions) { "debug" } else { "release" }.to_owned(),
      rustc: env!("THE_BENCH_RUSTC").to_owned(),
      version: env!("CARGO_PKG_VERSION").to_owned(),
      lock: the::store::LOCK_HASH.to_owned(),
      commit: commit.unwrap_or_else(|| UNKNOWN.to_owned()),
      dirty,
    }
  }

  // Never the host name: it is personal, and it changes without the hardware changing.
  /// A short stable name for the hardware: 16 hex characters hashed from the operating system, the architecture,
  /// the CPU, the core count and the memory in whole GiB. The build and the code are not part of it.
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

    hasher.finalize().to_hex()[..16].to_owned()
  }

  /// Why a report measured on `other` cannot be compared with one measured here: other hardware, or another build
  /// profile. `None` when the two compare.
  #[must_use]
  pub fn differs_from(&self, other: &Self) -> Option<String> {
    if self.id() != other.id() {
      return Some(format!(
        "it was measured on another machine ({}, {} cores)",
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
      .map(|output| sysctl(&String::from_utf8_lossy(&output.stdout)))
      .unwrap_or_default(),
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
mod tests {
  use super::*;
  use crate::testing::machine;

  #[test]
  fn the_id_is_stable_and_names_the_hardware_only() {
    let base = machine();

    // Pinned: a report saved today must still find its machine after any later change to this crate.
    assert_eq!(base.id(), "07dd0e902357ccf3");

    let rebuilt = Machine {
      rayon_threads: 4,
      profile: "debug".to_owned(),
      rustc: "rustc 2.0.0".to_owned(),
      version: "9.9.9".to_owned(),
      lock: "b".repeat(64),
      commit: "fedcba9876543210".to_owned(),
      dirty: true,
      ..machine()
    };

    assert_eq!(rebuilt.id(), base.id(), "the build and the code are not the hardware");
  }

  #[test]
  fn each_hardware_field_changes_the_id() {
    let base = machine().id();

    let others = [
      Machine {
        os: "linux".to_owned(),
        ..machine()
      },
      Machine {
        arch: "x86_64".to_owned(),
        ..machine()
      },
      Machine {
        cpu: "Apple M4".to_owned(),
        ..machine()
      },
      Machine {
        logical_cores: 12,
        ..machine()
      },
      Machine {
        memory_bytes: 32 << 30,
        ..machine()
      },
    ];

    for other in others {
      assert_ne!(other.id(), base, "{other:?}");
    }

    // The fields are length-prefixed: moving a character between two of them is another machine.
    let shifted = Machine {
      os: "maco".to_owned(),
      arch: "saarch64".to_owned(),
      ..machine()
    };

    assert_ne!(shifted.id(), base);
  }

  #[test]
  fn reports_compare_only_on_the_same_hardware_and_profile() {
    let here = machine();

    let newer_code = Machine {
      commit: "ffffffffffff".to_owned(),
      lock: "c".repeat(64),
      ..machine()
    };

    assert_eq!(here.differs_from(&newer_code), None, "new code is the normal case");

    let elsewhere = Machine {
      cpu: "Xeon".to_owned(),
      logical_cores: 64,
      ..machine()
    };

    let why = here.differs_from(&elsewhere).unwrap_or_default();
    assert!(why.contains("another machine (Xeon, 64 cores)"), "{why}");

    let debug = Machine {
      profile: "debug".to_owned(),
      ..machine()
    };

    let why = here.differs_from(&debug).unwrap_or_default();
    assert!(why.contains("a debug build and this is a release build"), "{why}");
  }

  #[test]
  fn what_changed_since_the_previous_report_is_said_in_words() {
    let previous = machine();
    assert_eq!(machine().changes_since(&previous), Vec::<String>::new());

    let now = Machine {
      commit: "fedcba9876543210".to_owned(),
      dirty: true,
      lock: "b".repeat(64),
      rustc: "rustc 2.0.0".to_owned(),
      rayon_threads: 4,
      ..machine()
    };

    assert_eq!(
      now.changes_since(&previous),
      [
        "commit 0123456 -> fedcba9",
        "uncommitted changes",
        "dependencies changed",
        "rustc 1.99.1 -> rustc 2.0.0",
        "rayon threads 10 -> 4",
      ]
    );

    let unknown = Machine {
      commit: UNKNOWN.to_owned(),
      ..machine()
    };

    assert_eq!(unknown.changes_since(&previous), ["commit 0123456 -> unknown"]);
  }

  #[test]
  fn memory_names_the_machine_to_the_nearest_gibibyte() {
    let base = machine();

    // What a kernel update or a boot reservation does to the reported total: a few MiB either way.
    for memory_bytes in [base.memory_bytes - (40 << 20), base.memory_bytes + (300 << 20)] {
      let shifted = Machine {
        memory_bytes,
        ..machine()
      };

      assert_eq!(shifted.id(), base.id(), "{memory_bytes}");
    }

    let more = Machine {
      memory_bytes: base.memory_bytes + (1 << 30),
      ..machine()
    };

    assert_ne!(more.id(), base.id());
  }

  #[test]
  fn sysctl_output_gives_the_cpu_and_the_memory() {
    assert_eq!(
      sysctl("Apple M5\n25769803776\n10\n"),
      Hardware {
        cpu: Some("Apple M5".to_owned()),
        cores: Some(10),
        memory: Some(25_769_803_776),
      }
    );

    assert_eq!(
      sysctl("Apple M5\n"),
      Hardware {
        cpu: Some("Apple M5".to_owned()),
        ..Hardware::default()
      }
    );

    assert_eq!(sysctl(""), Hardware::default());
    assert_eq!(sysctl("\nnot a number\n0\n"), Hardware::default());
  }

  #[test]
  fn proc_files_give_the_first_model_name_and_the_total_memory_in_bytes() {
    let cpu =
      "processor\t: 0\nvendor_id\t: GenuineIntel\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.20GHz\nmodel name\t: other\n";

    assert_eq!(cpuinfo(cpu), Some("Intel(R) Xeon(R) CPU @ 2.20GHz".to_owned()));
    assert_eq!(processors(cpu), Some(1));
    assert_eq!(
      processors("processor\t: 0\nprocessor\t: 1\nprocessors : x\nmodel name\t: y\n"),
      Some(2)
    );
    assert_eq!(processors("model name\t: y\n"), None);

    assert_eq!(
      cpuinfo("processor\t: 0\nBogoMIPS\t: 50.00\n"),
      None,
      "some ARM kernels print no model name"
    );

    let memory = "MemTotal:       16384256 kB\nMemFree:         1024000 kB\n";
    assert_eq!(meminfo(memory), Some(16_384_256 * 1024));
    assert_eq!(meminfo("MemFree: 1 kB\n"), None);
    assert_eq!(meminfo("MemTotal: lots kB\n"), None);
  }

  #[test]
  fn this_machine_is_detected_without_failing() {
    let machine = Machine::detect();

    assert_eq!(machine.os, std::env::consts::OS);
    assert_eq!(machine.arch, std::env::consts::ARCH);
    assert!(machine.logical_cores >= 1 && machine.rayon_threads >= 1);

    assert_eq!(
      machine.profile,
      if cfg!(debug_assertions) { "debug" } else { "release" }
    );

    assert_eq!(machine.lock, the::store::LOCK_HASH);
    assert!(machine.rustc.starts_with("rustc "), "{}", machine.rustc);
    assert!(!machine.cpu.is_empty() && !machine.commit.is_empty());
  }
}
