//! How much memory the machine, or the container the run lives in, really allows.

use std::path::Path;
use std::process::Command;

/// Memory assumed when the platform gives no answer: small on purpose, so the scheduler errs towards running less at once.
pub const FALLBACK_BYTES: u64 = 4 << 30;

/// The memory the run may use, in bytes: the machine's total, or the smallest control-group limit when that is lower.
///
/// Falls back to [`FALLBACK_BYTES`] where the platform has no way to ask.
#[must_use]
pub fn usable_memory() -> u64 {
  read_total().unwrap_or(FALLBACK_BYTES)
}

/// Reads the platform's answer: `/proc/meminfo` and the control groups on Linux, `sysctl hw.memsize` on macOS.
fn read_total() -> Option<u64> {
  #[cfg(target_os = "linux")]
  {
    let machine = parse_meminfo(&std::fs::read_to_string("/proc/meminfo").ok()?)?;

    let limit = std::fs::read_to_string("/proc/self/cgroup")
      .ok()
      .and_then(|membership| cgroup_limit(&membership, Path::new("/sys/fs/cgroup")));

    Some(limit.map_or(machine, |limit| machine.min(limit)))
  }

  #[cfg(target_os = "macos")]
  {
    let output = Command::new("/usr/sbin/sysctl")
      .args(["-n", "hw.memsize"])
      .output()
      .ok()?;

    parse_sysctl(&String::from_utf8(output.stdout).ok()?)
  }

  #[cfg(not(any(target_os = "linux", target_os = "macos")))]
  {
    None
  }
}

/// The `MemTotal` of a `/proc/meminfo` text, in bytes.
#[must_use]
pub fn parse_meminfo(text: &str) -> Option<u64> {
  let line = text.lines().find(|line| line.starts_with("MemTotal:"))?;
  let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;

  kib.checked_mul(1024)
}

/// The number `sysctl -n hw.memsize` printed, in bytes.
#[must_use]
pub fn parse_sysctl(text: &str) -> Option<u64> {
  text.trim().parse().ok()
}

// `/proc/meminfo` reports the host even inside a container or a batch job, whose control group may allow far less. A
// group's limit also binds every group inside it, so each folder from the process's own group up to the mount is
// asked. Version 2 keeps one tree (`0::<path>`, a limit in `memory.max`, the text `max` for none); version 1 keeps a
// tree per controller (`<id>:memory:<path>` under `memory/`, a limit in `memory.limit_in_bytes`, a huge number for
// none). A limit file that is missing or says `max` sets no limit.
/// The smallest memory limit, in bytes, of the control groups named in `membership` (a `/proc/<pid>/cgroup` text)
/// under the file system mounted at `mount`; `None` if none sets one.
#[must_use]
pub fn cgroup_limit(membership: &str, mount: &Path) -> Option<u64> {
  let mut smallest: Option<u64> = None;

  for line in membership.lines() {
    let mut fields = line.splitn(3, ':');

    let (Some(hierarchy), Some(controllers), Some(group)) = (fields.next(), fields.next(), fields.next()) else {
      continue;
    };

    let (tree, file) = if hierarchy == "0" && controllers.is_empty() {
      (mount.to_path_buf(), "memory.max")
    } else if controllers.split(',').any(|controller| controller == "memory") {
      (mount.join("memory"), "memory.limit_in_bytes")
    } else {
      continue;
    };

    // Only plain folder names are followed: a group path seen from another namespace may hold `..`.
    let below = Path::new(group).components().filter_map(|part| match part {
      std::path::Component::Normal(name) => Some(name),
      _ => None,
    });

    let mut folder = tree;

    for name in [None].into_iter().chain(below.map(Some)) {
      if let Some(name) = name {
        folder.push(name);
      }

      let limit = std::fs::read_to_string(folder.join(file))
        .ok()
        .and_then(|text| text.trim().parse::<u64>().ok());

      if let Some(limit) = limit {
        smallest = Some(smallest.map_or(limit, |smallest| smallest.min(limit)));
      }
    }
  }

  smallest
}

#[cfg(test)]
mod tests;
