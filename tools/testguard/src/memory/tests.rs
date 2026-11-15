//! Tests of the memory readers, on text and on a fake control-group mount.

use super::*;

/// A `/proc/meminfo` as a Linux machine prints it.
const MEMINFO: &str = "MemTotal:       16384000 kB\nMemFree:         1234567 kB\nMemAvailable:    9000000 kB\n";

#[test]
fn meminfo_total_is_read_in_bytes() {
  assert_eq!(parse_meminfo(MEMINFO), Some(16_384_000 * 1024));
}

#[test]
fn meminfo_without_a_total_gives_nothing() {
  assert_eq!(parse_meminfo("MemFree: 12 kB\n"), None);
  assert_eq!(parse_meminfo("MemTotal: lots kB\n"), None);
  assert_eq!(parse_meminfo(""), None);
}

#[test]
fn sysctl_output_is_a_number_of_bytes() {
  assert_eq!(parse_sysctl("25769803776\n"), Some(25_769_803_776));
  assert_eq!(parse_sysctl("hw.memsize: 5"), None);
}

#[test]
fn the_machine_reports_some_memory() {
  assert!(usable_memory() >= 64 << 20);
}

/// Writes `text` to `folder/file`, creating the folder.
fn write(folder: &Path, file: &str, text: &str) -> std::io::Result<()> {
  std::fs::create_dir_all(folder)?;

  std::fs::write(folder.join(file), text)
}

#[test]
fn a_version_two_limit_binds_from_any_folder_on_the_way_down() -> std::io::Result<()> {
  let mount = tempfile::tempdir()?;

  write(mount.path(), "memory.max", "max\n")?;
  write(&mount.path().join("job"), "memory.max", "8589934592\n")?;
  write(&mount.path().join("job/step"), "memory.max", "4294967296\n")?;

  assert_eq!(cgroup_limit("0::/job/step\n", mount.path()), Some(4_294_967_296));
  assert_eq!(cgroup_limit("0::/job\n", mount.path()), Some(8_589_934_592));

  Ok(())
}

#[test]
fn a_version_one_limit_is_read_from_the_memory_controller() -> std::io::Result<()> {
  let mount = tempfile::tempdir()?;

  write(
    &mount.path().join("memory/box"),
    "memory.limit_in_bytes",
    "2147483648\n",
  )?;

  let membership = "12:cpu,cpuacct:/box\n4:memory:/box\n";

  assert_eq!(cgroup_limit(membership, mount.path()), Some(2_147_483_648));

  Ok(())
}

#[test]
fn no_limit_anywhere_is_none_and_dot_dot_is_not_followed() -> std::io::Result<()> {
  let mount = tempfile::tempdir()?;

  write(mount.path(), "memory.max", "max\n")?;

  assert_eq!(cgroup_limit("0::/\n", mount.path()), None);
  assert_eq!(cgroup_limit("0::/../../etc\n", mount.path()), None);
  assert_eq!(cgroup_limit("garbage\n", mount.path()), None);

  Ok(())
}
