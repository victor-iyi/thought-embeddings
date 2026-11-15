//! Tests of the budget file and the verdict rule.

use super::*;

/// A budget of `rss_mib` MiB and `wall_secs` seconds.
fn budget(rss_mib: u64, wall_secs: u64) -> Budget {
  Budget {
    rss_mib,
    wall_secs,
    threads: None,
  }
}

#[test]
fn a_binary_at_its_budget_is_within() {
  assert_eq!(judge(100 * MIB, 10.0, budget(100, 10), true), Verdict::Within);
}

#[test]
fn memory_between_the_budget_and_the_allowance_still_passes() {
  // 1.25 x 100 + 64 = 189 MiB.
  assert_eq!(judge(189 * MIB, 1.0, budget(100, 10), true), Verdict::Within);
  assert_eq!(rss_limit_bytes(100), 189 * MIB);
}

#[test]
fn memory_past_the_allowance_fails() {
  assert_eq!(judge(189 * MIB + 1, 1.0, budget(100, 10), true), Verdict::OverMemory);
}

#[test]
fn time_over_budget_only_warns() {
  assert_eq!(judge(10 * MIB, 10.5, budget(100, 10), true), Verdict::Slow);
}

#[test]
fn memory_is_judged_before_time() {
  assert_eq!(judge(900 * MIB, 99.0, budget(100, 10), true), Verdict::OverMemory);
}

#[test]
fn an_unknown_binary_gets_the_default() {
  let budgets = Budgets::parse("[default]\nrss_mib = 7\nwall_secs = 3\n").unwrap_or_default();

  assert_eq!(budgets.get("any:thing"), budget(7, 3));
}

#[test]
fn a_known_binary_gets_its_entry_and_thread_count() {
  let text = "[binary.\"the-store:npy\"]\nrss_mib = 256\nwall_secs = 30\nthreads = 2\n";
  let budgets = Budgets::parse(text).unwrap_or_default();

  assert_eq!(budgets.get("the-store:npy").threads, Some(2));
  assert_eq!(budgets.get("the-store:npy").rss_mib, 256);
  assert_eq!(budgets.get("the-store:blob"), Budget::default());
}

#[test]
fn recording_scales_a_measurement_by_one_and_a_half_rounded_up() {
  let mut budgets = Budgets::default();

  // 100 MiB -> 150; 8 s -> 12.
  budgets.record("a:b", 100 * MIB, 8.0, Os::Other);

  assert_eq!(budgets.get("a:b"), budget(150, 12));

  // 100 MiB and a byte rounds up to 101 MiB first, then 1.5 x -> 152.
  budgets.record("a:c", 100 * MIB + 1, 0.0, Os::Other);

  assert_eq!(
    budgets.get("a:c"),
    budget(152, MIN_WALL_SECS),
    "a short run still gets the floor"
  );
}

#[test]
fn recording_keeps_an_explicit_thread_count() {
  let mut budgets = Budgets::parse("[binary.\"a:b\"]\nrss_mib = 1\nwall_secs = 1\nthreads = 3\n").unwrap_or_default();

  budgets.record("a:b", 10 * MIB, 1.0, Os::Other);

  assert_eq!(budgets.get("a:b").threads, Some(3));
}

#[test]
fn a_rendered_file_reads_back_the_same() {
  let mut budgets = Budgets::default();

  budgets.record("z:last", 5 * MIB, 1.0, Os::Linux);
  budgets.record("a:first", 9 * MIB, 2.0, Os::MacOs);

  let text = budgets.render().unwrap_or_default();

  assert!(text.starts_with('#'), "the file opens with its header");
  assert!(text.contains("[linux.binary.\"z:last\"]") && text.contains("[macos.binary.\"a:first\"]"));
  assert_eq!(Budgets::parse(&text), Ok(budgets));
}

#[test]
fn a_missing_file_is_the_defaults_and_a_bad_one_is_an_error() -> Result<(), GuardError> {
  let dir = tempfile::tempdir().map_err(io_at("a temporary folder"))?;

  assert_eq!(Budgets::load(&dir.path().join("none.toml"))?, Budgets::default());

  let bad = dir.path().join("bad.toml");

  std::fs::write(&bad, "[default]\nrss_mib = \"many\"\n").map_err(io_at(bad.display()))?;

  assert!(matches!(Budgets::load(&bad), Err(GuardError::Budgets { .. })));

  Ok(())
}

#[test]
fn a_budget_without_a_section_for_this_system_is_judged_loosely() {
  // 100 MiB: the strict limit is 189 MiB, the loose one 2 x 100 + 128 = 328 MiB.
  assert_eq!(judge(250 * MIB, 1.0, budget(100, 10), false), Verdict::Grew);
  assert_eq!(judge(250 * MIB, 1.0, budget(100, 10), true), Verdict::OverMemory);
  assert_eq!(judge(328 * MIB, 1.0, budget(100, 10), false), Verdict::Grew);
  assert_eq!(judge(328 * MIB + 1, 1.0, budget(100, 10), false), Verdict::OverMemory);
  assert_eq!(fail_limit_bytes(100, false), 328 * MIB);
}

#[test]
fn only_an_entry_in_the_systems_own_section_is_calibrated() {
  let text = "[binary.\"a:b\"]\nrss_mib = 10\nwall_secs = 1\n\
              [linux.binary.\"a:b\"]\nrss_mib = 20\nwall_secs = 1\n\
              [macos.binary.\"a:c\"]\nrss_mib = 30\nwall_secs = 1\n";
  let budgets = Budgets::parse(text).unwrap_or_default();

  assert_eq!(budgets.resolve("a:b", Os::Linux).budget.rss_mib, 20);
  assert!(budgets.resolve("a:b", Os::Linux).calibrated);
  assert_eq!(budgets.resolve("a:b", Os::MacOs).budget.rss_mib, 10, "the shared entry");
  assert!(!budgets.resolve("a:b", Os::MacOs).calibrated);
  assert_eq!(
    budgets.resolve("a:c", Os::Linux).budget.rss_mib,
    30,
    "another system's entry beats the default"
  );
  assert!(!budgets.resolve("a:c", Os::Linux).calibrated);
  assert!(!budgets.resolve("none:lib", Os::Linux).calibrated);
}

#[test]
fn a_binary_with_no_entry_anywhere_is_missing() {
  let text = "[binary.\"a:b\"]\nrss_mib = 1\nwall_secs = 1\n[macos.binary.\"a:c\"]\nrss_mib = 1\nwall_secs = 1\n";
  let budgets = Budgets::parse(text).unwrap_or_default();

  assert_eq!(budgets.missing(["a:b", "a:c", "a:d", "e:lib"]), ["a:d", "e:lib"]);
}

#[test]
fn recording_writes_to_the_systems_own_section_and_leaves_the_shared_entry() {
  let mut budgets = Budgets::parse("[binary.\"a:b\"]\nrss_mib = 1\nwall_secs = 1\nthreads = 3\n").unwrap_or_default();

  budgets.record("a:b", 10 * MIB, 1.0, Os::Linux);

  assert_eq!(budgets.binary["a:b"].rss_mib, 1);
  assert_eq!(budgets.linux.binary["a:b"].rss_mib, 15);
  assert_eq!(
    budgets.linux.binary["a:b"].threads,
    Some(3),
    "the thread count carries over"
  );
}
