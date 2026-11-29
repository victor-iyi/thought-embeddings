//! Tests of the machine record: its id, what changes it, and reports saved before a field existed.

use super::*;
use crate::testing::machine;

#[test]
fn the_id_is_stable_and_names_the_hardware_only() {
  let base = machine();

  // Pinned: a report saved today must still find its machine after any later change to this crate.
  assert_eq!(base.id(), "07dd0e902357ccf3");

  let rebuilt = Machine {
    rayon_threads: 4,
    profile: Profile::Debug,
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
    profile: Profile::Debug,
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

/// A device of the kind a GPU build reports.
fn device(backend: Backend, name: &str) -> Accelerator {
  Accelerator {
    backend,
    name: name.to_owned(),
    memory_bytes: 24 << 30,
    driver: Some("msl 3.2".to_owned()),
  }
}

#[test]
fn a_report_saved_before_devices_were_named_still_loads_and_compares() -> Result<(), serde_json::Error> {
  let mut saved = serde_json::to_value(machine())?;

  // What an old report holds: no `accelerator` key at all.
  assert!(
    saved
      .as_object_mut()
      .is_some_and(|fields| fields.remove("accelerator").is_some())
  );

  let loaded: Machine = serde_json::from_value(saved)?;

  assert_eq!(loaded.accelerator, None);
  assert_eq!(loaded.id(), machine().id(), "no device leaves the id as it always was");
  assert_eq!(machine().differs_from(&loaded), None);

  Ok(())
}

#[test]
fn two_devices_on_one_host_are_two_machines() {
  let cpu = machine();
  let metal = Machine {
    accelerator: Some(device(Backend::Metal, "Apple M5")),
    ..machine()
  };
  let other = Machine {
    accelerator: Some(device(Backend::Vulkan, "Apple M5")),
    ..machine()
  };
  let bigger = Machine {
    accelerator: Some(Accelerator {
      memory_bytes: 48 << 30,
      ..device(Backend::Metal, "Apple M5")
    }),
    ..machine()
  };

  let ids = [cpu.id(), metal.id(), other.id(), bigger.id()];
  let distinct: std::collections::HashSet<&String> = ids.iter().collect();

  assert_eq!(distinct.len(), ids.len(), "{ids:?}");

  let why = cpu.differs_from(&metal).unwrap_or_default();
  assert!(
    why.contains("another machine (Apple M5, 10 cores, metal Apple M5)"),
    "{why}"
  );
}

#[test]
fn a_driver_change_is_said_beside_a_comparison() {
  let before = Machine {
    accelerator: Some(device(Backend::Metal, "Apple M5")),
    ..machine()
  };
  let after = Machine {
    accelerator: Some(Accelerator {
      driver: Some("msl 3.3".to_owned()),
      ..device(Backend::Metal, "Apple M5")
    }),
    ..machine()
  };

  assert_eq!(after.changes_since(&before), ["device driver changed"]);
  assert_eq!(
    before.id(),
    after.id(),
    "a driver is a change in the build, not another machine"
  );
}

#[test]
fn this_machine_is_detected_without_failing() {
  let machine = Machine::detect();

  assert_eq!(machine.os, std::env::consts::OS);
  assert_eq!(machine.arch, std::env::consts::ARCH);
  assert!(machine.logical_cores >= 1 && machine.rayon_threads >= 1);

  assert_eq!(
    machine.profile,
    if cfg!(debug_assertions) {
      Profile::Debug
    } else {
      Profile::Release
    }
  );

  assert_eq!(machine.lock, the::store::LOCK_HASH);
  assert!(machine.rustc.starts_with("rustc "), "{}", machine.rustc);
  assert!(!machine.cpu.is_empty() && !machine.commit.is_empty());
}

#[test]
fn reading_together_equals_reading_in_series() {
  let together = Machine::read();

  // The hardware read again, one read after the other. The git state is left out: another writer in the workspace
  // can change it between two reads, and `assembled` maps it the same way whichever thread read it.
  let Hardware { cpu, cores, memory } = hardware();

  assert_eq!(together.cpu, cpu.unwrap_or_else(|| UNKNOWN.to_owned()));
  assert_eq!(
    together.logical_cores,
    cores.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, std::num::NonZero::get))
  );
  assert_eq!(together.memory_bytes, memory.unwrap_or(0));
}

#[test]
fn the_three_reads_map_to_the_record_as_given() {
  let hardware = || Hardware {
    cpu: Some("a cpu".to_owned()),
    cores: Some(12),
    memory: Some(1 << 34),
  };

  let read = Machine::assembled(
    hardware(),
    Some("0123abcd".to_owned()),
    Some(" M Cargo.toml\n".to_owned()),
  );

  assert_eq!(
    (read.cpu.as_str(), read.logical_cores, read.memory_bytes),
    ("a cpu", 12, 1 << 34)
  );
  assert_eq!((read.commit.as_str(), read.dirty), ("0123abcd", true));

  let clean = Machine::assembled(hardware(), Some(String::new()), Some(String::new()));

  assert_eq!((clean.commit.as_str(), clean.dirty), (UNKNOWN, false));

  let unread = Machine::assembled(Hardware::default(), None, None);

  assert_eq!((unread.cpu.as_str(), unread.memory_bytes), (UNKNOWN, 0));
  assert_eq!((unread.commit.as_str(), unread.dirty), (UNKNOWN, false));
  assert!(unread.logical_cores >= 1);
}
