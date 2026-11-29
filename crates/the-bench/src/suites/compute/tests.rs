//! Tests of the compute suite as a whole: which benchmarks it runs, and what it says about what it skipped.

use super::*;
use crate::machine::{Accelerator, Machine};
use crate::options::Options;
use crate::run::Home;
use crate::suite::Suite;
use crate::testing::TestResult;

/// The benchmarks that run on every device, in the order they run.
const ALWAYS: [&str; 7] = [
  "matmul/f32",
  "upload/16mib",
  "upload/256mib",
  "gather/rows",
  "first-step/cold",
  "first-step/warm",
  "masks/host",
];

#[test]
fn a_quick_run_measures_every_benchmark_on_flex_and_says_what_a_device_lacks() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let run = crate::run_in(&Home::in_store(store), "compute", compute, &Options::quick())?;

  let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();
  let floats = &device::for_tests()?.identity().floats;

  // A precision the device does not compute in is a note, never a row.
  let mut expected: Vec<&str> = vec![ALWAYS[0]];
  let rest = &ALWAYS[1..];

  for (name, kind) in [
    ("matmul/f16", the::compute::FloatKind::F16),
    ("matmul/bf16", the::compute::FloatKind::Bf16),
  ] {
    if floats.contains(&kind) {
      expected.push(name);
    } else {
      assert!(
        run
          .notes
          .iter()
          .any(|note| note.starts_with(&format!("{name}: skipped"))),
        "{name}: {:?}",
        run.notes
      );
    }
  }

  expected.extend(rest);
  expected.push("masks/device");

  assert_eq!(names, expected);
  assert!(
    run.notes.iter().any(|note| note.starts_with("device: flex:0")),
    "{:?}",
    run.notes
  );

  Ok(())
}

#[test]
fn the_line_to_set_is_printed_only_after_both_mask_sources_were_timed() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let options = Options {
    filters: vec!["masks/".to_owned()],
    ..Options::quick()
  };

  let run = crate::run_in(&Home::in_store(store), "compute", compute, &options)?;
  let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();

  assert_eq!(names, ["masks/host", "masks/device"]);
  assert!(
    run
      .notes
      .iter()
      .any(|note| note == "[exec] masks = \"device\"" || note.starts_with("masks: the host build")),
    "{:?}",
    run.notes
  );

  let (_root, store) = crate::testing::store()?;
  let one = Options {
    filters: vec!["masks/host".to_owned()],
    ..Options::quick()
  };
  let run = crate::run_in(&Home::in_store(store), "compute", compute, &one)?;

  assert!(
    run.notes.iter().all(|note| !note.contains("masks")),
    "one source alone decides nothing: {:?}",
    run.notes
  );

  Ok(())
}

#[test]
fn a_quick_run_names_no_accelerator_and_a_gpu_the_suite_ran_on_names_the_machine() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let home = Home::in_store(store);
  let quick = crate::run_in(
    &home,
    "compute",
    compute,
    &Options {
      filters: vec!["gather/".to_owned()],
      ..Options::quick()
    },
  )?;

  // A quick run is on Flex whatever `THE_DEVICE` says, so its report names no accelerator.
  assert_eq!(quick.report.machine.accelerator, None);
  assert_eq!(device::accelerator(device::for_tests()?.identity()), None);

  let metal = the::compute::DeviceIdentity {
    id: the::compute::DeviceId::new(the::compute::Backend::Metal, 0),
    name: "Apple M5".to_owned(),
    memory_bytes: Some(24 << 30),
    unified_memory: true,
    driver: Some("msl".to_owned()),
    floats: Vec::new(),
    fingerprint: the::store::Hex::from_bytes([0; 32]),
  };
  let named = device::accelerator(&metal);

  assert_eq!(
    named,
    Some(Accelerator {
      backend: the::compute::Backend::Metal,
      name: "Apple M5".to_owned(),
      memory_bytes: 24 << 30,
      driver: Some("msl".to_owned()),
    })
  );

  // The report names the device the suite recorded, and that device is part of the machine's id.
  let on_gpu = |suite: &mut Suite| -> Result<(), crate::BenchError> {
    suite.ran_on(named.clone());

    Ok(())
  };
  let run = crate::run_in(&home, "gpu", on_gpu, &Options::quick())?;

  assert_eq!(run.report.machine.accelerator, named);
  assert_ne!(run.report.machine.id(), Machine::detect().id());

  Ok(())
}
