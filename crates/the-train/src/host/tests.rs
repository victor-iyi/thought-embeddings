//! What a host sends the dashboard, and the device opened beside the host's reads.

use super::*;

#[test]
fn every_part_is_listed_once_under_its_slot_with_its_needs_and_only_given_defaults() {
  let listed = parts_by_slot();
  let slots = listed["slots"].as_array().cloned().unwrap_or_default();
  let mut seen = 0;

  assert_eq!(slots.len(), Slot::ALL.len());

  for slot in &slots {
    for part in slot["parts"].as_array().cloned().unwrap_or_default() {
      let info = PARTS
        .iter()
        .find(|info| slot["slot"] == info.slot.name() && info.kind == part["name"])
        .expect("every listed part is one of PARTS");

      assert_eq!(part["version"], info.version);
      assert_eq!(part["needs"], json!(info.requires));

      for (field, written) in info
        .fields
        .iter()
        .zip(part["fields"].as_array().cloned().unwrap_or_default())
      {
        assert_eq!(written["name"], field.name);
        assert_eq!(written.get("default").is_some(), !field.default.is_empty());
      }

      seen += 1;
    }
  }

  assert_eq!(seen, PARTS.len());
}

/// How long a test waits for the other side of the two threads before it calls them serial.
const PATIENCE: std::time::Duration = std::time::Duration::from_secs(30);

/// The device the crate's tests train on and the settings it is opened with, as `testing::test_compute` opens it:
/// one set of settings per process, and this binary's other tests open that one.
fn test_device() -> (DeviceSpec, Settings) {
  let workspace = the_store::find_workspace(std::path::Path::new(env!("CARGO_MANIFEST_DIR")))
    .expect("the-train sits inside a workspace");
  let named = the_store::env_var("THE_DEVICE").map_or(DeviceSpec::FLEX, |_| {
    DeviceSpec::from_env().expect("`THE_DEVICE` names a device")
  });

  (
    named,
    Settings::in_dir(workspace.join(the_store::RES_DIR).join("tmp").join("the-train-compute")),
  )
}

#[test]
fn the_device_opens_beside_the_reads_and_both_arrive() -> Result<(), Box<dyn std::error::Error>> {
  let (device, settings) = test_device();
  let expected = crate::testing::test_compute()?.identity().id.backend;
  let (opened, read) = std::sync::mpsc::channel();
  let (answered, answer) = std::sync::mpsc::channel();

  // The device side waits until the reads have started, and the reads wait for the device side: run one after the
  // other, either would wait out its patience.
  let (compute, thread) = beside(
    move || {
      opened.send(std::thread::current().name().map(str::to_owned)).ok();
      answer
        .recv_timeout(PATIENCE)
        .map_err(|_| ComputeError::Spec("the reads never ran beside the device".to_owned()))?;

      Compute::resolve(Some(device), &settings)
    },
    || -> Result<Option<String>, TrainError> {
      let thread = read
        .recv_timeout(PATIENCE)
        .map_err(|_| ComputeError::Spec("the device never opened beside the reads".to_owned()))?;
      answered.send(()).ok();

      Ok(thread)
    },
  )?;

  assert_eq!(
    thread.as_deref(),
    Some(DEVICE_THREAD),
    "the device opened on its own named thread"
  );
  assert_eq!(compute.identity().id.backend, expected);

  let (device, settings) = test_device();
  let (compute, spec) = resolve_beside(Some(device), &settings, || Ok::<_, TrainError>("the spec"))?;

  assert_eq!(spec, "the spec", "the reads' value arrives");
  assert_eq!(compute.identity().id.backend, expected, "and the device");

  Ok(())
}

#[test]
fn a_read_error_is_reported_before_a_device_error() {
  let both = beside(
    || Err(ComputeError::Spec("the device failed".to_owned())),
    || Err::<(), _>(TrainError::Cancelled),
  );
  let device_only = beside(
    || Err(ComputeError::Spec("the device failed".to_owned())),
    || Ok::<_, TrainError>(()),
  );

  assert!(
    matches!(both, Err(TrainError::Cancelled)),
    "the reads' error wins: {both:?}"
  );
  assert!(
    matches!(&device_only, Err(TrainError::Compute(_))),
    "the device's error when the reads succeed: {device_only:?}"
  );
}
