//! An `[exec]` device keeps its spelling, every closed choice is listed once, auto masks resolve per backend, and
//! `slots = "auto"` never fills more memory than the device has free and gives one count per device report.

use the_compute::{Backend, DeviceId, DeviceSpec};

use super::{DeviceName, Exec, FeedMode, Keep, MAX_AUTO_SLOTS, MaskSource, SLOT_MEMORY_PERCENT, SlotReport, Slots};

#[test]
fn a_device_keeps_the_spelling_a_card_holds_and_names_its_spec() -> Result<(), Box<dyn std::error::Error>> {
  let exec = Exec::default();

  assert_eq!(serde_json::to_value(&exec)?["device"], "auto");
  assert_eq!(exec.requested_device()?, None);

  let metal: DeviceName = serde_json::from_str(r#""metal""#)?;

  assert_eq!(serde_json::to_string(&metal)?, r#""metal""#, "written as it was read");
  assert_eq!(metal.spec()?, DeviceSpec::Named(DeviceId::new(Backend::Metal, 0)));
  assert!(
    "cpu".parse::<DeviceName>().is_err(),
    "a name no build has is refused when parsed"
  );

  Ok(())
}

#[test]
fn a_card_naming_a_device_no_build_has_still_reads_back_byte_for_byte() -> Result<(), Box<dyn std::error::Error>> {
  let card = r#"{"device":"cpu"}"#;
  let exec: Exec = serde_json::from_str(card)?;

  assert_eq!(exec.device.as_str(), "cpu");
  assert!(
    exec.requested_device().is_err(),
    "the name fails only when it is resolved"
  );

  let written = serde_json::to_value(&exec)?;

  assert_eq!(written["device"], "cpu", "written as it was read");

  Ok(())
}

#[test]
fn every_feed_mode_and_keep_is_listed_once_by_the_name_a_recipe_writes() -> Result<(), serde_json::Error> {
  assert_eq!(FeedMode::NAMES, ["auto", "resident", "stream"]);
  assert_eq!(Keep::NAMES, ["best", "last", "all"]);

  for mode in FeedMode::ALL {
    assert_eq!(serde_json::to_value(mode)?, mode.name());
    assert_eq!(FeedMode::ALL.iter().filter(|other| **other == mode).count(), 1);
  }

  for keep in Keep::ALL {
    assert_eq!(serde_json::to_value(keep)?, keep.name());
    assert_eq!(Keep::ALL.iter().filter(|other| **other == keep).count(), 1);
  }

  Ok(())
}

#[test]
fn masks_default_to_auto_and_host_and_device_stay_choices() -> Result<(), Box<dyn std::error::Error>> {
  let exec = Exec::default();

  assert_eq!(exec.masks, MaskSource::Auto);
  assert_eq!(serde_json::to_value(&exec)?["masks"], "auto");
  assert_eq!(MaskSource::NAMES, ["auto", "host", "device"]);

  for source in [MaskSource::Host, MaskSource::Device] {
    let written = format!(r#"{{"masks":"{}"}}"#, source.name());
    let read: Exec = serde_json::from_str(&written)?;

    assert_eq!(read.masks, source, "a recipe that writes {} keeps it", source.name());
  }

  Ok(())
}

#[test]
fn auto_masks_resolve_to_the_device_on_every_gpu_and_to_the_host_on_flex() {
  for backend in Backend::ALL {
    let wanted = if backend == Backend::Flex {
      MaskSource::Host
    } else {
      MaskSource::Device
    };

    assert_eq!(MaskSource::Auto.on(backend), wanted, "{backend:?}");
    assert_eq!(
      MaskSource::Host.on(backend),
      MaskSource::Host,
      "{backend:?}: host is kept"
    );
    assert_eq!(
      MaskSource::Device.on(backend),
      MaskSource::Device,
      "{backend:?}: device is kept"
    );
    assert_ne!(
      MaskSource::Auto.on(backend),
      MaskSource::Auto,
      "{backend:?}: auto always resolves"
    );
  }
}

#[test]
fn slots_read_a_count_or_auto_and_write_them_back_as_read() -> Result<(), Box<dyn std::error::Error>> {
  assert_eq!(Exec::default().slots, Slots::Auto);

  for (written, slots) in [
    (r#"{"slots":"auto"}"#, Slots::Auto),
    (r#"{"slots":1}"#, Slots::Fixed(1)),
  ] {
    let exec: Exec = serde_json::from_str(written)?;

    assert_eq!(exec.slots, slots, "{written}");
    assert_eq!(
      serde_json::to_string(&exec.slots)?,
      written[9..written.len() - 1],
      "{written}"
    );
  }

  let toml: Exec = toml::from_str("slots = 4")?;

  assert_eq!(toml.slots, Slots::Fixed(4), "a recipe's integer reads as a count");
  assert!(
    serde_json::from_str::<Slots>(r#""many""#).is_err(),
    "only auto is a name"
  );
  assert!(
    serde_json::from_str::<Slots>("-1").is_err(),
    "a count is never negative"
  );

  Ok(())
}

/// Device memories from none to past the bound, what the allocator already holds, and peaks from none to the device.
fn reports() -> Vec<SlotReport> {
  const GIB: u64 = 1 << 30;

  let memories = [
    None,
    Some(0),
    Some(GIB),
    Some(8 * GIB),
    Some(24 * GIB),
    Some(80 * GIB),
    Some(u64::MAX),
  ];
  let reserved = [0, GIB / 2, 3 * GIB];
  let peaks = [
    None,
    Some(0),
    Some(1),
    Some(GIB / 3),
    Some(GIB),
    Some(5 * GIB),
    Some(100 * GIB),
  ];

  memories
    .into_iter()
    .flat_map(|memory| reserved.into_iter().map(move |held| (memory, held)))
    .flat_map(|(memory, held)| peaks.into_iter().map(move |peak| SlotReport::new(memory, held, peak)))
    .collect()
}

#[test]
fn auto_slots_never_fill_more_than_the_free_memory_allows() {
  for report in reports() {
    let count = Slots::Auto.count(&report);

    assert!((1..=MAX_AUTO_SLOTS).contains(&count), "{report:?}: {count}");

    // One slot is the floor: a worker always trains. Past one, every slot's peak fits the usable share of free.
    if count > 1 {
      let (Some(free), Some(peak)) = (report.free_bytes(), report.run_peak_bytes) else {
        panic!("{report:?}: more than one slot without a memory and a peak");
      };

      assert!(
        u128::from(count) * u128::from(peak) * 100 <= u128::from(free) * u128::from(SLOT_MEMORY_PERCENT),
        "{report:?}: {count} slots"
      );
    }
  }
}

#[test]
fn auto_slots_are_one_count_per_report_and_one_where_memory_is_not_reported() {
  let first: Vec<u32> = reports().iter().map(|report| Slots::Auto.count(report)).collect();
  let again: Vec<u32> = reports().iter().map(|report| Slots::Auto.count(report)).collect();

  assert_eq!(first, again, "the same report gives the same count");

  let flex = SlotReport::new(None, 0, Some(1));
  let unmeasured = SlotReport::new(Some(80 << 30), 0, None);

  assert_eq!(
    Slots::Auto.count(&flex),
    1,
    "a device that reports no memory, as Flex, trains one run"
  );
  assert_eq!(Slots::Auto.count(&unmeasured), 1, "no peak measured yet: one run");
  assert_eq!(Slots::Fixed(3).count(&flex), 3, "a count is kept as written");
  assert_eq!(Slots::Fixed(0).count(&flex), 1, "0 means 1");
}
