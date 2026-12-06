//! An `[exec]` device keeps its spelling, every closed choice is listed once, auto masks resolve per backend, and
//! `slots` reads a count or `auto`.

use the_compute::{Backend, DeviceId, DeviceSpec};

use super::{DeviceName, Exec, FeedMode, Keep, MaskSource, Slots};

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
